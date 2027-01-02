// QSA: the attention layers' block selection (included by kernels.cu), as llama.cpp's qwen4exp graph builds it.
// Blocks of QSA_POOL positions in order; a block's key is the mean of its members' raw indexer keys, RMS-normed and
// rotated to its first member's position, kept in f16 (the cache type). A row at position p sees the complete
// blocks [0, (p + 1) / 4) and always attends its tail, the last (p + 1) % 4 positions; it scores the visible blocks
// with its indexer query (4 heads, each RMS-normed and rotated to p): sum over heads of relu(q_h . k) / sqrt(128),
// and keeps the QSA_TOP highest (the lower block on a tie; llama.cpp's CUDA top-k takes tied blocks in atomic order,
// so any choice among exact ties is one it can make). With QSA_TOP or fewer visible blocks every block is kept: the
// attention is dense. Every card computes the same selection from the same inputs.
namespace {

constexpr int QSA_POOL = 4, QSA_TOP = QSA_TOP_K / QSA_POOL, QSA_DIM = QSA_KEY, QSA_ROT = NROT;
static_assert(QSA_DIM % 16 == 0 && QSA_ROT <= QSA_DIM && QSA_TOP_K % QSA_POOL == 0,
              "the score tiles take QSA_DIM in sixteens, the rotary must fit a key, and top_k must divide into whole pools");
constexpr int QSA_ROWS = QSA_HEADS * QSA_DIM + QSA_DIM;   // the projection's rows: q (QSA_HEADS heads), then k

constexpr int QSA_MAXSEL = QSA_TOP * QSA_POOL + QSA_POOL - 1;

__device__ __forceinline__ float bf16f(uint16_t h) { return __uint_as_float((unsigned) h << 16); }

// y[t][r] = W_r . x[t] for the QSA_ROWS rows (r < QSA_HEADS * QSA_DIM: wq row r, else wk row r - that many), bf16 weights,
// f32 activations; a warp per row
template <int T>
__global__ void __launch_bounds__(256) k_idx_proj(const uint16_t* __restrict__ wq, const uint16_t* __restrict__ wk,
                                                 const float* __restrict__ x, float* __restrict__ y) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, r = blockIdx.x * 8 + warp;
    if (r >= QSA_ROWS) return;
    const uint16_t* w = r < QSA_HEADS * QSA_DIM ? wq + (size_t) r * N : wk + (size_t) (r - QSA_HEADS * QSA_DIM) * N;
    float acc[T] = {};
#pragma unroll 4
    for (int c = lane * 2; c < N; c += 64) {
        const unsigned wv = *reinterpret_cast<const unsigned*>(w + c);
        const float w0 = bf16f((uint16_t) (wv & 0xffffu)), w1 = bf16f((uint16_t) (wv >> 16));
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const float2 xv = *reinterpret_cast<const float2*>(x + (size_t) t * N + c);
            acc[t] = fmaf(w0, xv.x, fmaf(w1, xv.y, acc[t]));
        }
    }
#pragma unroll
    for (int t = 0; t < T; ++t) {
        const float v = wsum(acc[t]);
        if (lane == 0) y[(size_t) t * QSA_ROWS + r] = v;
    }
}

// x (QSA_DIM values, one per thread): RMS norm with w, then NEOX rotary on the first QSA_ROT dims at pos
__device__ __forceinline__ float idx_norm_rope(float v, const float* w, int pos, float eps, const Rope& base, float* sh, float* buf) {
    const int i = threadIdx.x;
    const float ms = block_sum(v * v, sh) / (float) QSA_DIM;
    const float y = v * rsqrtf(ms + eps) * w[i];
    buf[i] = y;
    __syncthreads();
    float out = y;
    if (i < QSA_ROT) {
        const int k = i % (QSA_ROT / 2);
        const float theta = (float) rope_pos(base, pos, k) * rope_unit_freq(base, k, QSA_ROT);
        float sn, cs;
        sincosf(theta, &sn, &cs);
        sn *= base.mscale; cs *= base.mscale;
        const float x0 = buf[k], x1 = buf[k + QSA_ROT / 2];
        out = i < QSA_ROT / 2 ? x0 * cs - x1 * sn : x0 * sn + x1 * cs;
    }
    __syncthreads();
    return out;
}

// block (row t, part): part < 4: indexer query head `part` normed and rotated into q; part 4: the raw key into the ring
__global__ void __launch_bounds__(QSA_DIM) k_idx_prep(const float* __restrict__ y, const float* __restrict__ qn, __half* ring, int ring_rows,
                                                      float* __restrict__ q, const int* pos0p, float eps, Rope base) {
    const int t = blockIdx.x, part = blockIdx.y, i = threadIdx.x, p = *pos0p + t;
    __shared__ float sh[32];
    __shared__ float buf[QSA_DIM];
    const float* yt = y + (size_t) t * QSA_ROWS;
    if (part < QSA_HEADS) {
        q[(size_t) t * QSA_HEADS * QSA_DIM + part * QSA_DIM + i] =
            idx_norm_rope(yt[part * QSA_DIM + i], qn, p, eps, base, sh, buf);
    } else {
        ring[(size_t) (p % ring_rows) * QSA_DIM + i] = __float2half_rn(yt[QSA_HEADS * QSA_DIM + i]);
    }
}

// a row whose position completes a block pools it: the mean of the members' raw keys (f16), normed, rotated to the
// first member, stored f16
__global__ void __launch_bounds__(QSA_DIM) k_idx_pool(const __half* ring, int ring_rows, const float* __restrict__ kn, __half* pooled, KvPages g,
                                                      const int* pos0p, float eps, Rope base) {
    const int t = blockIdx.x, i = threadIdx.x, p = *pos0p + t;
    if ((p + 1) % QSA_POOL != 0) return;
    __shared__ float sh[32];
    __shared__ float buf[QSA_DIM];
    float v = 0.f;
#pragma unroll
    for (int m = 0; m < QSA_POOL; ++m) v += __half2float(ring[(size_t) ((p - (QSA_POOL - 1) + m) % ring_rows) * QSA_DIM + i]);
    v *= 1.0f / (float) QSA_POOL;
    const int j = (p + 1) / QSA_POOL - 1;
    pooled[kvp_block(g, j) + i] = __float2half_rn(idx_norm_rope(v, kn, p - (QSA_POOL - 1), eps, base, sh, buf));
}

// k_idx_prep and k_idx_pool in one launch: parts 0 .. QSA_HEADS as k_idx_prep's, part QSA_HEADS + 1 k_idx_pool's, which
// takes the window's own raw keys from y (rounded to f16 as the ring holds them) and the earlier ones from the ring
__global__ void __launch_bounds__(QSA_DIM) k_idx_prep_pool(const float* __restrict__ y, const float* __restrict__ qn,
                                                           const float* __restrict__ kn, __half* ring, int ring_rows, float* __restrict__ q,
                                                           __half* pooled, KvPages g, const int* pos0p, float eps, Rope base) {
    const int t = blockIdx.x, part = blockIdx.y, i = threadIdx.x, pos0 = *pos0p, p = pos0 + t;
    __shared__ float sh[32];
    __shared__ float buf[QSA_DIM];
    const float* yt = y + (size_t) t * QSA_ROWS;
    if (part < QSA_HEADS) {
        q[(size_t) t * QSA_HEADS * QSA_DIM + part * QSA_DIM + i] = idx_norm_rope(yt[part * QSA_DIM + i], qn, p, eps, base, sh, buf);
    } else if (part == QSA_HEADS) {
        ring[(size_t) (p % ring_rows) * QSA_DIM + i] = __float2half_rn(yt[QSA_HEADS * QSA_DIM + i]);
    } else {
        if ((p + 1) % QSA_POOL != 0) return;
        float v = 0.f;
#pragma unroll
        for (int m = 0; m < QSA_POOL; ++m) {
            const int pm = p - (QSA_POOL - 1) + m;
            v += __half2float(pm >= pos0 ? __float2half_rn(y[(size_t) (pm - pos0) * QSA_ROWS + QSA_HEADS * QSA_DIM + i])
                                         : ring[(size_t) (pm % ring_rows) * QSA_DIM + i]);
        }
        v *= 1.0f / (float) QSA_POOL;
        const int j = (p + 1) / QSA_POOL - 1;
        pooled[kvp_block(g, j) + i] = __float2half_rn(idx_norm_rope(v, kn, p - (QSA_POOL - 1), eps, base, sh, buf));
    }
}

// scores[t][j] for the visible blocks j of rows with more than QSA_TOP of them: a thread per block
// Stored as upper 16 bits of non-negative IEEE-754 float (sign=0 + 8-bit exp + 7-bit mantissa, monotonic as uint16_t).
__global__ void __launch_bounds__(256) k_idx_score(const float* __restrict__ q, const __half* __restrict__ pooled, KvPages g,
                                                   uint16_t* __restrict__ scores, int max_pools, const int* pos0p, LaneRows lr) {
    const int t = blockIdx.y, p = row_pos(lr, pos0p, t), nv = (p + 1) / QSA_POOL;
    if (nv <= QSA_TOP) return;
    g = row_pages(g, lr, t);
    __shared__ float qs[QSA_HEADS * QSA_DIM];
    for (int k = threadIdx.x; k < QSA_HEADS * QSA_DIM; k += blockDim.x) qs[k] = q[(size_t) t * QSA_HEADS * QSA_DIM + k];
    __syncthreads();
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= nv) return;
    const uint4* kr = reinterpret_cast<const uint4*>(pooled + kvp_block(g, j));
    float d[QSA_HEADS] = {};
#pragma unroll 4
    for (int c = 0; c < QSA_DIM / 8; ++c) {
        const uint4 u = kr[c];
        const __half2* h2 = reinterpret_cast<const __half2*>(&u);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float2 kv = __half22float2(h2[k]);
            const int dim = c * 8 + 2 * k;
#pragma unroll
            for (int h = 0; h < QSA_HEADS; ++h) d[h] = fmaf(qs[h * QSA_DIM + dim], kv.x, fmaf(qs[h * QSA_DIM + dim + 1], kv.y, d[h]));
        }
    }
    const float w = rsqrtf((float) QSA_DIM);
    float s = 0.f;
#pragma unroll
    for (int h = 0; h < QSA_HEADS; ++h) s += fmaxf(d[h], 0.f) * w;
    scores[(size_t) t * max_pools + j] = (uint16_t) (__float_as_uint(s) >> 16);
}

constexpr int QSC_ROWS = 32, QSC_KEYS = 48, QSC_PPC = 64, QSC_PAGES = 2, QSC_LD = 128 + 8, QSC_SLD = 16 + 4;
constexpr size_t QSC_SMEM = (size_t) (QSC_ROWS * QSA_HEADS + QSC_PAGES * QSC_KEYS) * QSC_LD * sizeof(__half);
// Decode Tensor-Core scorer (T <= 8, no LaneRows): T <= 4 uses one 16x16 WMMA tile, T = 5..8 uses two 16x16 tiles.
// Each CTA loads Q once and loops over QSC_DEC_PPC (8) pages of 48 pooled keys, cutting global pooled reads by T*x and
// coalescing every 128-byte load. Inside a CUDA Graph, blocks past nv_max exit immediately.
// When peer_scores != nullptr (2 cards over NVLink P2P), card 0 scores [0, mid) and card 1 scores [mid, nv_max),
// dual-writing each 16-bit score to both local `scores` and `peer_scores` so both cards get the full score vector
// at half the QSA pooled-key bandwidth.
constexpr int QSC_DEC_PPC = 8;
constexpr int QSC_DEC_GRP = QSC_KEYS * QSC_DEC_PPC;
__global__ void __launch_bounds__(128) k_idx_score_tc_dec(const float* __restrict__ q, const __half* __restrict__ pooled, KvPages g,
                                                          uint16_t* scores, uint16_t* peer_scores, int max_pools, const int* pos0p,
                                                          int T, int card) {
    using namespace nvcuda;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int nv_max = (*pos0p + T) / QSA_POOL;
    if (nv_max <= QSA_TOP) return;
    int grp = blockIdx.x;
    if (peer_scores) {
        const int mid_grp = nv_max / (2 * QSC_DEC_GRP);
        if (card == 0) {
            if (grp >= mid_grp) return;
        } else {
            grp += mid_grp;
        }
    }
    const int p0 = grp * QSC_DEC_PPC;
    if (p0 * QSC_KEYS >= nv_max) return;
    __shared__ __align__(16) __half qh[32][QSC_LD];
    __shared__ __align__(16) __half kh[QSC_KEYS][QSC_LD];
    const int q_rows = T <= 4 ? 16 : 32;
    const int nrt = T <= 4 ? 1 : 2;
    for (int e = tid; e < q_rows * QSA_DIM / 4; e += 128) {
        const int r = e / (QSA_DIM / 4), c4 = (e % (QSA_DIM / 4)) * 4;
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        if (r < T * QSA_HEADS) v = *reinterpret_cast<const float4*>(q + (size_t) r * QSA_DIM + c4);
        *reinterpret_cast<__half2*>(&qh[r][c4]) = __float22half2_rn(make_float2(v.x, v.y));
        *reinterpret_cast<__half2*>(&qh[r][c4 + 2]) = __float22half2_rn(make_float2(v.z, v.w));
    }
    const float w = rsqrtf((float) QSA_DIM);
    for (int pg = 0; pg < QSC_DEC_PPC; ++pg) {
        const int j0 = (p0 + pg) * QSC_KEYS;
        if (j0 >= nv_max) break;
        const __half* page_k = pooled + kvp_block(g, j0);
        for (int e = tid; e < QSC_KEYS * QSA_DIM / 8; e += 128) {
            const int k = e / (QSA_DIM / 8), c8 = (e % (QSA_DIM / 8)) * 8;
            uint4 u = make_uint4(0, 0, 0, 0);
            if (j0 + k < nv_max) u = *reinterpret_cast<const uint4*>(page_k + (size_t) k * QSA_DIM + c8);
            *reinterpret_cast<uint4*>(&kh[k][c8]) = u;
        }
        __syncthreads();
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> fs[2];
        wmma::fill_fragment(fs[0], 0.f);
        if (nrt > 1) wmma::fill_fragment(fs[1], 0.f);
        if (warp < 3 && j0 + warp * 16 < nv_max) {
#pragma unroll
            for (int d0 = 0; d0 < QSA_DIM; d0 += 16) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
                wmma::load_matrix_sync(fb, &kh[warp * 16][d0], QSC_LD);
#pragma unroll
                for (int rt = 0; rt < nrt; ++rt) {
                    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
                    wmma::load_matrix_sync(fa, &qh[rt * 16][d0], QSC_LD);
                    wmma::mma_sync(fs[rt], fa, fb, fs[rt]);
                }
            }
        }
        __syncthreads();
        if (warp < 3 && j0 + warp * 16 < nv_max) {
            const int jt = j0 + warp * 16;
            float (*st)[16][QSC_SLD] = reinterpret_cast<float (*)[16][QSC_SLD]>(&kh[0][0]);
            for (int rt = 0; rt < nrt; ++rt) {
                wmma::store_matrix_sync(&st[warp][0][0], fs[rt], QSC_SLD, wmma::mem_row_major);
                __syncwarp();
                const int t_base = rt * 4, t_cnt = min(4, T - t_base);
                for (int e = lane; e < t_cnt * 16; e += 32) {
                    const int r = e / 16, c = e % 16, j = jt + c;
                    if (j < max_pools) {
                        float s = 0.f;
#pragma unroll
                        for (int h = 0; h < QSA_HEADS; ++h) s += fmaxf(st[warp][r * QSA_HEADS + h][c], 0.f) * w;
                        const uint16_t sv = (uint16_t) (__float_as_uint(s) >> 16);
                        scores[(size_t) (t_base + r) * max_pools + j] = sv;
                        if (peer_scores) *(volatile uint16_t*) &peer_scores[(size_t) (t_base + r) * max_pools + j] = sv;
                    }
                }
                __syncwarp();
            }
        }
        __syncthreads();
    }
}

// Synchronize dual-written QSA scores across the two cards (between k_idx_score_tc_dec and k_idx_sel_h1).
// One slot per (tag & 1, call & 255): main attention uses call = 128 + l (l < 40), draft uses call = 127.
__global__ void __launch_bounds__(32) k_idx_score_sync(volatile unsigned* my_flags, volatile unsigned* peer_flags,
                                                       const int* pos0p, int T, const unsigned* tagp, int call, unsigned* err) {
    if (threadIdx.x != 0) return;
    const int nv_max = (*pos0p + T) / QSA_POOL;
    if (nv_max <= QSA_TOP) return;
    const unsigned tag = *tagp * 256u + (unsigned) call + 1u;
    const int slot = ((int) (tag & 1u)) * 256 + (call & 255);
    __threadfence_system();
    peer_flags[slot] = tag;
    const long long t0 = clock64();
    while (my_flags[slot] != tag) {
        if (clock64() - t0 > 4000000000LL) {
            atomicOr(err, 1u);
            break;
        }
    }
    __threadfence_system();
}

// Multi-block parallel selector for small T (Decode/Verify T <= 8): 32 blocks per row so all 68 SMs work together
// instead of 1-3 blocks sitting on 4% of the GPU (cuts 800K Decode select from 3.32 ms -> 0.47 ms/step).
constexpr int QSA_SEL_BLKS = 32;
__device__ unsigned g_qsa_bhist[8 * QSA_SEL_BLKS * 256];
__device__ unsigned g_qsa_meta[8 * 4];
__device__ unsigned g_qsa_bcnt[8 * QSA_SEL_BLKS];
// Per-row arrival counters for fusing the two histogram kernels with their single-block picks. Each fused kernel resets
// its counter in the last-arriving block, so it is zero when the next layer's kernel starts.
__device__ unsigned g_qsa_sel_done1[8];
__device__ unsigned g_qsa_sel_done2[8];
__global__ void __launch_bounds__(256) k_idx_sel_h1_pick1(const uint16_t* __restrict__ scores, int max_pools, const int* pos0p,
                                                          int* __restrict__ n_cells, unsigned* __restrict__ meta,
                                                          unsigned* __restrict__ bhist, unsigned* __restrict__ done) {
    const int t = blockIdx.y, bx = blockIdx.x, tid = threadIdx.x, warp = tid >> 5;
    const int p = *pos0p + t, nv = (p + 1) / QSA_POOL;
    __shared__ unsigned sh[8][256];
    __shared__ unsigned hist[256];
    __shared__ bool last;
    if (nv > QSA_TOP) {
        const uint16_t* key = scores + (size_t) t * max_pools;
#pragma unroll
        for (int w = 0; w < 8; ++w) sh[w][tid] = 0;
        __syncthreads();
        const int chunk = ((nv + QSA_SEL_BLKS - 1) / QSA_SEL_BLKS + 255) & ~255;
        const int j0 = min(nv, bx * chunk), j1 = min(nv, j0 + chunk);
        for (int j = j0 + tid; j < j1; j += 256) atomicAdd(&sh[warp][((unsigned) key[j]) >> 8], 1u);
        __syncthreads();
        unsigned sum = 0;
#pragma unroll
        for (int w = 0; w < 8; ++w) sum += sh[w][tid];
        bhist[((size_t) t * QSA_SEL_BLKS + bx) * 256 + tid] = sum;
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) last = atomicAdd(&done[t], 1u) == (unsigned) (QSA_SEL_BLKS - 1);
    __syncthreads();
    if (!last) return;
    __threadfence();
    if (nv <= QSA_TOP) {
        if (tid == 0) { n_cells[t] = -1; done[t] = 0; }
        return;
    }
    unsigned cnt = 0;
    for (int b = 0; b < QSA_SEL_BLKS; ++b) cnt += bhist[((size_t) t * QSA_SEL_BLKS + b) * 256 + tid];
    hist[tid] = cnt;
    __syncthreads();
    if (tid < 32) {
        const int lane = tid, hi = 255 - 8 * lane;
        unsigned own = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) own += hist[hi - i];
        unsigned before = own;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const unsigned v = __shfl_up_sync(0xffffffffu, before, o);
            if (lane >= o) before += v;
        }
        before -= own;
        const unsigned hit = __ballot_sync(0xffffffffu, before + own >= QSA_TOP);
        const int first = hit ? __ffs(hit) - 1 : 31;
        if (lane == first) {
            unsigned acc = before;
            int b = hi - 7;
            for (int i = 0; i < 8; ++i) {
                const int bb = hi - i;
                if (bb == 0 || acc + hist[bb] >= QSA_TOP) { b = bb; break; }
                acc += hist[bb];
            }
            meta[t * 4 + 0] = (unsigned) b << 8;
            meta[t * 4 + 1] = QSA_TOP - acc;
        }
    }
    __syncthreads();
    if (tid == 0) done[t] = 0;
}

__global__ void __launch_bounds__(256) k_idx_sel_h2_pick2(const uint16_t* __restrict__ scores, int max_pools, const int* pos0p,
                                                          int card, int* __restrict__ cells, int* __restrict__ n_cells,
                                                          unsigned* __restrict__ meta, unsigned* __restrict__ bhist,
                                                          unsigned* __restrict__ bcnt, unsigned* __restrict__ done) {
    const int t = blockIdx.y, bx = blockIdx.x, tid = threadIdx.x, warp = tid >> 5;
    const int p = *pos0p + t, nv = (p + 1) / QSA_POOL, n_tail = (p + 1) % QSA_POOL;
    const unsigned prefix1 = meta[t * 4 + 0], want1 = meta[t * 4 + 1];
    __shared__ unsigned sh[8][256];
    __shared__ unsigned hist[256];
    __shared__ bool last;
    if (nv > QSA_TOP && want1 != 0) {
        const uint16_t* key = scores + (size_t) t * max_pools;
#pragma unroll
        for (int w = 0; w < 8; ++w) sh[w][tid] = 0;
        __syncthreads();
        const int chunk = ((nv + QSA_SEL_BLKS - 1) / QSA_SEL_BLKS + 255) & ~255;
        const int j0 = min(nv, bx * chunk), j1 = min(nv, j0 + chunk);
        for (int j = j0 + tid; j < j1; j += 256) {
            const unsigned k = (unsigned) key[j];
            if ((k & 0xff00u) == prefix1) atomicAdd(&sh[warp][k & 255u], 1u);
        }
        __syncthreads();
        unsigned sum = 0;
#pragma unroll
        for (int w = 0; w < 8; ++w) sum += sh[w][tid];
        bhist[((size_t) t * QSA_SEL_BLKS + bx) * 256 + tid] = sum;
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) last = atomicAdd(&done[t], 1u) == (unsigned) (QSA_SEL_BLKS - 1);
    __syncthreads();
    if (!last) return;
    __threadfence();
    if (nv <= QSA_TOP) {
        if (tid == 0) done[t] = 0;
        return;
    }
    if (tid == 0) {
        int n = 0;
        const int jt = p / QSA_POOL;
        if (kv_card(jt) == card) {
            int* row = cells + (size_t) t * QSA_MAXSEL;
            for (int m = 0; m < n_tail; ++m) row[n++] = kv_local_block(jt) * QSA_POOL + (p - n_tail + 1 + m) % QSA_POOL;
        }
        n_cells[t] = n;
    }
    if (tid < QSA_SEL_BLKS) bcnt[(size_t) t * QSA_SEL_BLKS + tid] = 0u;
    if (want1 == 0) {
        if (tid == 0) {
            meta[t * 4 + 2] = prefix1;
            meta[t * 4 + 3] = 0;
            meta[t * 4 + 0] = 0xff00u;
        }
    } else {
        unsigned cnt = 0;
        for (int b = 0; b < QSA_SEL_BLKS; ++b) cnt += bhist[((size_t) t * QSA_SEL_BLKS + b) * 256 + tid];
        hist[tid] = cnt;
        __syncthreads();
        if (tid < 32) {
            const int lane = tid, hi = 255 - 8 * lane;
            unsigned own = 0;
#pragma unroll
            for (int i = 0; i < 8; ++i) own += hist[hi - i];
            unsigned before = own;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const unsigned v = __shfl_up_sync(0xffffffffu, before, o);
                if (lane >= o) before += v;
            }
            before -= own;
            const unsigned hit = __ballot_sync(0xffffffffu, before + own >= want1);
            const int first = hit ? __ffs(hit) - 1 : 31;
            if (lane == first) {
                unsigned acc = before;
                int b = hi - 7;
                for (int i = 0; i < 8; ++i) {
                    const int bb = hi - i;
                    if (bb == 0 || acc + hist[bb] >= want1) { b = bb; break; }
                    acc += hist[bb];
                }
                meta[t * 4 + 2] = prefix1 | (unsigned) b;
                meta[t * 4 + 3] = want1 - acc;
                meta[t * 4 + 0] = 0xffffu;
            }
        }
    }
    __syncthreads();
    if (tid == 0) done[t] = 0;
}

__global__ void __launch_bounds__(256) k_idx_sel_count(const uint16_t* __restrict__ scores, int max_pools, const int* pos0p,
                                                       int card, const unsigned* __restrict__ meta,
                                                       const unsigned* __restrict__ bhist, unsigned* __restrict__ bcnt) {
    const int t = blockIdx.y, bx = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int p = *pos0p + t, nv = (p + 1) / QSA_POOL;
    if (nv <= QSA_TOP) return;
    const unsigned mask = meta[t * 4 + 0], thr = meta[t * 4 + 2], want = meta[t * 4 + 3];
    const uint16_t* key = scores + (size_t) t * max_pools;
    __shared__ unsigned eq_start_s;
    if (tid == 0) {
        unsigned eq_before = 0;
        if (want > 0) {
            const unsigned bin2 = thr & 255u;
            for (int b = 0; b < bx; ++b) eq_before += bhist[((size_t) t * QSA_SEL_BLKS + b) * 256 + bin2];
        }
        eq_start_s = eq_before;
    }
    __syncthreads();
    const int chunk = ((nv + QSA_SEL_BLKS - 1) / QSA_SEL_BLKS + 255) & ~255;
    const int j0 = min(nv, bx * chunk), j1 = min(nv, j0 + chunk);
    const int w_chunk = ((j1 - j0 + 7) / 8 + 31) & ~31;
    const int w_j0 = j0 + warp * w_chunk, w_j1 = min(j1, w_j0 + w_chunk);
    int w_eq = 0, w_own = 0;
    for (int j = w_j0 + lane; j < w_j1; j += 32) {
        const unsigned k = (unsigned) key[j] & mask;
        if (k == thr) ++w_eq;
        if (k > thr && kv_card(j) == card) ++w_own;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        w_eq += __shfl_xor_sync(0xffffffffu, w_eq, o);
        w_own += __shfl_xor_sync(0xffffffffu, w_own, o);
    }
    __shared__ int s_eq[8], s_own[8];
    if (lane == 0) { s_eq[warp] = w_eq; s_own[warp] = w_own; }
    __syncthreads();
    if (warp == 0) {
        int ve = lane < 8 ? s_eq[lane] : 0, vo = lane < 8 ? s_own[lane] : 0;
        for (int o = 1; o < 8; o <<= 1) {
            int ae = __shfl_up_sync(0xffffffffu, ve, o), ao = __shfl_up_sync(0xffffffffu, vo, o);
            if (lane >= o) { ve += ae; vo += ao; }
        }
        if (lane < 8) { s_eq[lane] = ve; s_own[lane] = vo; }
    }
    __syncthreads();
    const int w_eq_start = (int) eq_start_s + (warp > 0 ? s_eq[warp - 1] : 0);
    int eq_acc = w_eq_start, own_ties = 0;
    for (int jb = w_j0; jb < w_j1; jb += 32) {
        const int j = jb + lane;
        const bool is_eq = (j < w_j1) && (((unsigned) key[j] & mask) == thr);
        const unsigned eq_mask = __ballot_sync(0xffffffffu, is_eq);
        if (is_eq) {
            const int idx = __popc(eq_mask & ((1u << lane) - 1));
            if (eq_acc + idx < (int) want && kv_card(j) == card) ++own_ties;
        }
        eq_acc += __popc(eq_mask);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) own_ties += __shfl_xor_sync(0xffffffffu, own_ties, o);
    __shared__ int s_ties[8];
    if (lane == 0) s_ties[warp] = own_ties;
    __syncthreads();
    if (warp == 0) {
        int vt = lane < 8 ? s_ties[lane] : 0;
        for (int o = 1; o < 8; o <<= 1) {
            int at = __shfl_up_sync(0xffffffffu, vt, o);
            if (lane >= o) vt += at;
        }
        if (lane < 8) s_ties[lane] = vt;
        if (lane == 7) {
            const int tot_own = s_own[7] + s_ties[7];
            bcnt[(size_t) t * QSA_SEL_BLKS + bx] = (unsigned) tot_own;
        }
    }
}

// Deterministic ascending emission: prefix-sum the 32 block counts so cells[t] is strictly ascending
// (independent of SM scheduling order), guaranteeing bitwise-identical k_attn_part across runs and modes.
__global__ void __launch_bounds__(256) k_idx_sel_emit(const uint16_t* __restrict__ scores, int* __restrict__ cells,
                                                      int* __restrict__ n_cells, int max_pools, const int* pos0p, int card,
                                                      const unsigned* __restrict__ meta, const unsigned* __restrict__ bhist,
                                                      const unsigned* __restrict__ bcnt) {
    const int t = blockIdx.y, bx = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int p = *pos0p + t, nv = (p + 1) / QSA_POOL;
    if (nv <= QSA_TOP) return;
    const unsigned mask = meta[t * 4 + 0], thr = meta[t * 4 + 2], want = meta[t * 4 + 3];
    const uint16_t* key = scores + (size_t) t * max_pools;
    __shared__ unsigned eq_start_s, out_base_s;
    if (tid == 0) {
        unsigned eq_before = 0;
        if (want > 0) {
            const unsigned bin2 = thr & 255u;
            for (int b = 0; b < bx; ++b) eq_before += bhist[((size_t) t * QSA_SEL_BLKS + b) * 256 + bin2];
        }
        eq_start_s = eq_before;
        const int tail_n = n_cells[t];
        unsigned own_before = 0;
        for (int b = 0; b < bx; ++b) own_before += bcnt[(size_t) t * QSA_SEL_BLKS + b];
        out_base_s = (unsigned) tail_n + own_before * QSA_POOL;
    }
    __syncthreads();
    if (bx == QSA_SEL_BLKS - 1 && tid == 0) {
        const int tail_n = n_cells[t];
        unsigned tot_own = 0;
        for (int b = 0; b < QSA_SEL_BLKS; ++b) tot_own += bcnt[(size_t) t * QSA_SEL_BLKS + b];
        n_cells[t] = tail_n + (int) tot_own * QSA_POOL;
    }
    const int chunk = ((nv + QSA_SEL_BLKS - 1) / QSA_SEL_BLKS + 255) & ~255;
    const int j0 = min(nv, bx * chunk), j1 = min(nv, j0 + chunk);
    const int w_chunk = ((j1 - j0 + 7) / 8 + 31) & ~31;
    const int w_j0 = j0 + warp * w_chunk, w_j1 = min(j1, w_j0 + w_chunk);
    int w_eq = 0, w_own = 0;
    for (int j = w_j0 + lane; j < w_j1; j += 32) {
        const unsigned k = (unsigned) key[j] & mask;
        if (k == thr) ++w_eq;
        if (k > thr && kv_card(j) == card) ++w_own;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        w_eq += __shfl_xor_sync(0xffffffffu, w_eq, o);
        w_own += __shfl_xor_sync(0xffffffffu, w_own, o);
    }
    __shared__ int s_eq[8], s_own[8];
    if (lane == 0) { s_eq[warp] = w_eq; s_own[warp] = w_own; }
    __syncthreads();
    if (warp == 0) {
        int ve = lane < 8 ? s_eq[lane] : 0, vo = lane < 8 ? s_own[lane] : 0;
        for (int o = 1; o < 8; o <<= 1) {
            int ae = __shfl_up_sync(0xffffffffu, ve, o), ao = __shfl_up_sync(0xffffffffu, vo, o);
            if (lane >= o) { ve += ae; vo += ao; }
        }
        if (lane < 8) { s_eq[lane] = ve; s_own[lane] = vo; }
    }
    __syncthreads();
    const int w_eq_start = (int) eq_start_s + (warp > 0 ? s_eq[warp - 1] : 0);
    int eq_acc = w_eq_start, own_ties = 0;
    for (int jb = w_j0; jb < w_j1; jb += 32) {
        const int j = jb + lane;
        const bool is_eq = (j < w_j1) && (((unsigned) key[j] & mask) == thr);
        const unsigned eq_mask = __ballot_sync(0xffffffffu, is_eq);
        if (is_eq) {
            const int idx = __popc(eq_mask & ((1u << lane) - 1));
            if (eq_acc + idx < (int) want && kv_card(j) == card) ++own_ties;
        }
        eq_acc += __popc(eq_mask);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) own_ties += __shfl_xor_sync(0xffffffffu, own_ties, o);
    __shared__ int s_ties[8];
    if (lane == 0) s_ties[warp] = own_ties;
    __syncthreads();
    if (warp == 0) {
        int vt = lane < 8 ? s_ties[lane] : 0;
        for (int o = 1; o < 8; o <<= 1) {
            int at = __shfl_up_sync(0xffffffffu, vt, o);
            if (lane >= o) vt += at;
        }
        if (lane < 8) s_ties[lane] = vt;
    }
    __syncthreads();
    int out = (int) out_base_s + (warp > 0 ? (s_own[warp - 1] + s_ties[warp - 1]) * QSA_POOL : 0);
    int* row = cells + (size_t) t * QSA_MAXSEL;
    eq_acc = w_eq_start;
    for (int jb = w_j0; jb < w_j1; jb += 32) {
        const int j = jb + lane;
        bool take = false, is_eq = false;
        if (j < w_j1) {
            const unsigned k = (unsigned) key[j] & mask;
            take = k > thr; is_eq = (k == thr);
        }
        const unsigned eq_mask = __ballot_sync(0xffffffffu, is_eq);
        if (is_eq) {
            const int idx = __popc(eq_mask & ((1u << lane) - 1));
            take = (eq_acc + idx) < (int) want;
        }
        eq_acc += __popc(eq_mask);
        const bool is_own = take && kv_card(j) == card;
        const unsigned m_own = __ballot_sync(0xffffffffu, is_own);
        if (is_own) {
            const int pos = out + __popc(m_own & ((1u << lane) - 1)) * QSA_POOL;
#pragma unroll
            for (int m = 0; m < QSA_POOL; ++m) row[pos + m] = kv_local_block(j) * QSA_POOL + m;
        }
        out += __popc(m_own) * QSA_POOL;
    }
}

// 32-row multi-page Tensor Core scorer: 16 warps = 8 query groups x 2 pages. Each block loads 32 queries (128 head
// rows x 128 dims) into SMEM once, keeps the eight Q fragments in registers, and handles two contiguous 48-block
// pages per step (one per warp group), cutting global Q reads and f32->f16 conversions by 64x.
__global__ void __launch_bounds__(512) k_idx_score_tc(const float* __restrict__ q, const __half* __restrict__ pooled, KvPages g,
                                                      uint16_t* __restrict__ scores, int max_pools, const int* pos0p, int T) {
    using namespace nvcuda;
    const int t0 = blockIdx.y * QSC_ROWS, p0 = blockIdx.x * QSC_PPC, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int tl = min(T, t0 + QSC_ROWS) - 1;   // the block's last row sees the most blocks
    const int nv_max = (*pos0p + tl + 1) / QSA_POOL;
    if (nv_max <= QSA_TOP || p0 * QSC_KEYS >= nv_max) return;
    const int qg = warp & 7, pp = warp >> 3;
    extern __shared__ __align__(16) __half smem[];
    __half (*qh)[QSC_LD] = reinterpret_cast<__half (*)[QSC_LD]>(smem);
    __half (*kh)[QSC_LD] = qh + QSC_ROWS * QSA_HEADS;

    // Load all 128 dims of 32 queries once per CTA
    for (int e = tid; e < QSC_ROWS * QSA_HEADS * QSA_DIM / 4; e += (int) blockDim.x) {
        const int r = e / (QSA_DIM / 4), c4 = (e % (QSA_DIM / 4)) * 4;
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        if (t0 + r / QSA_HEADS < T)
            v = *reinterpret_cast<const float4*>(q + ((size_t) t0 * QSA_HEADS + r) * QSA_DIM + c4);
        *reinterpret_cast<__half2*>(&qh[r][c4]) = __float22half2_rn(make_float2(v.x, v.y));
        *reinterpret_cast<__half2*>(&qh[r][c4 + 2]) = __float22half2_rn(make_float2(v.z, v.w));
    }
    __syncthreads();
    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> qfr[QSA_DIM / 16];
#pragma unroll
    for (int di = 0; di < QSA_DIM / 16; ++di)
        wmma::load_matrix_sync(qfr[di], &qh[qg * 16][di * 16], QSC_LD);
    const float w = rsqrtf((float) QSA_DIM);

    for (int pg = 0; pg < QSC_PPC; pg += QSC_PAGES) {
        const int j0 = (p0 + pg) * QSC_KEYS;
        if (j0 >= nv_max) break;
        const int j1 = j0 + QSC_KEYS;
        const __half* pk0 = pooled + kvp_block(g, j0);
        const __half* pk1 = j1 < nv_max ? pooled + kvp_block(g, j1) : nullptr;
        for (int e = tid; e < QSC_PAGES * QSC_KEYS * QSA_DIM / 8; e += (int) blockDim.x) {
            const int k = e / (QSA_DIM / 8), c8 = (e % (QSA_DIM / 8)) * 8;
            uint4 u = make_uint4(0, 0, 0, 0);
            const int j = j0 + k;
            if (j < nv_max) {
                const __half* pk = k < QSC_KEYS ? pk0 : pk1;
                const int kk = k < QSC_KEYS ? k : k - QSC_KEYS;
                u = *reinterpret_cast<const uint4*>(pk + (size_t) kk * QSA_DIM + c8);
            }
            *reinterpret_cast<uint4*>(&kh[k][c8]) = u;
        }
        __syncthreads();

        wmma::fragment<wmma::accumulator, 16, 16, 16, float> fs[3];
#pragma unroll
        for (int kt = 0; kt < 3; ++kt) wmma::fill_fragment(fs[kt], 0.f);
#pragma unroll
        for (int d0 = 0; d0 < QSA_DIM; d0 += 16) {
#pragma unroll
            for (int kt = 0; kt < 3; ++kt) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
                wmma::load_matrix_sync(fb, &kh[pp * QSC_KEYS + kt * 16][d0], QSC_LD);
                wmma::mma_sync(fs[kt], qfr[d0 / 16], fb, fs[kt]);
            }
        }
        __syncthreads();
        // Reuse kh (96 rows, 26,112 B) as float staging st[16][16][20] (20,480 B)
        float (*st)[16][QSC_SLD] = reinterpret_cast<float (*)[16][QSC_SLD]>(&kh[0][0]);
        const int jw = j0 + pp * QSC_KEYS;
#pragma unroll
        for (int kt = 0; kt < 3; ++kt) {
            const int jt = jw + kt * 16;
            if (jt >= nv_max) break;
            wmma::store_matrix_sync(&st[warp][0][0], fs[kt], QSC_SLD, wmma::mem_row_major);
            __syncwarp();
            for (int e = lane; e < 4 * 16; e += 32) {
                const int r = e / 16, c = e % 16, t = t0 + qg * 4 + r, j = jt + c;
                if (t >= T || j >= max_pools) continue;
                float s = 0.f;
#pragma unroll
                for (int h = 0; h < QSA_HEADS; ++h) s += fmaxf(st[warp][r * QSA_HEADS + h][c], 0.f) * w;
                scores[(size_t) t * max_pools + j] = (uint16_t) (__float_as_uint(s) >> 16);
            }
            __syncwarp();
        }
        __syncthreads();
    }
}

// row t's attended positions on this card (block j owned by card kv_card(j)), as local indices kv_local_block(j) * 4 + p % 4, ascending,
// into cells[t] (n_cells[t] of them), or n_cells[t] = -1 when every visible block is kept (dense). A block per row: a radix select of the QSA_TOP-th highest score (scores >= 0: their bits
// order as unsigned), then the blocks above it and the first ties by index, in index order, then the tail.
// Two-card peer selection: when peer_cells != nullptr (only NCARD == 2), one kernel computes BOTH cards' selected cell
// lists for this row (this card's into cells/n_cells, the other card's into peer_cells/peer_ncells), so each card
// only runs half of the prompt's rows and sends the peer's slice over NVLink P2P.
constexpr int QSA_SEL_THREADS = 1024, QSA_SEL_CAP = 240;   // per-warp candidate buffer (keys >= the threshold bin)
// candidate entries in the buffer before compaction: [19-bit block index][4-bit score tail][1: above the threshold bin]
constexpr int QSA_SEL_J_BITS = 19, QSA_SEL_LOW_SHIFT = 19, QSA_SEL_ABOVE_BIT = 23;

// The first bin whose cumulative count from the highest bin downward reaches want; prefix_s gets the bin (shifted into
// place), want_s the number still to take from it.  BINS is a power of two and SHIFT its low bit position.
template <int BINS, int SHIFT>
__device__ __forceinline__ void qsa_find_bin(unsigned* __restrict__ hist, unsigned prefix, unsigned want,
                                             unsigned* __restrict__ prefix_s, unsigned* __restrict__ want_s) {
    if (threadIdx.x < 32) {
        constexpr int BPL = BINS / 32;
        const int lane = threadIdx.x;
        const int hi = BINS - 1 - BPL * lane;
        unsigned own = 0;
        for (int i = 0; i < BPL; ++i) own += hist[hi - i];
        unsigned before = own;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const unsigned v = __shfl_up_sync(0xffffffffu, before, o);
            if (lane >= o) before += v;
        }
        before -= own;
        const unsigned hit = __ballot_sync(0xffffffffu, before + own >= want);
        const int first = hit ? __ffs(hit) - 1 : 31;
        if (lane == first) {
            unsigned acc = before;
            int b = hi - (BPL - 1);
            for (int i = 0; i < BPL; ++i) {
                const int bb = hi - i;
                if (bb == 0 || acc + hist[bb] >= want) {
                    b = bb;
                    break;
                }
                acc += hist[bb];
            }
            *prefix_s = prefix | ((unsigned) b << SHIFT);
            *want_s = want - acc;
        }
    }
}
// e-th of the eight 16-bit keys in a uint4, without keeping them in eight registers
__device__ __forceinline__ unsigned qsa_u16(const uint4& u, int e) {
    switch (e) {
        case 0: return u.x & 0xffffu;
        case 1: return u.x >> 16;
        case 2: return u.y & 0xffffu;
        case 3: return u.y >> 16;
        case 4: return u.z & 0xffffu;
        case 5: return u.z >> 16;
        case 6: return u.w & 0xffffu;
        default: return u.w >> 16;
    }
}
// Add 32 keys (one per lane) to a 32-bit histogram.  When many valid lanes share the first valid lane's bin (the
// long prompts' score distribution is very concentrated), coalesce those into one atomic; otherwise use one atomic
// per key.  Used by the low-4 second pass; the top-12 first pass adds each key directly.  Must be called by all 32
// lanes of the warp.
__device__ __forceinline__ void qsa_hist_add(unsigned* __restrict__ h, unsigned bin, bool valid, int lane) {
#if FNX_HIP
    const unsigned long long all = 0xffffffffull;
#else
    const unsigned all = 0xffffffffu;
#endif
    const unsigned vmask = (unsigned) __ballot_sync(all, valid);
    if (!vmask) return;
    if (__popc(vmask) < 4) {
        if (valid) atomicAdd(&h[bin], 1u);
        return;
    }
    const int ref = __ffs(vmask) - 1;
    const unsigned bref = __shfl_sync(0xffffffffu, bin, ref);
    const unsigned m = (unsigned) __ballot_sync(all, valid && bin == bref);
    const int nm = __popc(m);
    if (nm >= 4) {
        if (lane == ref) atomicAdd(&h[bref], (unsigned) nm);
        if (valid && bin != bref) atomicAdd(&h[bin], 1u);
    } else if (valid) {
        atomicAdd(&h[bin], 1u);
    }
}
__global__ void __launch_bounds__(QSA_SEL_THREADS) k_idx_select(const uint16_t* __restrict__ scores, int* __restrict__ cells,
                                                                int* __restrict__ n_cells, int max_pools, const int* pos0p,
                                                                int card, LaneRows lr,
                                                                int* __restrict__ peer_cells = nullptr,
                                                                int* __restrict__ peer_ncells = nullptr) {
    const int t = blockIdx.x, tid = threadIdx.x, p = row_pos(lr, pos0p, t), nv = (p + 1) / QSA_POOL, n_tail = (p + 1) % QSA_POOL;
    if (nv <= QSA_TOP) {
        if (tid == 0) {
            n_cells[t] = -1;
            if (peer_ncells) peer_ncells[t] = -1;
        }
        return;
    }
    const uint16_t* key = scores + (size_t) t * max_pools;
    const uintptr_t kaddr = reinterpret_cast<uintptr_t>(key);
    const int head_skip = min(nv, (int) (((16u - (unsigned) (kaddr & 15u)) & 15u) >> 1));
    const int nv8 = (nv - head_skip) / 8;
    const uint4* key4 = reinterpret_cast<const uint4*>(key + head_skip);
    const int warp = tid >> 5, lane = tid & 31;
    constexpr int n_warps = QSA_SEL_THREADS / 32;
    const int w_chunk = ((nv + n_warps - 1) / n_warps + 31) & ~31;
    const int w_j0 = warp * w_chunk, w_j1 = min(nv, w_j0 + w_chunk);
    int w_j_v0 = w_j0;
    if (w_j_v0 < w_j1) {
        const int rem = (w_j_v0 - head_skip) & 7;
        if (rem) w_j_v0 = min(w_j1, w_j_v0 + (8 - rem));
    }
    const int w_j_v1 = max(w_j_v0, w_j_v0 + ((w_j1 - w_j_v0) & ~7));
    // 16 KiB histogram + 32 x 240 candidate entries fit the 48 KiB per-block shared limit
    __shared__ unsigned hist[4096], low_hist[32];
    __shared__ unsigned prefix_s, want_s;
    __shared__ unsigned selbuf[QSA_SEL_THREADS / 32][QSA_SEL_CAP];
    unsigned prefix = 0, mask = 0, want = QSA_TOP;   // find the want-th largest among keys matching prefix on mask
    bool bovf = nv > (1 << QSA_SEL_J_BITS);
    // Upper 16 bits of non-negative IEEE-754 float (stored directly in uint16_t): a first pass on the top 12 bits
    // (a 4096-bin histogram), then a second on the remaining 4 bits of the threshold bin.  The second pass also
    // keeps every key at or above the threshold bin as a candidate and compacts below.
    for (int b = tid; b < 4096; b += QSA_SEL_THREADS) hist[b] = 0;
    __syncthreads();
    if (tid < head_skip) {
        const unsigned k = (unsigned) key[tid];
        atomicAdd(&hist[(k >> 4) & 4095u], 1u);
    }
    for (int i0 = 0; i0 < nv8; i0 += QSA_SEL_THREADS) {
        const int i = i0 + tid;
        const bool valid = i < nv8;
        const uint4 u = valid ? key4[i] : make_uint4(0, 0, 0, 0);
        const unsigned v[8] = {
            u.x & 0xffffu, u.x >> 16, u.y & 0xffffu, u.y >> 16,
            u.z & 0xffffu, u.z >> 16, u.w & 0xffffu, u.w >> 16
        };
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const unsigned bin = valid ? ((v[e] >> 4) & 4095u) : 0u;
            if (valid) atomicAdd(&hist[bin], 1u);
        }
    }
    for (int j = head_skip + nv8 * 8 + tid; j < nv; j += QSA_SEL_THREADS) {
        const unsigned k = (unsigned) key[j];
        atomicAdd(&hist[(k >> 4) & 4095u], 1u);
    }
    __syncthreads();
    qsa_find_bin<4096, 4>(hist, 0, want, &prefix_s, &want_s);
    __syncthreads();
    prefix = prefix_s;
    want = want_s;
    mask = 0xfff0u;
    // The candidate buffer has room for all keys at or above the threshold bin only if their total (the keys above
    // the bin and the keys in it) fits every warp's share.  When the bin is too crowded, skip packing entirely and
    // use the old full-row count/emit for the block instead of filling and overflowing the buffers.
    const bool pack_ok = !bovf && (int) (QSA_TOP - want) + (int) hist[(prefix >> 4) & 4095u] <=
                                         n_warps * QSA_SEL_CAP;
    if (!pack_ok) bovf = true;
    // prefix: the top 12 bits of the threshold bin; the second pass resolves the low 4 bits.
    // Warp-contiguous chunks so every warp reads 128-byte coalesced segments instead of stride-200 scalar loads (6x faster!).
    int n_eq = 0, w_own = 0, w_p = 0, buf_n = 0;
    bool ovf = false;
    // Second pass: count the low 4 bits of the keys in the threshold bin and, in index order, keep every key >=
    // that bin (the top 12 bits above it, or in it) in this warp's buffer.  A key that overflows the buffer makes
    // that warp fall back to the old full-row count/emit below; the counts of the histogram still finish.
    if (want != 0) {
        // Other warps may still be reading the threshold bin for pack_ok.
        if (tid < 32) low_hist[tid] = 0;
        __syncthreads();
        auto pass2_scalar = [&](int a, int b) {
            for (int j0 = a; j0 < b; j0 += 32) {
                const int j = j0 + lane;
                const bool valid = j < b;
                const unsigned k = valid ? (unsigned) key[j] : 0u;
                const bool in = valid && ((k & 0xfff0u) == prefix);
                const unsigned bin = in ? (k & 15u) : 0u;
                qsa_hist_add(low_hist, bin, in, lane);
                if (!bovf) {
                    const bool broad = valid && ((k & 0xfff0u) >= prefix);
                    int scan = (int) broad;
#pragma unroll
                    for (int o = 1; o < 32; o <<= 1) {
                        const int t = __shfl_up_sync(0xffffffffu, scan, o);
                        if (lane >= o) scan += t;
                    }
                    const int total = __shfl_sync(0xffffffffu, scan, 31);
                    if (buf_n + total > QSA_SEL_CAP) {
                        bovf = true;
                    } else {
                        if (broad) {
                            const unsigned above = ((k & 0xfff0u) > prefix) ? 1u : 0u;
                            selbuf[warp][buf_n + scan - 1] = (unsigned) j | ((k & 15u) << QSA_SEL_LOW_SHIFT) |
                                                             (above << QSA_SEL_ABOVE_BIT);
                        }
                        buf_n += total;
                    }
                }
            }
        };
        pass2_scalar(w_j0, w_j_v0);
        for (int g = w_j_v0; g < w_j_v1; g += 256) {
            const int j = g + lane * 8;
            const bool valid = j + 8 <= w_j_v1;
            const uint4 u = valid ? *reinterpret_cast<const uint4*>(key + j) : make_uint4(0, 0, 0, 0);
            unsigned bm = 0;
            int bn = 0;
            {
                const unsigned v[8] = {
                    u.x & 0xffffu, u.x >> 16, u.y & 0xffffu, u.y >> 16,
                    u.z & 0xffffu, u.z >> 16, u.w & 0xffffu, u.w >> 16
                };
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const unsigned k = v[e];
                    const bool in = valid && ((k & 0xfff0u) == prefix);
                    const unsigned bin = in ? (k & 15u) : 0u;
                    qsa_hist_add(low_hist, bin, in, lane);
                    if (!bovf && valid && ((k & 0xfff0u) >= prefix)) {
                        bm |= 1u << e;
                        ++bn;
                    }
                }
            }
            if (!bovf) {
                int scan = bn;
#pragma unroll
                for (int o = 1; o < 32; o <<= 1) {
                    const int t = __shfl_up_sync(0xffffffffu, scan, o);
                    if (lane >= o) scan += t;
                }
                const int total = __shfl_sync(0xffffffffu, scan, 31);
                if (buf_n + total > QSA_SEL_CAP) {
                    bovf = true;
                } else {
                    int pos = buf_n + scan - bn;
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        if (!((bm >> e) & 1u)) continue;
                        const unsigned k = qsa_u16(u, e);
                        const unsigned above = ((k & 0xfff0u) > prefix) ? 1u : 0u;
                        selbuf[warp][pos++] = (unsigned) (j + e) | ((k & 15u) << QSA_SEL_LOW_SHIFT) |
                                              (above << QSA_SEL_ABOVE_BIT);
                    }
                    buf_n += total;
                }
            }
        }
        pass2_scalar(w_j_v1, w_j1);
        __syncthreads();
        qsa_find_bin<32, 0>(low_hist, prefix, want, &prefix_s, &want_s);
        __syncthreads();
        prefix = prefix_s;
        want = want_s;
        mask = 0xffffu;
    } else {
        bovf = true;
    }
    const unsigned thr = prefix;
    if (bovf) {
        // The candidate buffer could not hold the whole threshold bin (or the index is too wide for its 19 bits):
        // count this warp's keys and keep the exact keys >= the threshold in index order, like the old path.
        ovf = false;
        buf_n = 0;
        auto count_scalar = [&](int a, int b) {
            for (int j0 = a; j0 < b; j0 += 32) {
                const int j = j0 + lane;
                const bool valid = j < b;
                const unsigned k = valid ? ((unsigned) key[j] & mask) : 0u;
                n_eq += (valid && k == thr);
                if (valid && k > thr) {
                    if (kv_card(j) == card) ++w_own;
                    else if (peer_cells) ++w_p;
                }
                const bool cand = valid && k >= thr;
                int scan = (int) cand;
#pragma unroll
                for (int o = 1; o < 32; o <<= 1) {
                    const int t = __shfl_up_sync(0xffffffffu, scan, o);
                    if (lane >= o) scan += t;
                }
                const int total = __shfl_sync(0xffffffffu, scan, 31);
                if (!ovf) {
                    if (buf_n + total > QSA_SEL_CAP) {
                        ovf = true;
                    } else {
                        if (cand) selbuf[warp][buf_n + scan - 1] = (unsigned) j | (k == thr ? 0x80000000u : 0u);
                        buf_n += total;
                    }
                }
            }
        };
        count_scalar(w_j0, w_j_v0);
        for (int g = w_j_v0; g < w_j_v1; g += 256) {
            const int j = g + lane * 8;
            const bool valid = j + 8 <= w_j_v1;
            const uint4 u = valid ? *reinterpret_cast<const uint4*>(key + j) : make_uint4(0, 0, 0, 0);
            const unsigned v[8] = {
                u.x & 0xffffu, u.x >> 16, u.y & 0xffffu, u.y >> 16,
                u.z & 0xffffu, u.z >> 16, u.w & 0xffffu, u.w >> 16
            };
            unsigned kk[8];
            bool cand[8];
            int cand_n = 0;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const unsigned k = v[e] & mask;
                kk[e] = k;
                n_eq += (valid && k == thr);
                if (valid && k > thr) {
                    if (kv_card(j + e) == card) ++w_own;
                    else if (peer_cells) ++w_p;
                }
                cand[e] = valid && k >= thr;
                cand_n += (int) cand[e];
            }
            int scan = cand_n;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const int t = __shfl_up_sync(0xffffffffu, scan, o);
                if (lane >= o) scan += t;
            }
            const int total = __shfl_sync(0xffffffffu, scan, 31);
            if (!ovf) {
                if (buf_n + total > QSA_SEL_CAP) {
                    ovf = true;
                } else {
                    int pos = buf_n + scan - cand_n;
#pragma unroll
                    for (int e = 0; e < 8; ++e)
                        if (cand[e]) selbuf[warp][pos++] = (unsigned) (j + e) | (kk[e] == thr ? 0x80000000u : 0u);
                    buf_n += total;
                }
            }
        }
        count_scalar(w_j_v1, w_j1);
    } else {
        // The buffer holds every key >= the threshold bin, in index order.  Drop the keys below the threshold,
        // mark the exact ties, count them, and compact the rest in place.  The write positions never pass the
        // batch's read positions, and every thread has read its entry before any write.
        const unsigned b0 = thr & 15u;
        int new_n = 0;
        for (int p0 = 0; p0 < buf_n; p0 += 32) {
            const int pos = p0 + lane;
            const bool valid = pos < buf_n;
            const unsigned e = valid ? selbuf[warp][pos] : 0u;
            const int j = (int) (e & ((1u << QSA_SEL_J_BITS) - 1u));
            const unsigned low = (e >> QSA_SEL_LOW_SHIFT) & 15u;
            const bool above = ((e >> QSA_SEL_ABOVE_BIT) & 1u) != 0;
            const bool take = valid && (above || low >= b0);
            const bool tie = take && !above && low == b0;
            n_eq += (int) tie;
            if (take && !tie) {
                if (kv_card(j) == card) ++w_own;
                else if (peer_cells) ++w_p;
            }
            int scan = (int) take;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const int t = __shfl_up_sync(0xffffffffu, scan, o);
                if (lane >= o) scan += t;
            }
            const int total = __shfl_sync(0xffffffffu, scan, 31);
            __syncwarp();
            if (take) selbuf[warp][new_n + scan - 1] = (unsigned) j | (tie ? 0x80000000u : 0u);
            new_n += total;
        }
        buf_n = new_n;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        n_eq += __shfl_xor_sync(0xffffffffu, n_eq, o);
        w_own += __shfl_xor_sync(0xffffffffu, w_own, o);
        w_p += __shfl_xor_sync(0xffffffffu, w_p, o);
    }
    __shared__ int s_eq[n_warps], s_own[n_warps], s_peer[n_warps];
    if (lane == 0) s_eq[warp] = n_eq;
    __syncthreads();
    if (warp == 0) {
        int ve = s_eq[lane];
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int ae = __shfl_up_sync(0xffffffffu, ve, o);
            if (lane >= o) ve += ae;
        }
        s_eq[lane] = ve;
    }
    __syncthreads();
    // which blocks of the warp chunk are taken (ties: the first `want` by index), then how many this card owns (and peer)
    const int w_eq_start = warp > 0 ? s_eq[warp - 1] : 0;
    int own = 0, p_own = 0;
    const bool need_eq = (want > 0 && n_eq > 0 && w_eq_start < (int) want);
    if (need_eq) {
        int eq_acc = w_eq_start;
        if (!ovf) {
            for (int p0 = 0; p0 < buf_n; p0 += 32) {
                const int pos = p0 + lane;
                const bool valid = pos < buf_n;
                const unsigned e = valid ? selbuf[warp][pos] : 0u;
                const bool is_eq = valid && ((e >> 31) != 0);
#if FNX_HIP
                const unsigned eq_mask = (unsigned) __ballot_sync(0xffffffffull, is_eq);
#else
                const unsigned eq_mask = __ballot_sync(0xffffffffu, is_eq);
#endif
                if (is_eq && (eq_acc + __popc(eq_mask & ((1u << lane) - 1))) < (int) want) {
                    const int j = (int) (e & 0x7fffffffu);
                    if (kv_card(j) == card) ++own;
                    else if (peer_cells) ++p_own;
                }
                eq_acc += __popc(eq_mask);
                if (eq_acc >= (int) want) break;
            }
        } else {
            for (int j0 = w_j0; j0 < w_j1; j0 += 32) {
                const int j = j0 + lane;
                const bool is_eq = (j < w_j1) && (((unsigned) key[j] & mask) == thr);
#if FNX_HIP
                const unsigned eq_mask = (unsigned) __ballot_sync(0xffffffffull, is_eq);
#else
                const unsigned eq_mask = __ballot_sync(0xffffffffu, is_eq);
#endif
                if (is_eq && (eq_acc + __popc(eq_mask & ((1u << lane) - 1))) < (int) want) {
                    if (kv_card(j) == card) ++own;
                    else if (peer_cells) ++p_own;
                }
                eq_acc += __popc(eq_mask);
                if (eq_acc >= (int) want) break;
            }
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        own += __shfl_xor_sync(0xffffffffu, own, o);
        p_own += __shfl_xor_sync(0xffffffffu, p_own, o);
    }
    if (lane == 0) {
        // The next warp may still be reading this warp's tie count.
        s_own[warp] = w_own + own;
        s_peer[warp] = w_p + p_own;
    }
    __syncthreads();
    if (warp == 0) {
        int vo = s_own[lane], vp = s_peer[lane];
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int ao = __shfl_up_sync(0xffffffffu, vo, o), ap = __shfl_up_sync(0xffffffffu, vp, o);
            if (lane >= o) { vo += ao; vp += ap; }
        }
        s_own[lane] = vo;
        s_peer[lane] = vp;
    }
    __syncthreads();
    int out = warp > 0 ? s_own[warp - 1] : 0;   // owned selected blocks before this warp's chunk
    int p_out = warp > 0 ? s_peer[warp - 1] : 0;
    int* row = cells + (size_t) t * QSA_MAXSEL;
    int* prow = peer_cells ? peer_cells + (size_t) t * QSA_MAXSEL : nullptr;
    if (!ovf) {
        int eq_acc = w_eq_start;
        for (int p0 = 0; p0 < buf_n; p0 += 32) {
            const int pos = p0 + lane;
            const bool valid = pos < buf_n;
            const unsigned e = valid ? selbuf[warp][pos] : 0u;
            const bool is_eq = valid && ((e >> 31) != 0);
#if FNX_HIP
            const unsigned eq_mask = (unsigned) __ballot_sync(0xffffffffull, is_eq);
#else
            const unsigned eq_mask = __ballot_sync(0xffffffffu, is_eq);
#endif
            const int j = (int) (e & 0x7fffffffu);
            const bool take = valid && (!is_eq || (need_eq && (eq_acc + __popc(eq_mask & ((1u << lane) - 1))) < (int) want));
            eq_acc += __popc(eq_mask);
            const bool is_own = take && kv_card(j) == card;
            const bool is_peer = take && prow && kv_card(j) != card;
#if FNX_HIP
            const unsigned m_own = (unsigned) __ballot_sync(0xffffffffull, is_own);
            const unsigned m_peer = (unsigned) __ballot_sync(0xffffffffull, is_peer);
#else
            const unsigned m_own = __ballot_sync(0xffffffffu, is_own);
            const unsigned m_peer = __ballot_sync(0xffffffffu, is_peer);
#endif
            if (is_own) {
                const int pos_out = out + __popc(m_own & ((1u << lane) - 1));
#pragma unroll
                for (int m = 0; m < QSA_POOL; ++m) row[pos_out * QSA_POOL + m] = kv_local_block(j) * QSA_POOL + m;
            }
            if (is_peer) {
                const int ppos = p_out + __popc(m_peer & ((1u << lane) - 1));
#pragma unroll
                for (int m = 0; m < QSA_POOL; ++m) prow[ppos * QSA_POOL + m] = kv_local_block(j) * QSA_POOL + m;
            }
            out += __popc(m_own);
            p_out += __popc(m_peer);
        }
    } else {
        int eq_acc = w_eq_start;
        auto emit_scalar = [&](int a, int b) {
            for (int j0 = a; j0 < b; j0 += 32) {
                const int j = j0 + lane;
                bool take = false, is_eq = false;
                if (j < b) {
                    const unsigned k = (unsigned) __ldg(key + j) & mask;
                    take = k > thr;
                    is_eq = (k == thr);
                }
                if (need_eq) {
#if FNX_HIP
                    const unsigned eq_mask = (unsigned) __ballot_sync(0xffffffffull, is_eq);
#else
                    const unsigned eq_mask = __ballot_sync(0xffffffffu, is_eq);
#endif
                    if (is_eq) {
                        const int idx_in_eq = __popc(eq_mask & ((1u << lane) - 1));
                        take = (eq_acc + idx_in_eq) < (int) want;
                    }
                    eq_acc += __popc(eq_mask);
                }
                const bool is_own = take && kv_card(j) == card;
                const bool is_peer = take && prow && kv_card(j) != card;
#if FNX_HIP
                const unsigned m_own = (unsigned) __ballot_sync(0xffffffffull, is_own);
                const unsigned m_peer = (unsigned) __ballot_sync(0xffffffffull, is_peer);
#else
                const unsigned m_own = __ballot_sync(0xffffffffu, is_own);
                const unsigned m_peer = __ballot_sync(0xffffffffu, is_peer);
#endif
                if (is_own) {
                    const int pos = out + __popc(m_own & ((1u << lane) - 1));
#pragma unroll
                    for (int m = 0; m < QSA_POOL; ++m) row[pos * QSA_POOL + m] = kv_local_block(j) * QSA_POOL + m;
                }
                if (is_peer) {
                    const int ppos = p_out + __popc(m_peer & ((1u << lane) - 1));
#pragma unroll
                    for (int m = 0; m < QSA_POOL; ++m) prow[ppos * QSA_POOL + m] = kv_local_block(j) * QSA_POOL + m;
                }
                out += __popc(m_own);
                p_out += __popc(m_peer);
            }
        };
        auto emit_vec = [&](int jv) {
            const uint4 u = __ldg(reinterpret_cast<const uint4*>(key + jv + lane * 8));
            const unsigned v[8] = {
                u.x & 0xffffu, u.x >> 16, u.y & 0xffffu, u.y >> 16,
                u.z & 0xffffu, u.z >> 16, u.w & 0xffffu, u.w >> 16
            };
            unsigned kk[8];
            int n_eq = 0;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                kk[e] = v[e] & mask;
                n_eq += (kk[e] == thr);
            }
            int eq_scan = n_eq;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const int t = __shfl_up_sync(0xffffffffu, eq_scan, o);
                if (lane >= o) eq_scan += t;
            }
            const int n_eq_total = __shfl_sync(0xffffffffu, eq_scan, 31);
            int local_eq = eq_acc + (eq_scan - n_eq);
            bool take[8];
            int own_n = 0, peer_n = 0;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const unsigned k = kk[e];
                const bool is_eq = (k == thr);
                take[e] = (k > thr) || (need_eq && is_eq && local_eq < (int) want);
                if (is_eq) ++local_eq;
                if (take[e]) {
                    const int j = jv + lane * 8 + e;
                    if (kv_card(j) == card) ++own_n;
                    else if (prow) ++peer_n;
                }
            }
            int own_scan = own_n, peer_scan = peer_n;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const int ao = __shfl_up_sync(0xffffffffu, own_scan, o);
                const int ap = __shfl_up_sync(0xffffffffu, peer_scan, o);
                if (lane >= o) { own_scan += ao; peer_scan += ap; }
            }
            const int own_total = __shfl_sync(0xffffffffu, own_scan, 31);
            const int peer_total = __shfl_sync(0xffffffffu, peer_scan, 31);
            int own_pos = out + (own_scan - own_n);
            int peer_pos = p_out + (peer_scan - peer_n);
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                if (!take[e]) continue;
                const int j = jv + lane * 8 + e;
                if (kv_card(j) == card) {
                    for (int m = 0; m < QSA_POOL; ++m) row[own_pos * QSA_POOL + m] = kv_local_block(j) * QSA_POOL + m;
                    ++own_pos;
                } else if (prow) {
                    for (int m = 0; m < QSA_POOL; ++m) prow[peer_pos * QSA_POOL + m] = kv_local_block(j) * QSA_POOL + m;
                    ++peer_pos;
                }
            }
            eq_acc += n_eq_total;
            out += own_total;
            p_out += peer_total;
        };
        emit_scalar(w_j0, w_j_v0);
        int jv = w_j_v0;
        for (; jv + 256 <= w_j_v1; jv += 256) emit_vec(jv);
        emit_scalar(jv, w_j1);
    }
    if (warp == n_warps - 1 && lane == 0) {   // the last warp's `out` is the card's total selected-block count
        int n = out * QSA_POOL;
        const int jt = p / QSA_POOL;   // the tail's block (incomplete)
        if (kv_card(jt) == card)
            for (int m = 0; m < n_tail; ++m) row[n++] = kv_local_block(jt) * QSA_POOL + (p - n_tail + 1 + m) % QSA_POOL;
        n_cells[t] = n;
        if (peer_ncells) {
            int pn = p_out * QSA_POOL;
            if (kv_card(jt) != card)
                for (int m = 0; m < n_tail; ++m) prow[pn++] = kv_local_block(jt) * QSA_POOL + (p - n_tail + 1 + m) % QSA_POOL;
            peer_ncells[t] = pn;
        }
    }
}

}  // namespace
