// The routed experts in three launches (included by kernels.cu, after k_mmvq's helpers):
//   router + route: the logits, top-10 per token, their weights, and the job list (one job per distinct expert);
//   gate|up: every job's stacked [gate; up] rows for its tokens;
//   down: each block makes its job's silu(gate) * up rows as q8_1 in shared memory, then the down rows.
// Output rows: pair t*TOPK+k. The shared expert runs beside them as dense launches into rows T*TOPK+t; the weighted
// sum happens in the ring.
#include "cpu_ctl.hpp"

namespace {

// The router and the routing in one launch. logits rows of NEXP + 1: the router's, then the shared expert's gate,
// a warp per row. The last block to finish selects each token's top 10 by logit (softmax is monotonic; ties: the lower
// index), a warp per token, the weights the selected softmax renormalized (exp(l - l_max) over the ten), and builds
// the jobs; with an ExpertCache (ec.n_slots) its first warp then plans the layer's slots (cache_plan).
constexpr int RR_THREADS = 256, RR_WPR = 2, RR_ROWS = RR_THREADS / 32 / RR_WPR;   // two warps per logit row

// one warp: the layer's jobs whose experts are in a slot keep it (ref 2: not to be taken); each other one takes the
// slot of the layer's pool that the pool's CLOCK hand reaches first with ref 0 (a ref 1 it passes drops to 0). The
// slot's old expert goes to RAM in the miss expert's host buffers, which the miss leaves empty: the miss expert now
// lives in the slot (its home) and the victim's buffers hold the victim's data; k_cache_copy swaps the two. list: how
// many took a slot, then their ids (list[1 + k]), their victims' old ids (-1: an empty slot, list[1 + cap + k]) and
// the two host buffers each (pointers from list + 2 + 2 * cap: gu at k, dn at cap + k), cap = the pool's slot count.
// The hand goes round the pool's slots past its lent ones. FNX_CPU_SHARE (ctl): a miss the hash sends to the CPU
// (cpu_pct % of the misses, per window epoch) takes no slot and no copy (miss 2); the layer's pair flags are published
// to the control block and seq raised.
__device__ void cache_plan(const Job* jobs, int nj, int layer, const ExpertCache& ec, int* list, unsigned char* miss = nullptr,
                           CpuCtl* ctl = nullptr, int cpu_pct = 0, CacheHost hc = {}) {
    const int lane = threadIdx.x & 31, base = layer * NEXP, p = ec.pool_of[layer], lent = ec.lent[p], cap = ec.n[p];
    const bool use_cpu = ctl != nullptr && cpu_pct > 0;
    const int epoch = use_cpu ? *(volatile const int*) &ctl->epoch : 0;
    // the layer's pairs (expert + how the GPU must treat it) to the host, then seq
    auto publish = [&]() {
        if (!ctl) return;
        __syncwarp();
        for (int j = lane; j < nj; j += 32) {
            const int w = jobs[j].w, n = jobs[j].n, m = miss ? (int) miss[j] : 0;
            for (int s = 0; s < n; ++s) {
                const int e = jobs[j].out[s];
                ctl->topi[layer][e] = w;
                ctl->flag[layer][e] = (unsigned char) m;
            }
        }
        __threadfence_system();
        __syncwarp();
        if (lane == 0) *(volatile int*) &ctl->seq[layer] = epoch;
    };
    // this window's hash pick: a hot expert still takes a slot in the windows the hash sends it to the GPU
    auto to_cpu = [&](int w) {
        if (!use_cpu || ec.host_gu[base + w] == nullptr) return false;
        unsigned h = (unsigned) w * 2654435761u ^ (unsigned) epoch * 40503u ^ (unsigned) layer * 2246822519u;
        h ^= h >> 15;
        h *= 2246822519u;
        h ^= h >> 13;
        return (int) (h % 100u) < cpu_pct;
    };
    // an arena's pools hold every expert until it lends, and then only its own pool's experts can be missing
    if (ec.arena_full && (p != ec.arena_pool || lent == 0)) {
        if (miss)
            for (int j = lane; j < nj; j += 32) miss[j] = 0;
        if (lane == 0) list[0] = 0;
        publish();
        return;
    }
    const int s0 = ec.s0[p] + lent, n = ec.n[p] - lent;
    for (int j = lane; j < nj; j += 32) {
        const int s = ec.slot_of[base + jobs[j].w];
        if (miss) miss[j] = s < 0 ? 1 : 0;
        if (s >= 0) ec.ref[s] = 2;
    }
    __syncwarp();
    int hand = ec.hand[p] - s0, k = 0;   // within the slots not lent
    if (hand < 0 || hand >= n) hand = 0;
    // the misses found 32 jobs at a time (a load each, side by side), then taken in job order
    for (int j0 = 0; j0 < nj; j0 += 32) {
        unsigned mm = __ballot_sync(0xffffffffu, j0 + lane < nj && ec.slot_of[base + jobs[j0 + lane].w] < 0);
        while (mm) {
            const int j = j0 + __ffs(mm) - 1;
            mm &= mm - 1;
            const int g = base + jobs[j].w;
            if (to_cpu(jobs[j].w)) {
                if (miss && lane == 0) miss[j] = 2;
                continue;
            }
            int victim = -1;
            while (victim < 0) {
                const int idx = s0 + (hand + lane) % n;
                const unsigned char r = ec.ref[idx];
                const unsigned free = __ballot_sync(0xffffffffu, r == 0);
                const int f = free ? __ffs(free) - 1 : 32;
                if (lane < f && r == 1) ec.ref[idx] = 0;
                if (free) victim = s0 + (hand + f) % n;
                hand = (hand + (free ? f + 1 : 32)) % n;
            }
            if (lane == 0) {
                const int o = ec.owner[victim];
                const char* bg = ec.host_gu[g];
                const char* bd = ec.host_dn[g];
                if (o >= 0) {   // the victim's data moves to RAM in the miss's host buffers (k_cache_copy swaps)
                    ec.host_gu[o] = bg;
                    ec.host_dn[o] = bd;
                    if (hc.host_gu) hc.host_gu[o] = bg, hc.host_dn[o] = bd;
                    ec.ep_gu[o] = bg;
                    ec.ep_dn[o] = bd;
                    ec.slot_of[o] = -1;
                }
                ec.host_gu[g] = nullptr;
                ec.host_dn[g] = nullptr;
                if (hc.host_gu) hc.host_gu[g] = nullptr, hc.host_dn[g] = nullptr;
                ec.owner[victim] = g;
                ec.slot_of[g] = victim;
                ec.ref[victim] = 2;
                char* at = ec.pool[p] + (size_t) (victim - ec.s0[p]) * ec.slot_bytes[p];
                ec.ep_gu[g] = at;
                ec.ep_dn[g] = at + ec.dn_off[p];
                list[1 + k] = g;
                list[1 + cap + k] = o;
                const char** bp = reinterpret_cast<const char**>(list + 2 + 2 * cap);
                bp[k] = bg;
                bp[cap + k] = bd;
            }
            ++k;
            __syncwarp();
        }
    }
    for (int j = lane; j < nj; j += 32) {
        const int s = ec.slot_of[base + jobs[j].w];
        if (s >= 0) ec.ref[s] = 1;
    }
    if (lane == 0) {
        ec.hand[p] = s0 + hand;
        list[0] = k;
    }
    publish();
}

template <int T>
__global__ void __launch_bounds__(RR_THREADS) k_router_route(const float* __restrict__ W, const float* __restrict__ x,
                                                            float* __restrict__ logits, int* __restrict__ topi,
                                                            float* __restrict__ topw, Job* __restrict__ gu, Job* __restrict__ dn,
                                                            int* __restrict__ njobs, unsigned* __restrict__ counter,
                                                            const ExpertCache ec, int layer, int* list, const ShexpUp su,
                                                            unsigned char* miss, CpuCtl* ctl, int cpu_pct, CacheHost hc) {
    static_assert(RR_THREADS == Q8S_THREADS, "the shared expert's q8s blocks in the router's launch");
    constexpr int NC = N / 4 / 32 / RR_WPR, L = NEXP + 1;   // float4 chunks per lane
    const int nrr = (int) gridDim.x - su.blocks;              // the router's own blocks; the shared expert's after them
    if ((int) blockIdx.x >= nrr) {
        shexp_up_block<T>(su, blockIdx.x - nrr);
        return;
    }
    const int e = threadIdx.x, warp = e >> 5, lane = e & 31, rw = warp / RR_WPR, half = warp % RR_WPR;
    const int row = blockIdx.x * RR_ROWS + rw;
    __shared__ float rsum[T][RR_THREADS / 32];
    if (row < L) {
        const float4* w4 = reinterpret_cast<const float4*>(W + (size_t) row * N) + half * NC * 32;
        float4 wv[NC];
#pragma unroll
        for (int i = 0; i < NC; ++i) wv[i] = __ldg(w4 + i * 32 + lane);
        // unrolled over the tokens: each pair's x loads and sums run beside the others' (rolled, the pairs waited on
        // each other: one wave of blocks, so latency set the time). Each logit's summation order is unchanged
#pragma unroll
        for (int t = 0; t < T; t += 2) {
            const bool two = t + 1 < T;
            const float4* x4 = reinterpret_cast<const float4*>(x + (size_t) t * N) + half * NC * 32;
            const float4* y4 = two ? x4 + N / 4 : x4;
            float a = 0.f, c = 0.f;
#pragma unroll
            for (int i = 0; i < NC; ++i) {
                const float4 b = x4[i * 32 + lane], d = y4[i * 32 + lane];
                a += wv[i].x * b.x + wv[i].y * b.y + wv[i].z * b.z + wv[i].w * b.w;
                c += wv[i].x * d.x + wv[i].y * d.y + wv[i].z * d.z + wv[i].w * d.w;
            }
            a = wsum(a);
            c = wsum(c);
            if (lane == 0) {
                rsum[t][warp] = a;
                if (two) rsum[t + 1][warp] = c;
            }
        }
    }
    __syncthreads();
    for (int q = e; q < T * RR_ROWS; q += RR_THREADS) {
        const int t = q / RR_ROWS, r = q % RR_ROWS, lrow = blockIdx.x * RR_ROWS + r;
        if (lrow < L) logits[(size_t) t * L + lrow] = rsum[t][r * RR_WPR] + rsum[t][r * RR_WPR + 1];
    }
    __shared__ bool last;
    __threadfence();
    __syncthreads();
    if (e == 0) last = atomicAdd(counter, 1u) == (unsigned) nrr - 1;
    __syncthreads();
    if (!last) return;
    __threadfence();
    // top 10 per token: warp w takes tokens w, w + 8, ...; lane l holds experts l + 32 i
    __shared__ int ex[MAXT * TOPK];
    static_assert(T * TOPK < RR_THREADS, "a thread per pick and one more (the job count) below");
#pragma unroll 1
    for (int t = warp; t < T; t += RR_THREADS / 32) {
        float v[NEXP / 32];
#pragma unroll
        for (int i = 0; i < NEXP / 32; ++i) v[i] = __ldcg(logits + (size_t) t * L + lane + 32 * i);
        unsigned taken = 0;
        float top0 = 0.f, z = 0.f, wk = 0.f;
#pragma unroll 1
        for (int k = 0; k < TOPK; ++k) {
            float bv = -INFINITY;
            int bi = NEXP;
#pragma unroll
            for (int i = 0; i < NEXP / 32; ++i)
                if (!(taken >> i & 1u) && v[i] > bv) { bv = v[i]; bi = lane + 32 * i; }
#pragma unroll
            for (int o = 16; o; o >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
                const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if ((bi & 31) == lane) taken |= 1u << (bi >> 5);
            if (k == 0) top0 = bv;
            const float ek = __expf(bv - top0);
            z += ek;
            if (lane == k) {
                wk = ek;
                topi[t * TOPK + k] = bi;
                ex[t * TOPK + k] = bi;
            }
        }
        if (lane < TOPK) topw[t * TOPK + lane] = wk / z;
    }
    __syncthreads();
    // jobs: one per distinct expert; a pair takes the next slot of its expert's job (the order of a job's rows does not
    // matter). A wide window (T > 8) has up to MAXT*TOPK = 128 distinct expert slots: order the jobs by rows (LPT,
    // ties by first pick) so the heavy jobs start first. Narrow windows keep the first-pick order.
    constexpr int P = T * TOPK;
    __shared__ int firstpair[NEXP], slots[NEXP], jobof[NEXP], counts[NEXP];
    __shared__ unsigned char first[MAXT * TOPK];
    for (int x2 = e; x2 < NEXP; x2 += RR_THREADS) {
        firstpair[x2] = P;
        slots[x2] = 0;
        counts[x2] = 0;
    }
    __syncthreads();
    if (e < P) atomicMin(&firstpair[ex[e]], e);
    __syncthreads();
    if (e < P) first[e] = firstpair[ex[e]] == e;
    __syncthreads();
    if constexpr (T > 8)
        if (e < P) atomicAdd(&counts[ex[e]], 1);
    __syncthreads();
    if (e < P && first[e]) {
        int j = 0;
        if constexpr (T > 8) {
            for (int q = 0; q < NEXP; ++q)
                if (firstpair[q] < P && (counts[q] > counts[ex[e]] ||
                                          (counts[q] == counts[ex[e]] && firstpair[q] < firstpair[ex[e]])))
                    ++j;
        } else {
            for (int q = 0; q < e; ++q) j += first[q];
        }
        jobof[ex[e]] = j;
        gu[j].w = dn[j].w = ex[e];
    }
    __syncthreads();
    if (e < P) {
        const int j = jobof[ex[e]], s = atomicAdd(&slots[ex[e]], 1);
        gu[j].y[s] = e / TOPK;
        gu[j].out[s] = dn[j].y[s] = dn[j].out[s] = e;
    }
    __syncthreads();
    if (e < P && first[e]) {
        if constexpr (T > 8) gu[jobof[ex[e]]].n = dn[jobof[ex[e]]].n = counts[ex[e]];
        else gu[jobof[ex[e]]].n = dn[jobof[ex[e]]].n = slots[ex[e]];
    }
    __shared__ int nj;
    if (e == P) {
        int n = 0;
        for (int q = 0; q < P; ++q) n += first[q];
        njobs[0] = nj = n;
        *counter = 0u;
    }
    if (!ec.n_slots) return;
    __syncthreads();
    if (warp == 0) cache_plan(gu, nj, layer, ec, list, miss, ctl, cpu_pct, hc);
}

// rows of one job: tmp[j] = W row . y[ys[j]] for j < n <= TT, G lanes per row
template <GgmlType type, int G, int TT>
__device__ __forceinline__ void job_rows(const char* wr, bool live, int ncols, int n, const block_q8_1* y, const int* ys,
                                         int y_stride, float* tmp) {
    constexpr int qk = qtraits<type>::qk, qi = qtraits<type>::qi, vdr = vdr_of<type>();
    constexpr int per_block = qi / vdr;
    static_assert(G >= per_block && G % per_block == 0, "G must cover a block");
    constexpr int bpi = G / per_block;
    const int gl = threadIdx.x % G, bpr = ncols / qk;
    if (live)
#pragma unroll 8
        for (int kbx = gl / per_block; kbx < bpr; kbx += bpi) {
            const int kby = kbx * (qk / QK8_1), kqs = vdr * (gl % per_block);
#pragma unroll
            for (int j = 0; j < TT; ++j)
                if (j < n) tmp[j] += vdot<type>(wr, y + (size_t) ys[j] * y_stride + kby, kbx, kqs);
        }
}

// TT: the most rows a job has in this launch (the window's T): the loop unrolls that far, not to MAXT
template <int G, int TT = MAXT>
__device__ __forceinline__ void job_store(const float* tmp, int n, bool live, int row, const int* outs, float* out, int out_stride) {
    const int gl = threadIdx.x % G;
#pragma unroll
    for (int j = 0; j < TT; ++j) {
        if (j >= n) break;
        float v = tmp[j];
#pragma unroll
        for (int o = G / 2; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (live && gl == 0) out[(size_t) outs[j] * out_stride + row] = v;
    }
}

// one thread's dot of U columns of a weight row (its unit `u`) with one q8_1 activation row
template <GgmlType type, int U>
__device__ __forceinline__ float unit_dot(const char* wrow, int u, const block_q8_1* y) {
    constexpr int qk = qtraits<type>::qk, qi = qtraits<type>::qi, vdr = vdr_of<type>();
    float s = 0.f;
    if constexpr (U % qk == 0) {
#pragma unroll
        for (int b = 0; b < U / qk; ++b) {
            const int kbx = u * (U / qk) + b;
#pragma unroll
            for (int i = 0; i < qi / vdr; ++i) {
                if constexpr (type == T_IQ4_XS)   // shared-memory q8 blocks: plain loads, not __ldg
                    s += vec_dot_iq4_xs_q8_1<false>(wrow, y + kbx * (qk / QK8_1), kbx, vdr * i);
                else
                    s += vdot<type>(wrow, y + kbx * (qk / QK8_1), kbx, vdr * i);
            }
        }
    } else {
        __trap();   // a type whose blocks are wider than the unit: the launcher refuses it
    }
    return s;
}

#include "moe_w.cuh"

// gate|up: rows [0, 2 * ffs) of each job [0, *njobs)
template <GgmlType TA, int G, int TT>
__global__ void __launch_bounds__(MMVQ_THREADS) k_moe_gu(MoeW w, const Job* __restrict__ jobs, const int* __restrict__ njobs,
                                                       const block_q8_1* __restrict__ y, float* __restrict__ out) {
    const int ji = blockIdx.y;
    if (ji >= *njobs) return;
    __shared__ Job jb;
    if (threadIdx.x == 0) jb = jobs[ji];
    __syncthreads();
    const int row = blockIdx.x * (MMVQ_THREADS / G) + threadIdx.x / G;
    const bool live = row < w.nrows;
    const int r = live ? row : 0;
    float tmp[TT] = {};
    job_rows<TA, G, TT>(moe_expert(w, jb.w) + (size_t) r * w.row_a, live, w.ncols, jb.n, y, jb.y, w.ncols / 32, tmp);
    job_store<G, TT>(tmp, jb.n, live, row, jb.out, out, w.nrows);
}

// down: one block per (job, rows_per_block rows). The block first makes its tokens' h = silu(gate) * up (gu rows
// jb.y[j] of [gate (ffs) | up (ffs)]) as q8_1 in shared memory; thread (row, u) then dots its unit u of the row
// with each token's h, and the block sums a row's units into out row jb.out[j]. A unit is one weight block of the
// type: 32 columns for the block-32 types, 256 for Q4_K/IQ4_XS/IQ3_S/IQ3_XXS/IQ2_S (the down experts of a K/IQ set)
// when a card's FF slice is whole 256-value blocks.
constexpr int DN_THREADS = 256, DN_U = 32, DN_MAXB = FF_CARD_MAX / 32 > 8 ? FF_CARD_MAX / 32 : 8;   // DN_MAXB: ffs / 32 on any card

// every pair's h for k_moe_down, made once by k_moe_h (each of the ~70 down blocks of a job made its own). One MoE runs at
// a time on a card (its window's stream), so one buffer per card
__device__ block_q8_1 g_moe_hq[MAXT * TOPK][DN_MAXB];

// h = silu(gate) * up of pair row e of gu ([gate (ffs) | up (ffs)]) as q8_1, a warp per (pair, 32 columns)
__global__ void k_moe_h(const float* __restrict__ gu, int ffs, int npairs) {
    const int nb = ffs / DN_U, q = blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (q >= npairs * nb) return;
    const int e = q / nb, b = q % nb;
    const float* g = gu + (size_t) e * 2 * ffs;
    const float xi = silu_(g[b * 32 + lane]) * g[ffs + b * 32 + lane];
    const float amax = wmax(fabsf(xi)), sm = wsum(xi);
    const float d = amax / 127.0f;
    block_q8_1& h = g_moe_hq[e][b];
    h.qs[lane] = amax == 0.0f ? 0 : (int8_t) roundf(xi / d);
    if (lane == 0) h.ds = make_half2(__float2half(d), __float2half(sm));
}

// Fast Q4_0 down for ffs == 256 (nb = 8 blocks/row): 4 lanes/row (64 rows/block), weights loaded once
// into registers via streaming __ldcs, activation g_moe_hq read via __ldg from L1, zero dn_part SMEM,
// and 2-step warp shuffle reduction across the 4 lanes.
template <int TT>
__global__ void __launch_bounds__(DN_THREADS) k_moe_down_q4_0_4l(
    MoeW w, const Job* __restrict__ jobs, const int* __restrict__ njobs, float* __restrict__ out) {
    const int ji = blockIdx.y;
    if (ji >= *njobs) return;
    __shared__ Job jb;
    if (threadIdx.x < (int) (sizeof(Job) / 4))
        reinterpret_cast<int*>(&jb)[threadIdx.x] = reinterpret_cast<const int*>(jobs + ji)[threadIdx.x];
    __syncthreads();
    const int n = jb.n, rpb = DN_THREADS / 4, r = threadIdx.x >> 2, u2 = threadIdx.x & 3;
    const int row = blockIdx.x * rpb + r;
    const bool live = row < w.nrows;
    float dw0 = 0.f, dw1 = 0.f;
    int a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0, b2 = 0, b3 = 0;
    if (live) {
        const block_q4_0* bq0 = (const block_q4_0*) (moe_expert(w, jb.w) + (size_t) row * w.row_a) + (u2 * 2);
        const block_q4_0* bq1 = bq0 + 1;
#if FNX_HIP
        dw0 = __half2float(__ldg(&bq0->d));
        dw1 = __half2float(__ldg(&bq1->d));
        const uint16_t* q0 = reinterpret_cast<const uint16_t*>(bq0->qs);
        const uint16_t* q1 = reinterpret_cast<const uint16_t*>(bq1->qs);
        a0 = ((int) __ldg(q0 + 0)) | ((int) __ldg(q0 + 1) << 16);
        a1 = ((int) __ldg(q0 + 2)) | ((int) __ldg(q0 + 3) << 16);
        a2 = ((int) __ldg(q0 + 4)) | ((int) __ldg(q0 + 5) << 16);
        a3 = ((int) __ldg(q0 + 6)) | ((int) __ldg(q0 + 7) << 16);
        b0 = ((int) __ldg(q1 + 0)) | ((int) __ldg(q1 + 1) << 16);
        b1 = ((int) __ldg(q1 + 2)) | ((int) __ldg(q1 + 3) << 16);
        b2 = ((int) __ldg(q1 + 4)) | ((int) __ldg(q1 + 5) << 16);
        b3 = ((int) __ldg(q1 + 6)) | ((int) __ldg(q1 + 7) << 16);
#else
        dw0 = __half2float(__ldcs(&bq0->d));
        dw1 = __half2float(__ldcs(&bq1->d));
        const uint16_t* q0 = reinterpret_cast<const uint16_t*>(bq0->qs);
        const uint16_t* q1 = reinterpret_cast<const uint16_t*>(bq1->qs);
        a0 = ((int) __ldcs(q0 + 0)) | ((int) __ldcs(q0 + 1) << 16);
        a1 = ((int) __ldcs(q0 + 2)) | ((int) __ldcs(q0 + 3) << 16);
        a2 = ((int) __ldcs(q0 + 4)) | ((int) __ldcs(q0 + 5) << 16);
        a3 = ((int) __ldcs(q0 + 6)) | ((int) __ldcs(q0 + 7) << 16);
        b0 = ((int) __ldcs(q1 + 0)) | ((int) __ldcs(q1 + 1) << 16);
        b1 = ((int) __ldcs(q1 + 2)) | ((int) __ldcs(q1 + 3) << 16);
        b2 = ((int) __ldcs(q1 + 4)) | ((int) __ldcs(q1 + 5) << 16);
        b3 = ((int) __ldcs(q1 + 6)) | ((int) __ldcs(q1 + 7) << 16);
#endif
    }
#pragma unroll
    for (int j = 0; j < TT; ++j) {
        if (j >= n) break;
        const block_q8_1* hy0 = &g_moe_hq[jb.y[j]][u2 * 2];
        const block_q8_1* hy1 = hy0 + 1;
        const int* yq0 = reinterpret_cast<const int*>(hy0->qs);
        const int* yq1 = reinterpret_cast<const int*>(hy1->qs);
        int s0 = qd_dp4a((a0 >> 0) & 0x0F0F0F0F, __ldg(yq0 + 0), 0);
        s0 = qd_dp4a((a0 >> 4) & 0x0F0F0F0F, __ldg(yq0 + 4), s0);
        s0 = qd_dp4a((a1 >> 0) & 0x0F0F0F0F, __ldg(yq0 + 1), s0);
        s0 = qd_dp4a((a1 >> 4) & 0x0F0F0F0F, __ldg(yq0 + 5), s0);
        s0 = qd_dp4a((a2 >> 0) & 0x0F0F0F0F, __ldg(yq0 + 2), s0);
        s0 = qd_dp4a((a2 >> 4) & 0x0F0F0F0F, __ldg(yq0 + 6), s0);
        s0 = qd_dp4a((a3 >> 0) & 0x0F0F0F0F, __ldg(yq0 + 3), s0);
        s0 = qd_dp4a((a3 >> 4) & 0x0F0F0F0F, __ldg(yq0 + 7), s0);
        const float2 ds0 = __half22float2(__ldg(&hy0->ds));

        int s1 = qd_dp4a((b0 >> 0) & 0x0F0F0F0F, __ldg(yq1 + 0), 0);
        s1 = qd_dp4a((b0 >> 4) & 0x0F0F0F0F, __ldg(yq1 + 4), s1);
        s1 = qd_dp4a((b1 >> 0) & 0x0F0F0F0F, __ldg(yq1 + 1), s1);
        s1 = qd_dp4a((b1 >> 4) & 0x0F0F0F0F, __ldg(yq1 + 5), s1);
        s1 = qd_dp4a((b2 >> 0) & 0x0F0F0F0F, __ldg(yq1 + 2), s1);
        s1 = qd_dp4a((b2 >> 4) & 0x0F0F0F0F, __ldg(yq1 + 6), s1);
        s1 = qd_dp4a((b3 >> 0) & 0x0F0F0F0F, __ldg(yq1 + 3), s1);
        s1 = qd_dp4a((b3 >> 4) & 0x0F0F0F0F, __ldg(yq1 + 7), s1);
        const float2 ds1 = __half22float2(__ldg(&hy1->ds));

        float val = dw0 * ((float) s0 * ds0.x - 8.0f * ds0.y) + dw1 * ((float) s1 * ds1.x - 8.0f * ds1.y);
        val += __shfl_xor_sync(0xffffffffu, val, 2);
        val += __shfl_xor_sync(0xffffffffu, val, 1);
        if (live && u2 == 0) out[(size_t) jb.out[j] * w.nrows + row] = val;
    }
}

// Fast Q4_0 down for ffs == 512 (nb = 16 blocks/row): 8 lanes/row (32 rows/block), weights loaded once
// into registers via streaming __ldcs, activation g_moe_hq read via __ldg from L1, zero dn_part SMEM,
// and 3-step warp shuffle reduction across the 8 lanes.
template <int TT>
__global__ void __launch_bounds__(DN_THREADS) k_moe_down_q4_0_8l(
    MoeW w, const Job* __restrict__ jobs, const int* __restrict__ njobs, float* __restrict__ out) {
    const int ji = blockIdx.y;
    if (ji >= *njobs) return;
    __shared__ Job jb;
    if (threadIdx.x < (int) (sizeof(Job) / 4))
        reinterpret_cast<int*>(&jb)[threadIdx.x] = reinterpret_cast<const int*>(jobs + ji)[threadIdx.x];
    __syncthreads();
    const int n = jb.n, rpb = DN_THREADS / 8, r = threadIdx.x >> 3, u2 = threadIdx.x & 7;
    const int row = blockIdx.x * rpb + r;
    const bool live = row < w.nrows;
    float dw0 = 0.f, dw1 = 0.f;
    int a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0, b2 = 0, b3 = 0;
    if (live) {
        const block_q4_0* bq0 = (const block_q4_0*) (moe_expert(w, jb.w) + (size_t) row * w.row_a) + (u2 * 2);
        const block_q4_0* bq1 = bq0 + 1;
#if FNX_HIP
        dw0 = __half2float(__ldg(&bq0->d));
        dw1 = __half2float(__ldg(&bq1->d));
        const uint16_t* q0 = reinterpret_cast<const uint16_t*>(bq0->qs);
        const uint16_t* q1 = reinterpret_cast<const uint16_t*>(bq1->qs);
        a0 = ((int) __ldg(q0 + 0)) | ((int) __ldg(q0 + 1) << 16);
        a1 = ((int) __ldg(q0 + 2)) | ((int) __ldg(q0 + 3) << 16);
        a2 = ((int) __ldg(q0 + 4)) | ((int) __ldg(q0 + 5) << 16);
        a3 = ((int) __ldg(q0 + 6)) | ((int) __ldg(q0 + 7) << 16);
        b0 = ((int) __ldg(q1 + 0)) | ((int) __ldg(q1 + 1) << 16);
        b1 = ((int) __ldg(q1 + 2)) | ((int) __ldg(q1 + 3) << 16);
        b2 = ((int) __ldg(q1 + 4)) | ((int) __ldg(q1 + 5) << 16);
        b3 = ((int) __ldg(q1 + 6)) | ((int) __ldg(q1 + 7) << 16);
#else
        dw0 = __half2float(__ldcs(&bq0->d));
        dw1 = __half2float(__ldcs(&bq1->d));
        const uint16_t* q0 = reinterpret_cast<const uint16_t*>(bq0->qs);
        const uint16_t* q1 = reinterpret_cast<const uint16_t*>(bq1->qs);
        a0 = ((int) __ldcs(q0 + 0)) | ((int) __ldcs(q0 + 1) << 16);
        a1 = ((int) __ldcs(q0 + 2)) | ((int) __ldcs(q0 + 3) << 16);
        a2 = ((int) __ldcs(q0 + 4)) | ((int) __ldcs(q0 + 5) << 16);
        a3 = ((int) __ldcs(q0 + 6)) | ((int) __ldcs(q0 + 7) << 16);
        b0 = ((int) __ldcs(q1 + 0)) | ((int) __ldcs(q1 + 1) << 16);
        b1 = ((int) __ldcs(q1 + 2)) | ((int) __ldcs(q1 + 3) << 16);
        b2 = ((int) __ldcs(q1 + 4)) | ((int) __ldcs(q1 + 5) << 16);
        b3 = ((int) __ldcs(q1 + 6)) | ((int) __ldcs(q1 + 7) << 16);
#endif
    }
#pragma unroll
    for (int j = 0; j < TT; ++j) {
        if (j >= n) break;
        const block_q8_1* hy0 = &g_moe_hq[jb.y[j]][u2 * 2];
        const block_q8_1* hy1 = hy0 + 1;
        const int* yq0 = reinterpret_cast<const int*>(hy0->qs);
        const int* yq1 = reinterpret_cast<const int*>(hy1->qs);
        int s0 = qd_dp4a((a0 >> 0) & 0x0F0F0F0F, __ldg(yq0 + 0), 0);
        s0 = qd_dp4a((a0 >> 4) & 0x0F0F0F0F, __ldg(yq0 + 4), s0);
        s0 = qd_dp4a((a1 >> 0) & 0x0F0F0F0F, __ldg(yq0 + 1), s0);
        s0 = qd_dp4a((a1 >> 4) & 0x0F0F0F0F, __ldg(yq0 + 5), s0);
        s0 = qd_dp4a((a2 >> 0) & 0x0F0F0F0F, __ldg(yq0 + 2), s0);
        s0 = qd_dp4a((a2 >> 4) & 0x0F0F0F0F, __ldg(yq0 + 6), s0);
        s0 = qd_dp4a((a3 >> 0) & 0x0F0F0F0F, __ldg(yq0 + 3), s0);
        s0 = qd_dp4a((a3 >> 4) & 0x0F0F0F0F, __ldg(yq0 + 7), s0);
        const float2 ds0 = __half22float2(__ldg(&hy0->ds));

        int s1 = qd_dp4a((b0 >> 0) & 0x0F0F0F0F, __ldg(yq1 + 0), 0);
        s1 = qd_dp4a((b0 >> 4) & 0x0F0F0F0F, __ldg(yq1 + 4), s1);
        s1 = qd_dp4a((b1 >> 0) & 0x0F0F0F0F, __ldg(yq1 + 1), s1);
        s1 = qd_dp4a((b1 >> 4) & 0x0F0F0F0F, __ldg(yq1 + 5), s1);
        s1 = qd_dp4a((b2 >> 0) & 0x0F0F0F0F, __ldg(yq1 + 2), s1);
        s1 = qd_dp4a((b2 >> 4) & 0x0F0F0F0F, __ldg(yq1 + 6), s1);
        s1 = qd_dp4a((b3 >> 0) & 0x0F0F0F0F, __ldg(yq1 + 3), s1);
        s1 = qd_dp4a((b3 >> 4) & 0x0F0F0F0F, __ldg(yq1 + 7), s1);
        const float2 ds1 = __half22float2(__ldg(&hy1->ds));

        float val = dw0 * ((float) s0 * ds0.x - 8.0f * ds0.y) + dw1 * ((float) s1 * ds1.x - 8.0f * ds1.y);
        val += __shfl_xor_sync(0xffffffffu, val, 4);
        val += __shfl_xor_sync(0xffffffffu, val, 2);
        val += __shfl_xor_sync(0xffffffffu, val, 1);
        if (live && u2 == 0) out[(size_t) jb.out[j] * w.nrows + row] = val;
    }
}

// Fast IQ4_NL down for ffs == 256 (nb = 8 blocks/row): 4 lanes/row (64 rows/block), weights loaded once
// into registers via streaming __ldcs and unpacked with get_int_from_table_16, activation g_moe_hq read
// via __ldg from L1, zero dn_part SMEM, and 2-step warp shuffle reduction across the 4 lanes.
template <int TT>
__global__ void __launch_bounds__(DN_THREADS) k_moe_down_iq4_nl_4l(
    MoeW w, const Job* __restrict__ jobs, const int* __restrict__ njobs, float* __restrict__ out) {
    const int ji = blockIdx.y;
    if (ji >= *njobs) return;
    __shared__ Job jb;
    if (threadIdx.x < (int) (sizeof(Job) / 4))
        reinterpret_cast<int*>(&jb)[threadIdx.x] = reinterpret_cast<const int*>(jobs + ji)[threadIdx.x];
    __syncthreads();
    const int n = jb.n, rpb = DN_THREADS / 4, r = threadIdx.x >> 2, u2 = threadIdx.x & 3;
    const int row = blockIdx.x * rpb + r;
    const bool live = row < w.nrows;
    float dw0 = 0.f, dw1 = 0.f;
    int a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0, b2 = 0, b3 = 0;
    if (live) {
        const block_iq4_nl* bq0 = (const block_iq4_nl*) (moe_expert(w, jb.w) + (size_t) row * w.row_a) + (u2 * 2);
        const block_iq4_nl* bq1 = bq0 + 1;
#if FNX_HIP
        dw0 = __half2float(__ldg(&bq0->d));
        dw1 = __half2float(__ldg(&bq1->d));
        const uint16_t* q0 = reinterpret_cast<const uint16_t*>(bq0->qs);
        const uint16_t* q1 = reinterpret_cast<const uint16_t*>(bq1->qs);
        a0 = ((int) __ldg(q0 + 0)) | ((int) __ldg(q0 + 1) << 16);
        a1 = ((int) __ldg(q0 + 2)) | ((int) __ldg(q0 + 3) << 16);
        a2 = ((int) __ldg(q0 + 4)) | ((int) __ldg(q0 + 5) << 16);
        a3 = ((int) __ldg(q0 + 6)) | ((int) __ldg(q0 + 7) << 16);
        b0 = ((int) __ldg(q1 + 0)) | ((int) __ldg(q1 + 1) << 16);
        b1 = ((int) __ldg(q1 + 2)) | ((int) __ldg(q1 + 3) << 16);
        b2 = ((int) __ldg(q1 + 4)) | ((int) __ldg(q1 + 5) << 16);
        b3 = ((int) __ldg(q1 + 6)) | ((int) __ldg(q1 + 7) << 16);
#else
        dw0 = __half2float(__ldcs(&bq0->d));
        dw1 = __half2float(__ldcs(&bq1->d));
        const uint16_t* q0 = reinterpret_cast<const uint16_t*>(bq0->qs);
        const uint16_t* q1 = reinterpret_cast<const uint16_t*>(bq1->qs);
        a0 = ((int) __ldcs(q0 + 0)) | ((int) __ldcs(q0 + 1) << 16);
        a1 = ((int) __ldcs(q0 + 2)) | ((int) __ldcs(q0 + 3) << 16);
        a2 = ((int) __ldcs(q0 + 4)) | ((int) __ldcs(q0 + 5) << 16);
        a3 = ((int) __ldcs(q0 + 6)) | ((int) __ldcs(q0 + 7) << 16);
        b0 = ((int) __ldcs(q1 + 0)) | ((int) __ldcs(q1 + 1) << 16);
        b1 = ((int) __ldcs(q1 + 2)) | ((int) __ldcs(q1 + 3) << 16);
        b2 = ((int) __ldcs(q1 + 4)) | ((int) __ldcs(q1 + 5) << 16);
        b3 = ((int) __ldcs(q1 + 6)) | ((int) __ldcs(q1 + 7) << 16);
#endif
    }
    const int8_t* lut = reinterpret_cast<const int8_t*>(kvalues_iq4nl);
    const int2 p00 = get_int_from_table_16(a0, lut), p01 = get_int_from_table_16(a1, lut);
    const int2 p02 = get_int_from_table_16(a2, lut), p03 = get_int_from_table_16(a3, lut);
    const int2 p10 = get_int_from_table_16(b0, lut), p11 = get_int_from_table_16(b1, lut);
    const int2 p12 = get_int_from_table_16(b2, lut), p13 = get_int_from_table_16(b3, lut);
#pragma unroll
    for (int j = 0; j < TT; ++j) {
        if (j >= n) break;
        const block_q8_1* hy0 = &g_moe_hq[jb.y[j]][u2 * 2];
        const block_q8_1* hy1 = hy0 + 1;
        const int* yq0 = reinterpret_cast<const int*>(hy0->qs);
        const int* yq1 = reinterpret_cast<const int*>(hy1->qs);
        int s0 = qd_dp4a(p00.x, __ldg(yq0 + 0), 0);
        s0 = qd_dp4a(p00.y, __ldg(yq0 + 4), s0);
        s0 = qd_dp4a(p01.x, __ldg(yq0 + 1), s0);
        s0 = qd_dp4a(p01.y, __ldg(yq0 + 5), s0);
        s0 = qd_dp4a(p02.x, __ldg(yq0 + 2), s0);
        s0 = qd_dp4a(p02.y, __ldg(yq0 + 6), s0);
        s0 = qd_dp4a(p03.x, __ldg(yq0 + 3), s0);
        s0 = qd_dp4a(p03.y, __ldg(yq0 + 7), s0);
        const float d80 = __low2float(__ldg(&hy0->ds));

        int s1 = qd_dp4a(p10.x, __ldg(yq1 + 0), 0);
        s1 = qd_dp4a(p10.y, __ldg(yq1 + 4), s1);
        s1 = qd_dp4a(p11.x, __ldg(yq1 + 1), s1);
        s1 = qd_dp4a(p11.y, __ldg(yq1 + 5), s1);
        s1 = qd_dp4a(p12.x, __ldg(yq1 + 2), s1);
        s1 = qd_dp4a(p12.y, __ldg(yq1 + 6), s1);
        s1 = qd_dp4a(p13.x, __ldg(yq1 + 3), s1);
        s1 = qd_dp4a(p13.y, __ldg(yq1 + 7), s1);
        const float d81 = __low2float(__ldg(&hy1->ds));

        float val = (dw0 * d80) * (float) s0 + (dw1 * d81) * (float) s1;
        val += __shfl_xor_sync(0xffffffffu, val, 2);
        val += __shfl_xor_sync(0xffffffffu, val, 1);
        if (live && u2 == 0) out[(size_t) jb.out[j] * w.nrows + row] = val;
    }
}

// Fast Q4_0 down for ffs == 640 (Flash-Next: nb = 20 blocks/row, 4 lanes/row x 5 blocks/lane, 64 rows/block):
// weights loaded once into registers via streaming __ldcs, activation g_moe_hq via __ldg from L1, zero dn_part SMEM,
// 2-step warp shuffle reduction across the 4 lanes (same idea as the Q4LITE ffs=256/512 kernels).
template <int TT>
__global__ void __launch_bounds__(DN_THREADS) k_moe_down_q4_0_640(
    MoeW w, const Job* __restrict__ jobs, const int* __restrict__ njobs, float* __restrict__ out) {
    const int ji = blockIdx.y;
    if (ji >= *njobs) return;
    __shared__ Job jb;
    if (threadIdx.x < (int) (sizeof(Job) / 4))
        reinterpret_cast<int*>(&jb)[threadIdx.x] = reinterpret_cast<const int*>(jobs + ji)[threadIdx.x];
    __syncthreads();
    const int n = jb.n, rpb = DN_THREADS / 4, r = threadIdx.x >> 2, u2 = threadIdx.x & 3;
    const int row = blockIdx.x * rpb + r;
    const bool live = row < w.nrows;
    float dw[5] = {};
    int a[5][4] = {};
    if (live) {
        const block_q4_0* bq = (const block_q4_0*) (moe_expert(w, jb.w) + (size_t) row * w.row_a) + u2 * 5;
#pragma unroll
        for (int k = 0; k < 5; ++k) {
#if FNX_HIP
            dw[k] = __half2float(__ldg(&bq[k].d));
            const uint16_t* q = reinterpret_cast<const uint16_t*>(bq[k].qs);
            a[k][0] = ((int) __ldg(q + 0)) | ((int) __ldg(q + 1) << 16);
            a[k][1] = ((int) __ldg(q + 2)) | ((int) __ldg(q + 3) << 16);
            a[k][2] = ((int) __ldg(q + 4)) | ((int) __ldg(q + 5) << 16);
            a[k][3] = ((int) __ldg(q + 6)) | ((int) __ldg(q + 7) << 16);
#else
            dw[k] = __half2float(__ldcs(&bq[k].d));
            const uint16_t* q = reinterpret_cast<const uint16_t*>(bq[k].qs);
            a[k][0] = ((int) __ldcs(q + 0)) | ((int) __ldcs(q + 1) << 16);
            a[k][1] = ((int) __ldcs(q + 2)) | ((int) __ldcs(q + 3) << 16);
            a[k][2] = ((int) __ldcs(q + 4)) | ((int) __ldcs(q + 5) << 16);
            a[k][3] = ((int) __ldcs(q + 6)) | ((int) __ldcs(q + 7) << 16);
#endif
        }
    }
#pragma unroll
    for (int j = 0; j < TT; ++j) {
        if (j >= n) break;
        float val = 0.f;
#pragma unroll
        for (int k = 0; k < 5; ++k) {
            const block_q8_1* hy = &g_moe_hq[jb.y[j]][u2 * 5 + k];
            const int* yq = reinterpret_cast<const int*>(hy->qs);
            int s = qd_dp4a((a[k][0] >> 0) & 0x0F0F0F0F, __ldg(yq + 0), 0);
            s = qd_dp4a((a[k][0] >> 4) & 0x0F0F0F0F, __ldg(yq + 4), s);
            s = qd_dp4a((a[k][1] >> 0) & 0x0F0F0F0F, __ldg(yq + 1), s);
            s = qd_dp4a((a[k][1] >> 4) & 0x0F0F0F0F, __ldg(yq + 5), s);
            s = qd_dp4a((a[k][2] >> 0) & 0x0F0F0F0F, __ldg(yq + 2), s);
            s = qd_dp4a((a[k][2] >> 4) & 0x0F0F0F0F, __ldg(yq + 6), s);
            s = qd_dp4a((a[k][3] >> 0) & 0x0F0F0F0F, __ldg(yq + 3), s);
            s = qd_dp4a((a[k][3] >> 4) & 0x0F0F0F0F, __ldg(yq + 7), s);
            const float2 ds = __half22float2(__ldg(&hy->ds));
            val += dw[k] * ((float) s * ds.x - 8.0f * ds.y);
        }
        val += __shfl_xor_sync(0xffffffffu, val, 2);
        val += __shfl_xor_sync(0xffffffffu, val, 1);
        if (live && u2 == 0) out[(size_t) jb.out[j] * w.nrows + row] = val;
    }
}

// Fast IQ4_NL down for ffs == 640 (Flash-Next: nb = 20 blocks/row, 4 lanes/row x 5 blocks/lane, 64 rows/block):
// weights loaded once via __ldcs and unpacked with get_int_from_table_16, activation g_moe_hq via __ldg, zero dn_part
// SMEM, 2-step warp shuffle reduction across the 4 lanes.
template <int TT>
__global__ void __launch_bounds__(DN_THREADS) k_moe_down_iq4_nl_640(
    MoeW w, const Job* __restrict__ jobs, const int* __restrict__ njobs, float* __restrict__ out) {
    const int ji = blockIdx.y;
    if (ji >= *njobs) return;
    __shared__ Job jb;
    if (threadIdx.x < (int) (sizeof(Job) / 4))
        reinterpret_cast<int*>(&jb)[threadIdx.x] = reinterpret_cast<const int*>(jobs + ji)[threadIdx.x];
    __syncthreads();
    const int n = jb.n, rpb = DN_THREADS / 4, r = threadIdx.x >> 2, u2 = threadIdx.x & 3;
    const int row = blockIdx.x * rpb + r;
    const bool live = row < w.nrows;
    float dw[5] = {};
    int a[5][4] = {};
    if (live) {
        const block_iq4_nl* bq = (const block_iq4_nl*) (moe_expert(w, jb.w) + (size_t) row * w.row_a) + u2 * 5;
#pragma unroll
        for (int k = 0; k < 5; ++k) {
#if FNX_HIP
            dw[k] = __half2float(__ldg(&bq[k].d));
            const uint16_t* q = reinterpret_cast<const uint16_t*>(bq[k].qs);
            a[k][0] = ((int) __ldg(q + 0)) | ((int) __ldg(q + 1) << 16);
            a[k][1] = ((int) __ldg(q + 2)) | ((int) __ldg(q + 3) << 16);
            a[k][2] = ((int) __ldg(q + 4)) | ((int) __ldg(q + 5) << 16);
            a[k][3] = ((int) __ldg(q + 6)) | ((int) __ldg(q + 7) << 16);
#else
            dw[k] = __half2float(__ldcs(&bq[k].d));
            const uint16_t* q = reinterpret_cast<const uint16_t*>(bq[k].qs);
            a[k][0] = ((int) __ldcs(q + 0)) | ((int) __ldcs(q + 1) << 16);
            a[k][1] = ((int) __ldcs(q + 2)) | ((int) __ldcs(q + 3) << 16);
            a[k][2] = ((int) __ldcs(q + 4)) | ((int) __ldcs(q + 5) << 16);
            a[k][3] = ((int) __ldcs(q + 6)) | ((int) __ldcs(q + 7) << 16);
#endif
        }
    }
    const int8_t* lut = reinterpret_cast<const int8_t*>(kvalues_iq4nl);
    int2 p[5][4];
#pragma unroll
    for (int k = 0; k < 5; ++k) {
        p[k][0] = get_int_from_table_16(a[k][0], lut);
        p[k][1] = get_int_from_table_16(a[k][1], lut);
        p[k][2] = get_int_from_table_16(a[k][2], lut);
        p[k][3] = get_int_from_table_16(a[k][3], lut);
    }
#pragma unroll
    for (int j = 0; j < TT; ++j) {
        if (j >= n) break;
        float val = 0.f;
#pragma unroll
        for (int k = 0; k < 5; ++k) {
            const block_q8_1* hy = &g_moe_hq[jb.y[j]][u2 * 5 + k];
            const int* yq = reinterpret_cast<const int*>(hy->qs);
            int s = qd_dp4a(p[k][0].x, __ldg(yq + 0), 0);
            s = qd_dp4a(p[k][0].y, __ldg(yq + 4), s);
            s = qd_dp4a(p[k][1].x, __ldg(yq + 1), s);
            s = qd_dp4a(p[k][1].y, __ldg(yq + 5), s);
            s = qd_dp4a(p[k][2].x, __ldg(yq + 2), s);
            s = qd_dp4a(p[k][2].y, __ldg(yq + 6), s);
            s = qd_dp4a(p[k][3].x, __ldg(yq + 3), s);
            s = qd_dp4a(p[k][3].y, __ldg(yq + 7), s);
            const float d8 = __low2float(__ldg(&hy->ds));
            val += (dw[k] * d8) * (float) s;
        }
        val += __shfl_xor_sync(0xffffffffu, val, 2);
        val += __shfl_xor_sync(0xffffffffu, val, 1);
        if (live && u2 == 0) out[(size_t) jb.out[j] * w.nrows + row] = val;
    }
}

// Q4_0 / IQ4_NL down for ffs == 640 with the block's 32 rows (360 B each) staged in shared memory: the direct kernels'
// 2-byte per-block loads touch ~23 sectors a warp instruction; here the weights come in as coalesced 16-byte streaming
// loads, then 4 lanes/row x 5 blocks/lane read shared memory in the same lane and block order (bitwise the same sums).
template <GgmlType TA, int TT>
__global__ void __launch_bounds__(128) k_moe_down_640_sm(
    MoeW w, const Job* __restrict__ jobs, const int* __restrict__ njobs, float* __restrict__ out) {
    const int ji = blockIdx.y;
    if (ji >= *njobs) return;
    __shared__ Job jb;
    __shared__ __align__(16) unsigned char wbuf[32 * 360];
    if (threadIdx.x < (int) (sizeof(Job) / 4))
        reinterpret_cast<int*>(&jb)[threadIdx.x] = reinterpret_cast<const int*>(jobs + ji)[threadIdx.x];
    __syncthreads();
    const int row0 = blockIdx.x * 32, nblk = min(32, w.nrows - row0);
    const char* base = moe_expert(w, jb.w) + (size_t) row0 * w.row_a;
    const int nbytes = nblk * 360, n16 = nbytes >> 4;
    const uint4* src = reinterpret_cast<const uint4*>(base);
    uint4* dst = reinterpret_cast<uint4*>(wbuf);
    for (int i = threadIdx.x; i < n16; i += 128) dst[i] = __ldcs(src + i);
    for (int i = (n16 << 4) + threadIdx.x; i < nbytes; i += 128) wbuf[i] = (unsigned char) base[i];
    __syncthreads();
    const int n = jb.n, r = threadIdx.x >> 2, u2 = threadIdx.x & 3;
    const int row = row0 + r;
    const bool live = r < nblk;
    float dw[5] = {};
    int a[5][4] = {};
    if (live) {
        if constexpr (TA == T_Q4_0) {
            const block_q4_0* bq = reinterpret_cast<const block_q4_0*>(wbuf + r * 360) + u2 * 5;
#pragma unroll
            for (int k = 0; k < 5; ++k) {
                dw[k] = __half2float(bq[k].d);
                const uint16_t* q = reinterpret_cast<const uint16_t*>(bq[k].qs);
                a[k][0] = ((int) q[0]) | ((int) q[1] << 16);
                a[k][1] = ((int) q[2]) | ((int) q[3] << 16);
                a[k][2] = ((int) q[4]) | ((int) q[5] << 16);
                a[k][3] = ((int) q[6]) | ((int) q[7] << 16);
            }
        } else {
            const block_iq4_nl* bq = reinterpret_cast<const block_iq4_nl*>(wbuf + r * 360) + u2 * 5;
#pragma unroll
            for (int k = 0; k < 5; ++k) {
                dw[k] = __half2float(bq[k].d);
                const uint16_t* q = reinterpret_cast<const uint16_t*>(bq[k].qs);
                a[k][0] = ((int) q[0]) | ((int) q[1] << 16);
                a[k][1] = ((int) q[2]) | ((int) q[3] << 16);
                a[k][2] = ((int) q[4]) | ((int) q[5] << 16);
                a[k][3] = ((int) q[6]) | ((int) q[7] << 16);
            }
        }
    }
    if constexpr (TA == T_Q4_0) {
#pragma unroll
        for (int j = 0; j < TT; ++j) {
            if (j >= n) break;
            float val = 0.f;
#pragma unroll
            for (int k = 0; k < 5; ++k) {
                const block_q8_1* hy = &g_moe_hq[jb.y[j]][u2 * 5 + k];
                const int* yq = reinterpret_cast<const int*>(hy->qs);
                int s = qd_dp4a((a[k][0] >> 0) & 0x0F0F0F0F, __ldg(yq + 0), 0);
                s = qd_dp4a((a[k][0] >> 4) & 0x0F0F0F0F, __ldg(yq + 4), s);
                s = qd_dp4a((a[k][1] >> 0) & 0x0F0F0F0F, __ldg(yq + 1), s);
                s = qd_dp4a((a[k][1] >> 4) & 0x0F0F0F0F, __ldg(yq + 5), s);
                s = qd_dp4a((a[k][2] >> 0) & 0x0F0F0F0F, __ldg(yq + 2), s);
                s = qd_dp4a((a[k][2] >> 4) & 0x0F0F0F0F, __ldg(yq + 6), s);
                s = qd_dp4a((a[k][3] >> 0) & 0x0F0F0F0F, __ldg(yq + 3), s);
                s = qd_dp4a((a[k][3] >> 4) & 0x0F0F0F0F, __ldg(yq + 7), s);
                const float2 ds = __half22float2(__ldg(&hy->ds));
                val += dw[k] * ((float) s * ds.x - 8.0f * ds.y);
            }
            val += __shfl_xor_sync(0xffffffffu, val, 2);
            val += __shfl_xor_sync(0xffffffffu, val, 1);
            if (live && u2 == 0) out[(size_t) jb.out[j] * w.nrows + row] = val;
        }
    } else {
        const int8_t* lut = reinterpret_cast<const int8_t*>(kvalues_iq4nl);
        int2 p[5][4];
#pragma unroll
        for (int k = 0; k < 5; ++k) {
            p[k][0] = get_int_from_table_16(a[k][0], lut);
            p[k][1] = get_int_from_table_16(a[k][1], lut);
            p[k][2] = get_int_from_table_16(a[k][2], lut);
            p[k][3] = get_int_from_table_16(a[k][3], lut);
        }
#pragma unroll
        for (int j = 0; j < TT; ++j) {
            if (j >= n) break;
            float val = 0.f;
#pragma unroll
            for (int k = 0; k < 5; ++k) {
                const block_q8_1* hy = &g_moe_hq[jb.y[j]][u2 * 5 + k];
                const int* yq = reinterpret_cast<const int*>(hy->qs);
                int s = qd_dp4a(p[k][0].x, __ldg(yq + 0), 0);
                s = qd_dp4a(p[k][0].y, __ldg(yq + 4), s);
                s = qd_dp4a(p[k][1].x, __ldg(yq + 1), s);
                s = qd_dp4a(p[k][1].y, __ldg(yq + 5), s);
                s = qd_dp4a(p[k][2].x, __ldg(yq + 2), s);
                s = qd_dp4a(p[k][2].y, __ldg(yq + 6), s);
                s = qd_dp4a(p[k][3].x, __ldg(yq + 3), s);
                s = qd_dp4a(p[k][3].y, __ldg(yq + 7), s);
                const float d8 = __low2float(__ldg(&hy->ds));
                val += (dw[k] * d8) * (float) s;
            }
            val += __shfl_xor_sync(0xffffffffu, val, 2);
            val += __shfl_xor_sync(0xffffffffu, val, 1);
            if (live && u2 == 0) out[(size_t) jb.out[j] * w.nrows + row] = val;
        }
    }
}

// PRE: the pairs' h made by k_moe_h (past 8 rows: kbench 16 rows 82.9 -> 70.7 us); else each block makes its own (the
// extra launch costs more than it saves: 5 rows 30.7 -> 31.7)
template <GgmlType TA, bool PRE>
__global__ void __launch_bounds__(DN_THREADS) k_moe_down(MoeW w, const Job* __restrict__ jobs, const int* __restrict__ njobs,
                                                        const float* __restrict__ gu, float* __restrict__ out) {
    const int ji = blockIdx.y;
    if (ji >= *njobs) return;
    __shared__ Job jb;
    __shared__ block_q8_1 hq[MAXT][DN_MAXB];
    extern __shared__ float dn_part[];   // [the window's T][DN_THREADS] (launched with that much): MAXT's would halve the
    float(*part)[DN_THREADS] = reinterpret_cast<float(*)[DN_THREADS]>(dn_part);   // blocks an SM holds
    if (threadIdx.x == 0) jb = jobs[ji];
    __syncthreads();
    constexpr int U = qtraits<TA>::qk;   // columns per unit: one weight block
    const int ffs = w.ncols, nq = ffs / DN_U, nu = ffs / U, n = jb.n;
    if constexpr (PRE) {
        static_assert(sizeof(block_q8_1) == 36, "a q8_1 block is 9 words");
        for (int q = threadIdx.x; q < n * nq * 9; q += DN_THREADS) {
            const int jb9 = q / 9, j = jb9 / nq, b = jb9 % nq;
            reinterpret_cast<int*>(&hq[j][b])[q % 9] = reinterpret_cast<const int*>(&g_moe_hq[jb.y[j]][b])[q % 9];
        }
    } else {
        const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
        for (int q = warp; q < n * nq; q += DN_THREADS / 32) {
            const int j = q / nq, b = q % nq;
            const float* g = gu + (size_t) jb.y[j] * 2 * ffs;
            const float xi = silu_(g[b * 32 + lane]) * g[ffs + b * 32 + lane];
            const float amax = wmax(fabsf(xi)), sm = wsum(xi);
            const float d = amax / 127.0f;
            hq[j][b].qs[lane] = amax == 0.0f ? 0 : (int8_t) roundf(xi / d);
            if (lane == 0) hq[j][b].ds = make_half2(__float2half(d), __float2half(sm));
        }
    }
    __syncthreads();
    const int rpb = DN_THREADS / nu, r = threadIdx.x / nu, u = threadIdx.x % nu;
    const int row = blockIdx.x * rpb + r;
    const bool live = r < rpb && row < w.nrows;
    if (live) {
        const char* wr = moe_expert(w, jb.w) + (size_t) row * w.row_a;
        for (int j = 0; j < n; ++j) part[j][threadIdx.x] = unit_dot<TA, U>(wr, u, hq[j]);
    }
    __syncthreads();
    for (int e = threadIdx.x; e < n * rpb; e += DN_THREADS) {
        const int j = e / rpb, rr = e % rpb, orow = blockIdx.x * rpb + rr;
        if (orow >= w.nrows) continue;
        float s = 0.f;
        for (int k = 0; k < nu; ++k) s += part[j][rr * nu + k];
        out[(size_t) jb.out[j] * w.nrows + orow] = s;
    }
}

template <GgmlType type> constexpr int per_block_of() { return qtraits<type>::qi / vdr_of<type>(); }
template <GgmlType type> constexpr bool unit_ok(int U) { return U % qtraits<type>::qk == 0; }

// lanes per row: enough to keep every block of a row busy (as mmvq picks them)
template <GgmlType TA> int moe_g(int ncols) {
    constexpr int pa = per_block_of<TA>();
    const int lanes = (ncols / qtraits<TA>::qk) * pa;
    int G = pa;
    while (G < lanes && G < 32) G *= 2;
    return G;
}

// k_moe_gu for BigJobs: the job's pairs MAXT at a time through the row
template <GgmlType TA, int G>
__global__ void __launch_bounds__(MMVQ_THREADS) k_moe_gu_big(MoeW w, const BigJob* __restrict__ jobs, const int* __restrict__ njobs,
                                                           const block_q8_1* __restrict__ y, float* __restrict__ out) {
    const int ji = blockIdx.y;
    if (ji >= *njobs) return;
    __shared__ BigJob jb;
    load_bigjob(jb, jobs + ji);
    const int row = blockIdx.x * (MMVQ_THREADS / G) + threadIdx.x / G;
    const bool live = row < w.nrows;
    const int r = live ? row : 0;
#pragma unroll 1
    for (int b0 = 0; b0 < jb.n; b0 += MAXT) {
        const int nb = min(MAXT, jb.n - b0);
        float tmp[MAXT] = {};
        job_rows<TA, G, MAXT>(moe_expert(w, jb.w) + (size_t) r * w.row_a, live, w.ncols, nb, y, jb.y + b0, w.ncols / 32, tmp);
        job_store<G>(tmp, nb, live, row, jb.out + b0, out, w.nrows);
    }
}

// k_moe_down for BigJobs: per MAXT pairs, their h into shared memory, the dots, the sums
template <GgmlType TA>
__global__ void __launch_bounds__(DN_THREADS) k_moe_down_big(MoeW w, const BigJob* __restrict__ jobs, const int* __restrict__ njobs,
                                                            const float* __restrict__ gu, float* __restrict__ out) {
    const int ji = blockIdx.y;
    if (ji >= *njobs) return;
    __shared__ BigJob jb;
    __shared__ block_q8_1 hq[MAXT][DN_MAXB];
    __shared__ float part[MAXT][DN_THREADS];
    load_bigjob(jb, jobs + ji);
    constexpr int U = qtraits<TA>::qk;
    const int ffs = w.ncols, nq = ffs / DN_U, nu = ffs / U, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int rpb = DN_THREADS / nu, r = threadIdx.x / nu, u = threadIdx.x % nu;
    const int row = blockIdx.x * rpb + r;
    const bool live = r < rpb && row < w.nrows;
    const char* wr = moe_expert(w, jb.w) + (size_t) (live ? row : 0) * w.row_a;
#pragma unroll 1
    for (int b0 = 0; b0 < jb.n; b0 += MAXT) {
        const int n = min(MAXT, jb.n - b0);
        for (int q = warp; q < n * nq; q += DN_THREADS / 32) {
            const int j = q / nq, b = q % nq;
            const float* g = gu + (size_t) jb.y[b0 + j] * 2 * ffs;
            const float xi = silu_(g[b * 32 + lane]) * g[ffs + b * 32 + lane];
            const float amax = wmax(fabsf(xi)), sm = wsum(xi);
            const float d = amax / 127.0f;
            hq[j][b].qs[lane] = amax == 0.0f ? 0 : (int8_t) roundf(xi / d);
            if (lane == 0) hq[j][b].ds = make_half2(__float2half(d), __float2half(sm));
        }
        __syncthreads();
        if (live)
            for (int j = 0; j < n; ++j) part[j][threadIdx.x] = unit_dot<TA, U>(wr, u, hq[j]);
        __syncthreads();
        for (int e = threadIdx.x; e < n * rpb; e += DN_THREADS) {
            const int j = e / rpb, rr = e % rpb, orow = blockIdx.x * rpb + rr;
            if (orow >= w.nrows) continue;
            float s = 0.f;
            for (int k = 0; k < nu; ++k) s += part[j][rr * nu + k];
            out[(size_t) jb.out[b0 + j] * w.nrows + orow] = s;
        }
        __syncthreads();
    }
}

template <GgmlType TA>
void moe_launch_big(bool down, const MoeW& w, const BigJob* jobs, const int* njobs, int njobs_cap, const void* in, float* out,
                    cudaStream_t s) {
    if (down) {
        constexpr int U = qtraits<TA>::qk;
        if (w.ncols % U || w.ncols % DN_U || w.ncols / DN_U > DN_MAXB)
            throw std::runtime_error("moe_down: shape or type does not fit the units");
        const int rpb = DN_THREADS / (w.ncols / U);
        k_moe_down_big<TA><<<dim3((w.nrows + rpb - 1) / rpb, njobs_cap), DN_THREADS, 0, s>>>(w, jobs, njobs, (const float*) in, out);
        return;
    }
    const int G = moe_g<TA>(w.ncols);
#define FNX_MB(g)                                                                                                        \
    {                                                                                                                    \
        const dim3 grid((w.nrows + MMVQ_THREADS / g - 1) / (MMVQ_THREADS / g), njobs_cap);                              \
        k_moe_gu_big<TA, g><<<grid, MMVQ_THREADS, 0, s>>>(w, jobs, njobs, (const block_q8_1*) in, out);                 \
        return;                                                                                                          \
    }
    if constexpr (per_block_of<TA>() <= 4) { if (G == 4) FNX_MB(4) }
    if constexpr (per_block_of<TA>() <= 8) { if (G == 8) FNX_MB(8) }
    if constexpr (per_block_of<TA>() <= 16) { if (G == 16) FNX_MB(16) }
    FNX_MB(32)
#undef FNX_MB
}

// the gate|up kernel for a window of T rows (a job holds at most T)
template <GgmlType TA, int G>
void gu_launch(int T, dim3 grid, cudaStream_t s, const MoeW& w, const Job* jobs, const int* njobs, const block_q8_1* y, float* out) {
    switch (T) {
        case 1: k_moe_gu<TA, G, 1><<<grid, MMVQ_THREADS, 0, s>>>(w, jobs, njobs, y, out); break;
        case 2: k_moe_gu<TA, G, 2><<<grid, MMVQ_THREADS, 0, s>>>(w, jobs, njobs, y, out); break;
        case 3: k_moe_gu<TA, G, 3><<<grid, MMVQ_THREADS, 0, s>>>(w, jobs, njobs, y, out); break;
        case 4: k_moe_gu<TA, G, 4><<<grid, MMVQ_THREADS, 0, s>>>(w, jobs, njobs, y, out); break;
        case 5: k_moe_gu<TA, G, 5><<<grid, MMVQ_THREADS, 0, s>>>(w, jobs, njobs, y, out); break;
        case 6: k_moe_gu<TA, G, 6><<<grid, MMVQ_THREADS, 0, s>>>(w, jobs, njobs, y, out); break;
        case 7: k_moe_gu<TA, G, 7><<<grid, MMVQ_THREADS, 0, s>>>(w, jobs, njobs, y, out); break;
        case 8: k_moe_gu<TA, G, 8><<<grid, MMVQ_THREADS, 0, s>>>(w, jobs, njobs, y, out); break;
        case 9: k_moe_gu<TA, G, 9><<<grid, MMVQ_THREADS, 0, s>>>(w, jobs, njobs, y, out); break;
        case 10: k_moe_gu<TA, G, 10><<<grid, MMVQ_THREADS, 0, s>>>(w, jobs, njobs, y, out); break;
        case 11: k_moe_gu<TA, G, 11><<<grid, MMVQ_THREADS, 0, s>>>(w, jobs, njobs, y, out); break;
        case 12: k_moe_gu<TA, G, 12><<<grid, MMVQ_THREADS, 0, s>>>(w, jobs, njobs, y, out); break;
        case 13: k_moe_gu<TA, G, 13><<<grid, MMVQ_THREADS, 0, s>>>(w, jobs, njobs, y, out); break;
        case 14: k_moe_gu<TA, G, 14><<<grid, MMVQ_THREADS, 0, s>>>(w, jobs, njobs, y, out); break;
        case 15: k_moe_gu<TA, G, 15><<<grid, MMVQ_THREADS, 0, s>>>(w, jobs, njobs, y, out); break;
        case 16: k_moe_gu<TA, G, 16><<<grid, MMVQ_THREADS, 0, s>>>(w, jobs, njobs, y, out); break;
        default: throw std::runtime_error("moe gate|up: T out of range");
    }
}

#if !FNX_HIP
// ---- IQ3_S / IQ3_XXS gate|up decode (sm75): the codebook staged in shared memory, each weight block decoded
// once into registers (Iq3W) and applied to every token of the job; the arithmetic is the same integer
// arithmetic as vec_dot_iq3_s_q8_1 / vec_dot_iq3_xxs_q8_1 (SWAR sign negation instead of __vcmpne4/__vsub4,
// which sm75 emulates in ~16 instructions each). Table layout follows Shale's stage_iq_grid; the sign masks
// are built arithmetically (4 bits -> 4 byte masks in 3 ops, as Shale's swar_sign4) instead of a second table.
__device__ __forceinline__ uint32_t sign_mask4(uint32_t nib) {
    return (((nib * 0x00204081u) & 0x01010101u) * 0xFFu);
}

struct Iq3W { int g[8]; int ls; float dw; };

// block_iq3_s: 9-bit grid indices (64 B qs + 8 B qh), 32 B signs, 4 B scales; iqs in {0,2,..,14}
__device__ __forceinline__ Iq3W iq3s_load(const char* __restrict__ wr, int kbx, int iqs, const uint32_t* __restrict__ s_grid) {
    const block_iq3_s* bq3 = (const block_iq3_s*) wr + kbx;
    const uint16_t* q16 = (const uint16_t*) bq3->qs;   // block base is 2-byte aligned: 16-bit streaming loads
    const uint32_t qlo = (uint32_t) __ldcs(q16 + 2 * iqs) | ((uint32_t) __ldcs(q16 + 2 * iqs + 1) << 16);
    const uint32_t qhi = (uint32_t) __ldcs(q16 + 2 * iqs + 2) | ((uint32_t) __ldcs(q16 + 2 * iqs + 3) << 16);
    const uint32_t qh = __ldcs(reinterpret_cast<const uint8_t*>(bq3->qh) + iqs / 2);
    const uint16_t* s16 = (const uint16_t*) bq3->signs;
    const uint32_t sgn = (uint32_t) __ldcs(s16 + iqs) | ((uint32_t) __ldcs(s16 + iqs + 1) << 16);
    Iq3W r;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const uint32_t qw = (l0 < 4) ? qlo : qhi;
        const uint32_t sh = (l0 & 2) ? 16 : 0;
        const uint32_t q0 = (qw >> sh) & 0xFFu;
        const uint32_t q1 = (qw >> (sh + 8)) & 0xFFu;
        const uint32_t g0 = s_grid[q0 | ((qh << (8 - l0)) & 0x100u)];
        const uint32_t g1 = s_grid[q1 | ((qh << (7 - l0)) & 0x100u)];
        const uint32_t sb = (sgn >> ((l0 >> 1) * 8)) & 0xFFu;
        const uint32_t ml = sign_mask4(sb & 0xFu), mh = sign_mask4(sb >> 4);
        r.g[l0 + 0] = (int) ((g0 ^ ml) + (ml & 0x01010101u));
        r.g[l0 + 1] = (int) ((g1 ^ mh) + (mh & 0x01010101u));
    }
    r.ls = 1 + 2 * ((__ldcs(reinterpret_cast<const uint8_t*>(bq3->scales) + iqs / 4) >> ((iqs << 1) & 0x04)) & 0x0F);
    r.dw = __half2float(__ldcs(&bq3->d));
    return r;
}

__device__ __forceinline__ float iq3s_apply(const Iq3W& w, const block_q8_1* __restrict__ bq8_1, int iqs) {
    const int* u = reinterpret_cast<const int*>(bq8_1[iqs / 2].qs);
    int sumi = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) sumi = qd_dp4a(w.g[j], __ldg(u + j), sumi);
    sumi *= w.ls;
    const float d = w.dw * __low2float(__ldg(&bq8_1[iqs / 2].ds));
    return d * sumi;
}

// block_iq3_xxs: 8-bit grid indices (64 B) then 32 B signs/scales; iqs in {0,2,..,14}
__device__ __forceinline__ Iq3W iq3xxs_load(const char* __restrict__ wr, int kbx, int iqs, const uint32_t* __restrict__ s_grid) {
    const block_iq3_xxs* bq3 = (const block_iq3_xxs*) wr + kbx;
    const uint16_t* q16 = (const uint16_t*) bq3->qs;
    const uint32_t qlo = (uint32_t) __ldcs(q16 + 2 * iqs) | ((uint32_t) __ldcs(q16 + 2 * iqs + 1) << 16);
    const uint32_t qhi = (uint32_t) __ldcs(q16 + 2 * iqs + 2) | ((uint32_t) __ldcs(q16 + 2 * iqs + 3) << 16);
    const uint16_t* a16 = (const uint16_t*) (bq3->qs + QK_K / 16 * 4);   // byte offset 64
    const uint32_t aux32 = (uint32_t) __ldcs(a16 + iqs) | ((uint32_t) __ldcs(a16 + iqs + 1) << 16);
    Iq3W r;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const uint32_t qw = (l0 < 4) ? qlo : qhi;
        const uint32_t sh = (l0 & 2) ? 16 : 0;
        const uint32_t q0 = (qw >> sh) & 0xFFu;
        const uint32_t q1 = (qw >> (sh + 8)) & 0xFFu;
        const uint32_t g0 = s_grid[q0], g1 = s_grid[q1];
        const uint32_t v = (aux32 >> (7 * l0 / 2)) & 0x7Fu;
        const uint32_t s8 = v | ((__popc(v) & 1u) << 7);   // 8th sign = parity of the 7 (as Shale's stage_iq3xxs_masks)
        const uint32_t ml = sign_mask4(s8 & 0xFu), mh = sign_mask4(s8 >> 4);
        r.g[l0 + 0] = (int) ((g0 ^ ml) + (ml & 0x01010101u));
        r.g[l0 + 1] = (int) ((g1 ^ mh) + (mh & 0x01010101u));
    }
    r.ls = (int) (aux32 >> 28);
    r.dw = __half2float(__ldcs(&bq3->d));
    return r;
}

__device__ __forceinline__ float iq3xxs_apply(const Iq3W& w, const block_q8_1* __restrict__ bq8_1, int iqs) {
    const int* u = reinterpret_cast<const int*>(bq8_1[iqs / 2].qs);
    int sumi = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) sumi = qd_dp4a(w.g[j], __ldg(u + j), sumi);
    sumi = (w.ls * sumi + sumi / 2) / 2;
    const float d = w.dw * __low2float(__ldg(&bq8_1[iqs / 2].ds));
    return d * sumi;
}

// block_iq2_s: 10-bit grid indices (the 1024-entry 8-byte grid staged in shared memory), 2-bit signs, 4-bit scales;
// iqs in {0,2,..,14}. SWAR sign masks as iq3s; the same integer arithmetic as vec_dot_iq2_s_q8_1
struct Iq2W { int g[8]; int ls0, ls1; float dw; };

__device__ __forceinline__ Iq2W iq2s_load(const char* __restrict__ wr, int kbx, int iqs, const uint64_t* __restrict__ s_grid) {
    const block_iq2_s* bq2 = (const block_iq2_s*) wr + kbx;
    const uint16_t* q16 = (const uint16_t*) bq2->qs;
    const int qs_packed = (int) __ldcs(q16 + iqs) | ((int) __ldcs(q16 + iqs + 1) << 16);
    const int signs_packed = (int) __ldcs(q16 + 16 + iqs) | ((int) __ldcs(q16 + 16 + iqs + 1) << 16);
    const uint32_t qh = __ldcs(bq2->qh + (iqs >> 1));
    const uint8_t sc = __ldcs(bq2->scales + (iqs >> 1));
    Iq2W r;
    r.ls0 = sc & 0x0F;
    r.ls1 = sc >> 4;
    r.dw = __half2float(__ldcs(&bq2->d));
    const uint8_t* qs8 = (const uint8_t*) &qs_packed;
    const uint8_t* sg8 = (const uint8_t*) &signs_packed;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const uint32_t idx = (uint32_t) qs8[l0 >> 1] | ((qh << (8 - l0)) & 0x300u);
        const uint64_t g64 = s_grid[idx];
        const uint32_t sb = sg8[l0 >> 1];
        const uint32_t m0 = sign_mask4(sb & 0x0Fu), m1 = sign_mask4(sb >> 4);
        r.g[l0] = (int) (((uint32_t) g64 ^ m0) + (m0 & 0x01010101u));
        r.g[l0 + 1] = (int) (((uint32_t) (g64 >> 32) ^ m1) + (m1 & 0x01010101u));
    }
    return r;
}

__device__ __forceinline__ float iq2s_apply(const Iq2W& w, const block_q8_1* __restrict__ bq8_1, int iqs) {
    const int* u = reinterpret_cast<const int*>(bq8_1[iqs >> 1].qs);
    int s0 = qd_dp4a(w.g[0], __ldg(u + 0), 0);
    s0 = qd_dp4a(w.g[1], __ldg(u + 1), s0);
    s0 = qd_dp4a(w.g[2], __ldg(u + 2), s0);
    s0 = qd_dp4a(w.g[3], __ldg(u + 3), s0);
    int s1 = qd_dp4a(w.g[4], __ldg(u + 4), 0);
    s1 = qd_dp4a(w.g[5], __ldg(u + 5), s1);
    s1 = qd_dp4a(w.g[6], __ldg(u + 6), s1);
    s1 = qd_dp4a(w.g[7], __ldg(u + 7), s1);
    const int sumi = (s0 * w.ls0 + s1 * w.ls1 + (s0 + s1) / 2) / 4;
    const float d = w.dw * __low2float(__ldg(&bq8_1[iqs >> 1].ds));
    return d * sumi;
}

// rows of one job with the IQ3/IQ2 weights decoded once per block and applied to every token of the job
template <GgmlType type, int G, int TT>
__device__ __forceinline__ void job_rows_iq3(const char* wr, bool live, int ncols, int n, const block_q8_1* y, const int* ys,
                                             int y_stride, float* tmp, const void* __restrict__ s_grid) {
    constexpr int qk = qtraits<type>::qk, qi = qtraits<type>::qi, vdr = vdr_of<type>();
    constexpr int per_block = qi / vdr, bpi = G / per_block;
    const int gl = threadIdx.x % G, bpr = ncols / qk;
    if (!live) return;
#pragma unroll 8
    for (int kbx = gl / per_block; kbx < bpr; kbx += bpi) {
        const int kby = kbx * (qk / QK8_1), kqs = vdr * (gl % per_block);
        if constexpr (type == T_IQ2_S) {
            const Iq2W w = iq2s_load(wr, kbx, kqs, (const uint64_t*) s_grid);
#pragma unroll
            for (int j = 0; j < TT; ++j)
                if (j < n) tmp[j] += iq2s_apply(w, y + (size_t) ys[j] * y_stride + kby, kqs);
        } else {
            Iq3W w;
            if constexpr (type == T_IQ3_S) w = iq3s_load(wr, kbx, kqs, (const uint32_t*) s_grid);
            else w = iq3xxs_load(wr, kbx, kqs, (const uint32_t*) s_grid);
#pragma unroll
            for (int j = 0; j < TT; ++j) {
                if (j < n) {
                    const block_q8_1* yj = y + (size_t) ys[j] * y_stride + kby;
                    if constexpr (type == T_IQ3_S) tmp[j] += iq3s_apply(w, yj, kqs);
                    else tmp[j] += iq3xxs_apply(w, yj, kqs);
                }
            }
        }
    }
}
#endif

// gate|up with the shared expert's swiglu and down as extra rows of blocks (the other expert types' version of k_moe_gu_q4k's sd rows): 256-thread blocks (the shared
// expert's q8s blocks are Q8S_THREADS wide), G lanes a row as k_moe_gu has them, so every row sums its terms in the same order and the answers are the same bits
template <GgmlType TA, int G, int TT>
__global__ void __launch_bounds__(Q8S_THREADS) k_moe_gu_sd(MoeW w, const Job* __restrict__ jobs, const int* __restrict__ njobs,
                                                         const block_q8_1* __restrict__ y, float* __restrict__ out, const ShexpDown sd, int sd_rows) {
    if ((int) blockIdx.y < sd_rows) {
        shexp_down_blocks<TT>(sd, blockIdx.y * gridDim.x + blockIdx.x, sd_rows * gridDim.x);
        return;
    }
    const int ji = blockIdx.y - sd_rows;
    if (ji >= *njobs) return;
    __shared__ Job jb;
#if !FNX_HIP
    constexpr int SGW = (TA == T_IQ3_S) ? 512 : (TA == T_IQ3_XXS ? 256 : 1);
    __shared__ uint32_t s_grid[SGW];
    __shared__ uint64_t s_grid64[TA == T_IQ2_S ? 1024 : 1];
    if constexpr (TA == T_IQ3_S || TA == T_IQ3_XXS || TA == T_IQ2_S) {
        const int tid = threadIdx.x;
        if (tid < (int) (sizeof(Job) / 4))
            reinterpret_cast<int*>(&jb)[tid] = reinterpret_cast<const int*>(jobs + ji)[tid];
        if constexpr (TA == T_IQ3_S) {
            for (int i = tid; i < 512; i += Q8S_THREADS) s_grid[i] = iq3s_grid[i];
        } else if constexpr (TA == T_IQ3_XXS) {
            for (int i = tid; i < 256; i += Q8S_THREADS) s_grid[i] = iq3xxs_grid[i];
        } else {
            for (int i = tid; i < 1024; i += Q8S_THREADS) s_grid64[i] = iq2s_grid[i];
        }
        __syncthreads();
        const int row = blockIdx.x * (Q8S_THREADS / G) + tid / G;
        const bool live = row < w.nrows;
        const int r = live ? row : 0;
        float tmp[TT] = {};
        if constexpr (TA == T_IQ2_S)
            job_rows_iq3<TA, G, TT>(moe_expert(w, jb.w) + (size_t) r * w.row_a, live, w.ncols, jb.n, y, jb.y, w.ncols / 32, tmp, s_grid64);
        else
            job_rows_iq3<TA, G, TT>(moe_expert(w, jb.w) + (size_t) r * w.row_a, live, w.ncols, jb.n, y, jb.y, w.ncols / 32, tmp, s_grid);
        job_store<G, TT>(tmp, jb.n, live, row, jb.out, out, w.nrows);
        return;
    }
#endif
    if (threadIdx.x == 0) jb = jobs[ji];
    __syncthreads();
    const int row = blockIdx.x * (Q8S_THREADS / G) + threadIdx.x / G;
    const bool live = row < w.nrows;
    const int r = live ? row : 0;
    float tmp[TT] = {};
    job_rows<TA, G, TT>(moe_expert(w, jb.w) + (size_t) r * w.row_a, live, w.ncols, jb.n, y, jb.y, w.ncols / 32, tmp);
    job_store<G, TT>(tmp, jb.n, live, row, jb.out, out, w.nrows);
}

template <GgmlType TA>
void gu_sd_launch(int T, const MoeW& w, const Job* jobs, const int* njobs, int njobs_max, const block_q8_1* y, float* out, cudaStream_t s, const ShexpDown& sd) {
    if (moe_g<TA>(w.ncols) != 32) throw std::runtime_error("moe gate|up: only 32 lanes a row are compiled (rows of N columns)");
    const int gx = (w.nrows + Q8S_THREADS / 32 - 1) / (Q8S_THREADS / 32), sd_blocks = (sd.rows + Q8S_THREADS / 32 - 1) / (Q8S_THREADS / 32);
    const int sd_rows = sd.rows ? (sd_blocks + gx - 1) / gx : 0;
    const dim3 grid(gx, njobs_max + sd_rows);
#define FNX_GS(t) case t: k_moe_gu_sd<TA, 32, t><<<grid, Q8S_THREADS, 0, s>>>(w, jobs, njobs, y, out, sd, sd_rows); break;
    switch (T) {
        FNX_GS(1) FNX_GS(2) FNX_GS(3) FNX_GS(4) FNX_GS(5) FNX_GS(6) FNX_GS(7) FNX_GS(8)
        FNX_GS(9) FNX_GS(10) FNX_GS(11) FNX_GS(12) FNX_GS(13) FNX_GS(14) FNX_GS(15) FNX_GS(16)
        default: throw std::runtime_error("moe gate|up (shared expert): T out of range");
    }
#undef FNX_GS
}

template <GgmlType TA>
void moe_launch(bool down, const MoeW& w, const Job* jobs, const int* njobs, int njobs_max, const void* in, float* out,
                cudaStream_t s, int T) {
    if (down) {
        constexpr int U = qtraits<TA>::qk;
        if (w.ncols % U || w.ncols % DN_U || w.ncols / DN_U > DN_MAXB)
            throw std::runtime_error("moe_down: shape or type does not fit the units");
        const int rpb = DN_THREADS / (w.ncols / U), nh = njobs_max * (w.ncols / DN_U);   // njobs_max: the window's pairs
        if constexpr (TA == T_Q4_0 || TA == T_IQ4_NL) {
            if (w.ncols == 256) {
                if (njobs_max > MAXT * TOPK) throw std::runtime_error("moe_down: more pairs than g_moe_hq holds");
                k_moe_h<<<(nh + 7) / 8, 256, 0, s>>>((const float*) in, w.ncols, njobs_max);
                const dim3 grid4((w.nrows + DN_THREADS / 4 - 1) / (DN_THREADS / 4), njobs_max);
                if constexpr (TA == T_Q4_0) {
                    if (T <= 4) k_moe_down_q4_0_4l<4><<<grid4, DN_THREADS, 0, s>>>(w, jobs, njobs, out);
                    else if (T <= 8) k_moe_down_q4_0_4l<8><<<grid4, DN_THREADS, 0, s>>>(w, jobs, njobs, out);
                    else k_moe_down_q4_0_4l<16><<<grid4, DN_THREADS, 0, s>>>(w, jobs, njobs, out);
                } else {
                    if (T <= 4) k_moe_down_iq4_nl_4l<4><<<grid4, DN_THREADS, 0, s>>>(w, jobs, njobs, out);
                    else if (T <= 8) k_moe_down_iq4_nl_4l<8><<<grid4, DN_THREADS, 0, s>>>(w, jobs, njobs, out);
                    else k_moe_down_iq4_nl_4l<16><<<grid4, DN_THREADS, 0, s>>>(w, jobs, njobs, out);
                }
                return;
            }
            if (w.ncols == 640) {
                if (njobs_max > MAXT * TOPK) throw std::runtime_error("moe_down: more pairs than g_moe_hq holds");
                k_moe_h<<<(nh + 7) / 8, 256, 0, s>>>((const float*) in, w.ncols, njobs_max);
                static const bool dn_sm = env_int("FNX_DN_SM", 1) != 0;
                if (dn_sm && w.row_a == 360) {
                    const dim3 grids((w.nrows + 31) / 32, njobs_max);
                    if constexpr (TA == T_Q4_0) {
                        if (T <= 4) k_moe_down_640_sm<T_Q4_0, 4><<<grids, 128, 0, s>>>(w, jobs, njobs, out);
                        else if (T <= 8) k_moe_down_640_sm<T_Q4_0, 8><<<grids, 128, 0, s>>>(w, jobs, njobs, out);
                        else k_moe_down_640_sm<T_Q4_0, 16><<<grids, 128, 0, s>>>(w, jobs, njobs, out);
                    } else {
                        if (T <= 4) k_moe_down_640_sm<T_IQ4_NL, 4><<<grids, 128, 0, s>>>(w, jobs, njobs, out);
                        else if (T <= 8) k_moe_down_640_sm<T_IQ4_NL, 8><<<grids, 128, 0, s>>>(w, jobs, njobs, out);
                        else k_moe_down_640_sm<T_IQ4_NL, 16><<<grids, 128, 0, s>>>(w, jobs, njobs, out);
                    }
                    return;
                }
                const dim3 grid4((w.nrows + DN_THREADS / 4 - 1) / (DN_THREADS / 4), njobs_max);
                if constexpr (TA == T_Q4_0) {
                    if (T <= 4) k_moe_down_q4_0_640<4><<<grid4, DN_THREADS, 0, s>>>(w, jobs, njobs, out);
                    else if (T <= 8) k_moe_down_q4_0_640<8><<<grid4, DN_THREADS, 0, s>>>(w, jobs, njobs, out);
                    else k_moe_down_q4_0_640<16><<<grid4, DN_THREADS, 0, s>>>(w, jobs, njobs, out);
                } else {
                    if (T <= 4) k_moe_down_iq4_nl_640<4><<<grid4, DN_THREADS, 0, s>>>(w, jobs, njobs, out);
                    else if (T <= 8) k_moe_down_iq4_nl_640<8><<<grid4, DN_THREADS, 0, s>>>(w, jobs, njobs, out);
                    else k_moe_down_iq4_nl_640<16><<<grid4, DN_THREADS, 0, s>>>(w, jobs, njobs, out);
                }
                return;
            }
            if constexpr (TA == T_Q4_0) {
                if (w.ncols == 512) {
                    if (njobs_max > MAXT * TOPK) throw std::runtime_error("moe_down: more pairs than g_moe_hq holds");
                    k_moe_h<<<(nh + 7) / 8, 256, 0, s>>>((const float*) in, w.ncols, njobs_max);
                    const dim3 grid8((w.nrows + DN_THREADS / 8 - 1) / (DN_THREADS / 8), njobs_max);
                    if (T <= 4) k_moe_down_q4_0_8l<4><<<grid8, DN_THREADS, 0, s>>>(w, jobs, njobs, out);
                    else if (T <= 8) k_moe_down_q4_0_8l<8><<<grid8, DN_THREADS, 0, s>>>(w, jobs, njobs, out);
                    else k_moe_down_q4_0_8l<16><<<grid8, DN_THREADS, 0, s>>>(w, jobs, njobs, out);
                    return;
                }
            }
        }
        const dim3 grid((w.nrows + rpb - 1) / rpb, njobs_max);
        const size_t smem = sizeof(float) * T * DN_THREADS;
        if (T > 8) {
            if (njobs_max > MAXT * TOPK) throw std::runtime_error("moe_down: more pairs than g_moe_hq holds");
            k_moe_h<<<(nh + 7) / 8, 256, 0, s>>>((const float*) in, w.ncols, njobs_max);
            k_moe_down<TA, true><<<grid, DN_THREADS, smem, s>>>(w, jobs, njobs, (const float*) in, out);
        } else {
            k_moe_down<TA, false><<<grid, DN_THREADS, smem, s>>>(w, jobs, njobs, (const float*) in, out);
        }
        return;
    }
    // gate|up rows have N columns, where every type's lanes per row come to 32: only that variant is compiled (the
    // others, never used, were 192 of the file's kernels). Q4_K's gate|up has a kernel of its own (moe_q4k.cuh)
    if constexpr (TA == T_Q4_K) {
        throw std::runtime_error("moe gate|up: Q4_K runs gu_q4k_launch");
    } else {
        if (moe_g<TA>(w.ncols) != 32) throw std::runtime_error("moe gate|up: only 32 lanes a row are compiled (rows of N columns)");
        const dim3 grid((w.nrows + MMVQ_THREADS / 32 - 1) / (MMVQ_THREADS / 32), njobs_max);
        gu_launch<TA, 32>(T, grid, s, w, jobs, njobs, (const block_q8_1*) in, out);
    }
}


}  // namespace
