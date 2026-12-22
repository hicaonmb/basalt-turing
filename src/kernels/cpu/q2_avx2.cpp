// src/kernels/cpu/q2_avx2.cpp - the Q2_0 expert rows and the activation quantizer for CPUs
// without AVX-512.
//
// Compiled with AVX2 only, so nothing here can fault on those CPUs.  The rows are q2_avx2_rows.inc, built here with
// `maddubs` and `madd` and in q2_avx2_vnni.cpp with the AVX-VNNI instruction that does both; this file picks one at
// run time.  The quantizer is the scalar rule, bit for bit.
#include "basalt/kernels/cpu/expert.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"

#include <immintrin.h>

#include <cmath>
#include <cstring>

#define BASALT_Q2_VNNI 0
#define BASALT_Q2_EXPORT(name) name##_base
#include "q2_avx2_rows.inc"

namespace basalt::kernels::cpu {

void q2_0_gguf_rows_multi_avx2(const uint8_t* w, size_t row_bytes, int nblocks, const ActQ* const* a, int nt,
                               float* const* out, int r0, int r1) {
    static const bool vnni = cpu_avxvnni_ok();
    if (vnni) q2_0_gguf_rows_multi_avx2_vnni(w, row_bytes, nblocks, a, nt, out, r0, r1);
    else q2_0_gguf_rows_multi_avx2_base(w, row_bytes, nblocks, a, nt, out, r0, r1);
}

void act_quant_q8_1_avx2(const float* x, int n, ActQ& a) {
    a.nchunks = n / QKA;
    const __m256 absmask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    const __m256 half = _mm256_set1_ps(0.5f), mhalf = _mm256_set1_ps(-0.5f), zero = _mm256_setzero_ps();
    const __m256i lo = _mm256_set1_epi32(-127), hi = _mm256_set1_epi32(127);
    const __m256i perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    for (int k = 0; k < a.nchunks; ++k) {
        const float* xb = x + k * QKA;
        __m256 v[4];
        __m256 m = _mm256_setzero_ps();
        for (int i = 0; i < 4; ++i) {
            v[i] = _mm256_loadu_ps(xb + 8 * i);
            m = _mm256_max_ps(m, _mm256_and_ps(v[i], absmask));
        }
        __m128 h = _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps(m, 1));
        h = _mm_max_ps(h, _mm_movehl_ps(h, h));
        const float amax = _mm_cvtss_f32(_mm_max_ss(h, _mm_movehdup_ps(h)));
        const float s = amax > 0.f ? amax / 127.f : 0.f;
        const float inv = s > 0.f ? 1.f / s : 0.f;
        const __m256 vinv = _mm256_set1_ps(inv);
        auto quant8 = [&](__m256 vf) {
            const __m256 t = _mm256_mul_ps(vf, vinv);
            const __m256 r = _mm256_add_ps(t, _mm256_blendv_ps(mhalf, half, _mm256_cmp_ps(t, zero, _CMP_GE_OQ)));
            return _mm256_min_epi32(_mm256_max_epi32(_mm256_cvttps_epi32(r), lo), hi);
        };
        const __m256i q0 = quant8(v[0]);
        const __m256i q1 = quant8(v[1]);
        const __m256i p01 = _mm256_packs_epi32(q0, q1);
        const __m256i sum01 = _mm256_add_epi32(q0, q1);
        const __m256i q2 = quant8(v[2]);
        const __m256i q3 = quant8(v[3]);
        const __m256i p23 = _mm256_packs_epi32(q2, q3);
        const __m256i sum = _mm256_add_epi32(sum01, _mm256_add_epi32(q2, q3));
        // Each q lane is clamped to [-127, 127], so packs_epi32 and packs_epi16 never saturate.
        const __m256i packed = _mm256_permutevar8x32_epi32(_mm256_packs_epi16(p01, p23), perm);
        _mm256_storeu_si256((__m256i*) (a.q + k * QKA), packed);
        __m128i s4 = _mm_add_epi32(_mm256_castsi256_si128(sum), _mm256_extracti128_si256(sum, 1));
        s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, 0x4E));
        s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, 0xB1));
        const int32_t total = _mm_cvtsi128_si32(s4);
        a.scale[k] = s;
        a.sum[k] = total;
        a.hx[k] = s * (float) total;
    }
}

// Q4_0 rows (18 bytes per 32 values: fp16 d, 16 bytes of nibbles, the low nibble values 0..15 and the high nibble
// values 16..31; value = (nibble - 8) * d) against the ActQ chunks (32 values each): sum (nibble * q) - 8 * sum(q),
// times d * chunk scale.  The same block-at-a-time multi-token loop as the Q2_0 rows above.
namespace {

template <int NT>
void q4_rows(const uint8_t* w, size_t row_bytes, int nblocks, const ActQ* const* a, float* const* out, int r0, int r1) {
    if (r0 >= r1) return;
    if (nblocks <= 0) {
        for (int t = 0; t < NT; ++t)
            for (int r = r0; r < r1; ++r) out[t][r] = 0.f;
        return;
    }
    // the 8 * hx correction of every block, one vector of 8 token lanes per block (zero-padded)
    alignas(32) float corr[MAXC * 8];
    for (int b = 0; b < nblocks; ++b) {
        float* cb = corr + (size_t) b * 8;
        for (int t = 0; t < NT; ++t) cb[t] = 8.f * a[t]->hx[b];
        if constexpr (NT < 8) {
            for (int t = NT; t < 8; ++t) cb[t] = 0.f;
        }
    }
    const ActQ* const p0 = pick_ptr<0, NT>(a);
    [[maybe_unused]] const ActQ* const p1 = pick_ptr<1, NT>(a);
    [[maybe_unused]] const ActQ* const p2 = pick_ptr<2, NT>(a);
    [[maybe_unused]] const ActQ* const p3 = pick_ptr<3, NT>(a);
    [[maybe_unused]] const ActQ* const p4 = pick_ptr<4, NT>(a);
    [[maybe_unused]] const ActQ* const p5 = pick_ptr<5, NT>(a);
    [[maybe_unused]] const ActQ* const p6 = pick_ptr<6, NT>(a);
    [[maybe_unused]] const ActQ* const p7 = pick_ptr<7, NT>(a);
    float* const o0 = pick_ptr<0, NT>(out);
    [[maybe_unused]] float* const o1 = pick_ptr<1, NT>(out);
    [[maybe_unused]] float* const o2 = pick_ptr<2, NT>(out);
    [[maybe_unused]] float* const o3 = pick_ptr<3, NT>(out);
    [[maybe_unused]] float* const o4 = pick_ptr<4, NT>(out);
    [[maybe_unused]] float* const o5 = pick_ptr<5, NT>(out);
    [[maybe_unused]] float* const o6 = pick_ptr<6, NT>(out);
    [[maybe_unused]] float* const o7 = pick_ptr<7, NT>(out);
    const __m256i m0f = _mm256_set1_epi8(0x0F);
    for (int r = r0; r < r1; ++r) {
        __m256 a0 = _mm256_setzero_ps();
        [[maybe_unused]] __m256 a1 = _mm256_setzero_ps();
        [[maybe_unused]] __m256 a2 = _mm256_setzero_ps();
        [[maybe_unused]] __m256 a3 = _mm256_setzero_ps();
        [[maybe_unused]] __m256 a4 = _mm256_setzero_ps();
        [[maybe_unused]] __m256 a5 = _mm256_setzero_ps();
        [[maybe_unused]] __m256 a6 = _mm256_setzero_ps();
        [[maybe_unused]] __m256 a7 = _mm256_setzero_ps();
        __m256 vcorr = _mm256_setzero_ps();
        const uint8_t* blk = w + (size_t) r * row_bytes;
        for (int b = 0; b < nblocks; ++b, blk += 18) {
            const __m256 vd = _mm256_set1_ps(h2f(blk));
            vcorr = _mm256_fmadd_ps(vd, _mm256_load_ps(corr + (size_t) b * 8), vcorr);
            const __m256i raw = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*) (blk + 2)));
            const __m256i lo = _mm256_and_si256(raw, m0f);
            const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(raw, 4), m0f);
            const __m256i wv = _mm256_inserti128_si256(lo, _mm256_castsi256_si128(hi), 1);
            auto mac = [&](__m256& acc, const int8_t* qp, const float* sp) {
                const __m256i dot = q2_dot4(wv, _mm256_loadu_si256((const __m256i*) qp));
                acc = _mm256_fmadd_ps(_mm256_mul_ps(vd, _mm256_broadcast_ss(sp)), _mm256_cvtepi32_ps(dot), acc);
            };
            const size_t qoff = (size_t) b * 32;
            if constexpr (NT > 0) mac(a0, p0->q + qoff, p0->scale + b);
            if constexpr (NT > 1) mac(a1, p1->q + qoff, p1->scale + b);
            if constexpr (NT > 2) mac(a2, p2->q + qoff, p2->scale + b);
            if constexpr (NT > 3) mac(a3, p3->q + qoff, p3->scale + b);
            if constexpr (NT > 4) mac(a4, p4->q + qoff, p4->scale + b);
            if constexpr (NT > 5) mac(a5, p5->q + qoff, p5->scale + b);
            if constexpr (NT > 6) mac(a6, p6->q + qoff, p6->scale + b);
            if constexpr (NT > 7) mac(a7, p7->q + qoff, p7->scale + b);
        }
        alignas(32) float c8[8];
        _mm256_store_ps(c8, vcorr);
        if constexpr (NT > 0) o0[r] = hsum8(a0) - c8[0];
        if constexpr (NT > 1) o1[r] = hsum8(a1) - c8[1];
        if constexpr (NT > 2) o2[r] = hsum8(a2) - c8[2];
        if constexpr (NT > 3) o3[r] = hsum8(a3) - c8[3];
        if constexpr (NT > 4) o4[r] = hsum8(a4) - c8[4];
        if constexpr (NT > 5) o5[r] = hsum8(a5) - c8[5];
        if constexpr (NT > 6) o6[r] = hsum8(a6) - c8[6];
        if constexpr (NT > 7) o7[r] = hsum8(a7) - c8[7];
    }
}

}  // namespace

void q4_0_gguf_rows_multi_avx2(const uint8_t* w, size_t row_bytes, int nblocks, const ActQ* const* a, int nt,
                               float* const* out, int r0, int r1) {
    for (int t0 = 0; t0 < nt; t0 += MAXT) {
        const int k = nt - t0 < MAXT ? nt - t0 : MAXT;
        switch (k) {
            case 1: q4_rows<1>(w, row_bytes, nblocks, a + t0, out + t0, r0, r1); break;
            case 2: q4_rows<2>(w, row_bytes, nblocks, a + t0, out + t0, r0, r1); break;
            case 3: q4_rows<3>(w, row_bytes, nblocks, a + t0, out + t0, r0, r1); break;
            case 4: q4_rows<4>(w, row_bytes, nblocks, a + t0, out + t0, r0, r1); break;
            case 5: q4_rows<5>(w, row_bytes, nblocks, a + t0, out + t0, r0, r1); break;
            case 6: q4_rows<6>(w, row_bytes, nblocks, a + t0, out + t0, r0, r1); break;
            case 7: q4_rows<7>(w, row_bytes, nblocks, a + t0, out + t0, r0, r1); break;
            case 8: q4_rows<8>(w, row_bytes, nblocks, a + t0, out + t0, r0, r1); break;
            default: break;
        }
    }
}

}  // namespace basalt::kernels::cpu
