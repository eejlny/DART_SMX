// Copyright (c) 2026 Jose Nunez-Yanez
// SPDX-License-Identifier: Apache-2.0
/*
 * softmax_a72.h : row softmax on one Cortex-A72 core with NEON, the software
 * counterpart of the AIE softmax (same input and output format):
 *   in : C, M x N int16 row-major, element x stands for x * 2^-scale_log2
 *   out: M x N bfloat16 bits (round to nearest even), each row sums to 1
 * Per row: max (int16 lanes), exp((x - max) * 2^-scale_log2) in float with the sum,
 * then multiply by 1/sum and round to bf16. exp is the Cephes expf scheme
 * (x = n ln2 + r, Cody-Waite reduction, degree-5 polynomial for e^r, 2^n through the
 * exponent bits), relative error ~1e-7, far below bf16 resolution.
 * N must be a multiple of 8. tmp is caller-provided scratch of N floats.
 */
#ifndef SOFTMAX_A72_H
#define SOFTMAX_A72_H

#include <arm_neon.h>
#include <stdint.h>

static inline float32x4_t exp_neg_f32x4(float32x4_t x)
{
    // x <= 0 here; below -87.3 the result underflows to (almost) 0 anyway.
    x = vmaxq_f32(x, vdupq_n_f32(-87.3f));
    const float32x4_t n = vrndnq_f32(vmulq_n_f32(x, 1.44269504088896341f));
    float32x4_t r = vfmsq_f32(x, n, vdupq_n_f32(0.693359375f));
    r = vfmsq_f32(r, n, vdupq_n_f32(-2.12194440e-4f));

    float32x4_t p = vdupq_n_f32(1.9875691500e-4f);
    p = vfmaq_f32(vdupq_n_f32(1.3981999507e-3f), p, r);
    p = vfmaq_f32(vdupq_n_f32(8.3334519073e-3f), p, r);
    p = vfmaq_f32(vdupq_n_f32(4.1665795894e-2f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.6666665459e-1f), p, r);
    p = vfmaq_f32(vdupq_n_f32(5.0000001201e-1f), p, r);
    const float32x4_t r2 = vmulq_f32(r, r);
    const float32x4_t e = vaddq_f32(vfmaq_f32(r, p, r2), vdupq_n_f32(1.0f));

    // 2^n: n is in [-126, 0], so n + 127 is a valid biased exponent.
    const int32x4_t bias = vaddq_s32(vcvtq_s32_f32(n), vdupq_n_s32(127));
    const float32x4_t pow2n = vreinterpretq_f32_s32(vshlq_n_s32(bias, 23));
    return vmulq_f32(e, pow2n);
}

// float -> bfloat16 bits, round to nearest even (inputs are finite and >= 0).
static inline uint16x4_t f32_to_bf16x4(float32x4_t v)
{
    uint32x4_t b = vreinterpretq_u32_f32(v);
    const uint32x4_t lsb = vandq_u32(vshrq_n_u32(b, 16), vdupq_n_u32(1));
    b = vaddq_u32(b, vaddq_u32(lsb, vdupq_n_u32(0x7FFF)));
    return vshrn_n_u32(b, 16);
}

static inline void softmax_rows_a72(const int16_t *C, uint16_t *out, unsigned M, unsigned N,
                                    int scale_log2, float *tmp)
{
    const float scale = 1.0f / (float)(1 << scale_log2);
    for (unsigned i = 0; i < M; ++i) {
        const int16_t *c = C + (size_t)i * N;
        uint16_t *o = out + (size_t)i * N;

        int16x8_t vmax = vld1q_s16(c);
        for (unsigned j = 8; j < N; j += 8) vmax = vmaxq_s16(vmax, vld1q_s16(c + j));
        const int16x4_t m4 = vdup_n_s16(vmaxvq_s16(vmax));

        float32x4_t vsum0 = vdupq_n_f32(0.0f), vsum1 = vdupq_n_f32(0.0f);
        for (unsigned j = 0; j < N; j += 8) {
            const int16x8_t x = vld1q_s16(c + j);
            // x - max widened to int32 (the difference does not fit int16)
            const float32x4_t d0 = vcvtq_f32_s32(vsubl_s16(vget_low_s16(x), m4));
            const float32x4_t d1 = vcvtq_f32_s32(vsubl_s16(vget_high_s16(x), m4));
            const float32x4_t e0 = exp_neg_f32x4(vmulq_n_f32(d0, scale));
            const float32x4_t e1 = exp_neg_f32x4(vmulq_n_f32(d1, scale));
            vst1q_f32(tmp + j, e0);
            vst1q_f32(tmp + j + 4, e1);
            vsum0 = vaddq_f32(vsum0, e0);
            vsum1 = vaddq_f32(vsum1, e1);
        }
        const float inv = 1.0f / vaddvq_f32(vaddq_f32(vsum0, vsum1));

        for (unsigned j = 0; j < N; j += 8) {
            const uint16x4_t b0 = f32_to_bf16x4(vmulq_n_f32(vld1q_f32(tmp + j), inv));
            const uint16x4_t b1 = f32_to_bf16x4(vmulq_n_f32(vld1q_f32(tmp + j + 4), inv));
            vst1q_u16(o + j, vcombine_u16(b0, b1));
        }
    }
}

#endif
