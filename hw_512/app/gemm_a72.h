// Copyright (c) 2026 Jose Nunez-Yanez
// SPDX-License-Identifier: Apache-2.0
#pragma once
/*
 * gemm_a72.h : C interface for the Cortex-A72 NEON int16 GEMM kernel (gemm_a72.S).
 *
 * C[i][j] = (int16_t) sum_k (int32_t)A[i][k] * B[k][j]   (row-major, int32 accumulation,
 * low-16-bit narrowing: identical to compute_reference() in main_hw.cpp).
 */
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Needs M % 4 == 0, K % 8 == 0, N % 16 == 0. Returns 0 on success, 1 on bad sizes. */
int gemm_i16_a72(const int16_t *A, const int16_t *B, int16_t *C,
                 uint64_t M, uint64_t K, uint64_t N);

/* Same kernel with B pre-packed by gemm_i16_pack_b() (same size checks). */
int gemm_i16_a72_packed(const int16_t *A, const int16_t *Bp, int16_t *C,
                        uint64_t M, uint64_t K, uint64_t N);

#ifdef __cplusplus
}
#endif

/*
 * Cache-blocked wrapper: runs the kernel on MB-row slabs of A/C so that the slab of
 * A (MB x K x 2 bytes) stays in the 1 MB L2 while the B panels are swept. 64 rows is
 * 128 KB at K = 1024. For M <= MB this is a single call.
 */
static inline int gemm_i16_a72_blocked(const int16_t *A, const int16_t *B, int16_t *C,
                                       uint64_t M, uint64_t K, uint64_t N)
{
    const uint64_t MB = 64;
    for (uint64_t i = 0; i < M; i += MB) {
        uint64_t rows = (M - i < MB) ? (M - i) : MB;
        if (gemm_i16_a72(A + i * K, B, C + i * N, rows, K, N))
            return 1;
    }
    return 0;
}

/*
 * Packs row-major B (K x N) into N/16 panels of K x 16 contiguous int16:
 * Bp[(p*K + k)*16 + c] = B[k*N + 16p + c]. Needs N % 16 == 0.
 */
static inline void gemm_i16_pack_b(const int16_t *B, int16_t *Bp, uint64_t K, uint64_t N)
{
    for (uint64_t p = 0; p < N / 16; ++p)
        for (uint64_t k = 0; k < K; ++k) {
            const int16_t *src = B + k * N + 16 * p;
            int16_t *dst = Bp + (p * K + k) * 16;
            for (int c = 0; c < 16; ++c) dst[c] = src[c];
        }
}

/*
 * Tiled GEMM: packs B into Bp (K x N int16 workspace, caller-provided), then runs
 * the packed kernel on MB-row slabs of A/C so the A slab (MB x K x 2 bytes) stays
 * in L2 while the contiguous B panels stream through. The packing is part of the
 * call (and of its timing).
 */
static inline int gemm_i16_a72_tiled(const int16_t *A, const int16_t *B, int16_t *Bp,
                                     int16_t *C, uint64_t M, uint64_t K, uint64_t N,
                                     uint64_t MB)
{
    if (N % 16) return 1;
    gemm_i16_pack_b(B, Bp, K, N);
    for (uint64_t i = 0; i < M; i += MB) {
        uint64_t rows = (M - i < MB) ? (M - i) : MB;
        if (gemm_i16_a72_packed(A + i * K, Bp, C + i * N, rows, K, N))
            return 1;
    }
    return 0;
}
