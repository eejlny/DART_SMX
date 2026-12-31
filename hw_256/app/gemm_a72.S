/* Copyright (c) 2026 Jose Nunez-Yanez
 * SPDX-License-Identifier: Apache-2.0 */
/*
 * gemm_a72.S : int16 GEMM kernel for AArch64 Cortex-A72 (NEON), bare-metal safe.
 *
 *   int gemm_i16_a72(const int16_t *A, const int16_t *B, int16_t *C,
 *                    uint64_t M, uint64_t K, uint64_t N);
 *
 *   C[i][j] = (int16_t) sum_k (int32_t)A[i][k] * (int32_t)B[k][j]
 *
 * All matrices are row-major int16. Accumulation is int32 (wraps like the C
 * reference), the result is narrowed to int16 by keeping the low 16 bits (XTN),
 * i.e. the same "bare int16 cast" the AIE kernel and compute_reference() use.
 *
 * Requirements (checked; returns 1 and does nothing if violated, 0 on success):
 *   M % 4 == 0,  K % 8 == 0,  N % 16 == 0,  all non-zero.
 * Buffers should be at least 16-byte aligned (your 4 KB-aligned statics are).
 *
 * Register blocking: one C tile = 4 rows x 16 columns, kept in 16 accumulator
 * registers (v16-v31, int32x4 each). Per k step: one 32-byte load of B (16 int16
 * of row k) and 16 widening multiply-accumulates (SMLAL/SMLAL2 by element) that
 * use A[i..i+3][k] taken from 4 vectors holding 8 consecutive k of each row, so
 * the inner loop is 8 k-steps unrolled (4 A loads per 8 k).
 *
 * Loop order: j (16-column panel) outermost, i (4-row block) inside, so the
 * B panel (K x 16) stays in L1/L2 while A rows stream. For large sizes call it
 * through gemm_i16_a72_blocked() in gemm_a72.h, which blocks M so A stays in L2.
 *
 *   int gemm_i16_a72_packed(const int16_t *A, const int16_t *Bp, int16_t *C,
 *                           uint64_t M, uint64_t K, uint64_t N);
 *
 * Same kernel, but B comes pre-packed in 16-column panels (gemm_i16_pack_b() in
 * gemm_a72.h): panel p = columns 16p..16p+15 is K x 16 contiguous int16 at
 * Bp + p*K*16. Row-major B read down a panel has a stride of N*2 bytes, which for
 * N >= 1024 maps the whole panel onto a few L1/L2 sets and misses on almost every
 * load; the packed panel is read sequentially (32-byte stride).
 *
 * Registers: x0-x17 and v0-v7, v16-v31 are used; no stack, no callee-saved
 * register (x19-x28, d8-d15) is touched; x18 is not used.
 */
        .text
        .align  4
        .global gemm_i16_a72
        .type   gemm_i16_a72, %function

        // One k step: load 16 int16 of B row k, then 16 SMLAL by element.
        // \kk selects element h[kk] of the A vectors v0..v3 (rows 0..3).
        .macro  KSTEP kk, bstride
        ld1     {v4.8h, v5.8h}, [x17], \bstride
        smlal   v16.4s, v4.4h, v0.h[\kk]
        smlal2  v17.4s, v4.8h, v0.h[\kk]
        smlal   v18.4s, v5.4h, v0.h[\kk]
        smlal2  v19.4s, v5.8h, v0.h[\kk]
        smlal   v20.4s, v4.4h, v1.h[\kk]
        smlal2  v21.4s, v4.8h, v1.h[\kk]
        smlal   v22.4s, v5.4h, v1.h[\kk]
        smlal2  v23.4s, v5.8h, v1.h[\kk]
        smlal   v24.4s, v4.4h, v2.h[\kk]
        smlal2  v25.4s, v4.8h, v2.h[\kk]
        smlal   v26.4s, v5.4h, v2.h[\kk]
        smlal2  v27.4s, v5.8h, v2.h[\kk]
        smlal   v28.4s, v4.4h, v3.h[\kk]
        smlal2  v29.4s, v4.8h, v3.h[\kk]
        smlal   v30.4s, v5.4h, v3.h[\kk]
        smlal2  v31.4s, v5.8h, v3.h[\kk]
        .endm

        // Whole kernel; \packed selects the B layout (0 = row-major, 1 = packed panels).
        .macro  GEMM_BODY packed, bstride
        // x0 = A, x1 = B, x2 = C, x3 = M, x4 = K, x5 = N
        cbz     x3, .Lbad\@
        cbz     x4, .Lbad\@
        cbz     x5, .Lbad\@
        tst     x3, #3
        b.ne    .Lbad\@
        tst     x4, #7
        b.ne    .Lbad\@
        tst     x5, #15
        b.ne    .Lbad\@

        lsl     x6, x5, #1              // x6 = N*2 bytes: row stride of B and C
        lsl     x7, x4, #1              // x7 = K*2 bytes: row stride of A (x4 = K is kept)
        mov     x8, #0                  // x8 = j in bytes (16 columns = 32 bytes)

.Lj_loop\@:
        .if \packed
        madd    x10, x8, x4, x1         // B panel base  = Bp + (j/16)*K*32 = Bp + x8*K
        .else
        add     x10, x1, x8             // B panel base  = B + j
        .endif
        add     x12, x2, x8             // C tile base   = C + j (row 0)
        mov     x11, x0                 // A rows i..i+3 (start at row 0)
        mov     x9,  #0                 // x9 = i (rows)

.Li_loop\@:
        movi    v16.4s, #0
        movi    v17.4s, #0
        movi    v18.4s, #0
        movi    v19.4s, #0
        movi    v20.4s, #0
        movi    v21.4s, #0
        movi    v22.4s, #0
        movi    v23.4s, #0
        movi    v24.4s, #0
        movi    v25.4s, #0
        movi    v26.4s, #0
        movi    v27.4s, #0
        movi    v28.4s, #0
        movi    v29.4s, #0
        movi    v30.4s, #0
        movi    v31.4s, #0

        mov     x13, x11                // A row 0 pointer
        add     x14, x13, x7            // A row 1
        add     x15, x14, x7            // A row 2
        add     x16, x15, x7            // A row 3
        mov     x17, x10                // B pointer (row 0 of the panel)
        add     x5,  x13, x7            // end of A row 0 = k loop bound

.Lk_loop\@:
        ld1     {v0.8h}, [x13], #16     // A[i+0][k..k+7]
        ld1     {v1.8h}, [x14], #16     // A[i+1][k..k+7]
        ld1     {v2.8h}, [x15], #16     // A[i+2][k..k+7]
        ld1     {v3.8h}, [x16], #16     // A[i+3][k..k+7]
        KSTEP   0, \bstride
        KSTEP   1, \bstride
        KSTEP   2, \bstride
        KSTEP   3, \bstride
        KSTEP   4, \bstride
        KSTEP   5, \bstride
        KSTEP   6, \bstride
        KSTEP   7, \bstride
        cmp     x13, x5
        b.lo    .Lk_loop\@

        // Narrow int32 -> int16 (keep low 16 bits) and store the 4x16 tile.
        xtn     v4.4h,  v16.4s
        xtn2    v4.8h,  v17.4s
        xtn     v5.4h,  v18.4s
        xtn2    v5.8h,  v19.4s
        xtn     v6.4h,  v20.4s
        xtn2    v6.8h,  v21.4s
        xtn     v7.4h,  v22.4s
        xtn2    v7.8h,  v23.4s
        xtn     v0.4h,  v24.4s
        xtn2    v0.8h,  v25.4s
        xtn     v1.4h,  v26.4s
        xtn2    v1.8h,  v27.4s
        xtn     v2.4h,  v28.4s
        xtn2    v2.8h,  v29.4s
        xtn     v3.4h,  v30.4s
        xtn2    v3.8h,  v31.4s
        st1     {v4.8h, v5.8h}, [x12]   // C row i+0, columns j..j+15
        add     x14, x12, x6
        st1     {v6.8h, v7.8h}, [x14]   // C row i+1
        add     x14, x14, x6
        st1     {v0.8h, v1.8h}, [x14]   // C row i+2
        add     x14, x14, x6
        st1     {v2.8h, v3.8h}, [x14]   // C row i+3

        add     x11, x11, x7, lsl #2    // next 4 rows of A
        add     x12, x12, x6, lsl #2    // next 4 rows of C
        add     x9,  x9,  #4
        cmp     x9,  x3
        b.lo    .Li_loop\@

        add     x8,  x8,  #32           // next 16-column panel
        cmp     x8,  x6
        b.lo    .Lj_loop\@

        mov     x0, #0
        ret

.Lbad\@:
        mov     x0, #1
        ret
        .endm

gemm_i16_a72:
        GEMM_BODY 0, x6
        .size   gemm_i16_a72, .-gemm_i16_a72

        .global gemm_i16_a72_packed
        .type   gemm_i16_a72_packed, %function
        .align  4
gemm_i16_a72_packed:
        GEMM_BODY 1, #32
        .size   gemm_i16_a72_packed, .-gemm_i16_a72_packed
