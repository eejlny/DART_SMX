// Copyright (c) 2026 Jose Nunez-Yanez
// SPDX-License-Identifier: Apache-2.0
// Row-wise softmax for DART output (int16 in, bfloat16 out).
#pragma once

#ifndef ROW_N
#define ROW_N           256     // values per row (= DART GLOBAL_N)
#endif
#ifndef ROWS_PER_CALL
#define ROWS_PER_CALL   4       // rows per kernel call (one buffer)
#endif
#ifndef NROWS
#define NROWS           128     // rows simulated (2 DART blocks of 64)
#endif
#define NCALLS          (NROWS / ROWS_PER_CALL)
#define BUF_N           (ROWS_PER_CALL * ROW_N)

// DART int16 value x stands for the real value x * 2^-SCALE_LOG2.
#ifndef SCALE_LOG2
#define SCALE_LOG2      10
#endif

// exp estimate as bfloat16 bits: bits = EXP_BIAS + (x - max) * EXP_MUL >> EXP_SHIFT
// EXP_MUL = round(2^EXP_SHIFT * 128/ln(2) * 2^-SCALE_LOG2)
#define EXP_SHIFT       15
#define EXP_MUL         ((int)(32768.0 * 184.6649652337873 / (double)(1 << SCALE_LOG2) + 0.5))
#define EXP_BIAS        16249   // 127*128 minus a small correction that centres the error
