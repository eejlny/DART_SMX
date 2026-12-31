// Copyright (c) 2026 Jose Nunez-Yanez
// SPDX-License-Identifier: Apache-2.0
#ifndef KERNELS_H
#define KERNELS_H

#include <adf.h>

// Problem sizes
constexpr unsigned GLOBAL_M = 1024; 
constexpr unsigned GLOBAL_K = 1024; 
constexpr unsigned GLOBAL_N = 1024; 

// VE2302 AIE-ML native processing shape for int16
constexpr unsigned NATIVE_M = 4;
constexpr unsigned NATIVE_K = 4;
constexpr unsigned NATIVE_N = 8;

// Local Block Execution shapes 
constexpr unsigned BLOCK_M = 64; 
constexpr unsigned BLOCK_N = 32; 
//constexpr unsigned BLOCK_N = 16; 
constexpr unsigned K_CHUNK = 16; // The kernel window depth

static_assert(GLOBAL_M % BLOCK_M == 0, "GLOBAL_M must be divisible by BLOCK_M");
static_assert(GLOBAL_N % BLOCK_N == 0, "GLOBAL_N must be divisible by BLOCK_N");
static_assert(GLOBAL_K % K_CHUNK == 0, "GLOBAL_K must be divisible by K_CHUNK");

// Logical problem breakdowns
constexpr unsigned AIE_ROWS = GLOBAL_M / BLOCK_M;   // 4 logical row-blocks
constexpr unsigned AIE_COLS = GLOBAL_N / BLOCK_N;   // 32 logical col-blocks
constexpr unsigned K_ITERS  = GLOBAL_K / K_CHUNK;   // 2 K-chunks per full slice width

// Physical mapping parameters (VE2302 implementation grid)
constexpr unsigned PE_ROWS = 1;
//constexpr unsigned PE_COLS = 16;
constexpr unsigned PE_COLS = 32;

constexpr unsigned BLOCKS_PER_PE_ROW  = AIE_ROWS / PE_ROWS;              // 4
constexpr unsigned BLOCKS_PER_PE_COL  = AIE_COLS / PE_COLS;              // 1
constexpr unsigned BLOCKS_PER_PE      = BLOCKS_PER_PE_ROW * BLOCKS_PER_PE_COL; // 4
constexpr unsigned INVOCATIONS_PER_PE = BLOCKS_PER_PE * K_ITERS;         // 4 * 2 = 8

// Buffer API. matC is an ASYNC output: the kernel acquires and releases it only on
// the last K iteration of each block, so one C buffer leaves the tile per block
// (BLOCKS_PER_PE per run) instead of one per invocation (INVOCATIONS_PER_PE).
void matmult_block(adf::input_buffer<int16>& __restrict matA,
                   adf::input_buffer<int16>& __restrict matB,
                   adf::output_async_buffer<int16>& __restrict matC);

#endif // KERNELS_H