// Copyright (c) 2026 Jose Nunez-Yanez
// SPDX-License-Identifier: Apache-2.0
#ifndef HLS_GEMM_CONFIG_H
#define HLS_GEMM_CONFIG_H

// -----------------------------------------------------------------------
// Plain numeric mirror of kernels.h, for the PL/HLS side.
//
// IMPORTANT -- KEEP IN SYNC BY HAND: this header cannot #include kernels.h
// directly (kernels.h pulls in <adf.h>, which is AIE-compiler-only and
// isn't available/meaningful in a Vitis HLS PL compile). There is
// therefore no compiler-enforced link between these values and the real
// kernels.h -- this is exactly the same "two sources of truth" hazard
// already flagged for generate_stimulus_tiling.py. If you change
// GLOBAL_M/K/N, BLOCK_M/N, K_CHUNK, or PE_ROWS/COLS in kernels.h, you must
// update this file (and generate_stimulus_tiling.py) to match, or the PL
// side will produce data at the wrong cadence/shape with no compiler
// error to catch it.
//
// Consider factoring these constexprs into a tiny adf.h-free
// "gemm_dims.h" that both kernels.h and this file #include, so a future
// edit only has one place to go stale instead of three.
// -----------------------------------------------------------------------

#include <cstdint>
#include <stdio.h>

#include <ap_int.h>
#include <hls_stream.h>
#include <ap_axi_sdata.h>

// Must match kernels.h exactly.
constexpr unsigned GLOBAL_M = 1024;
constexpr unsigned GLOBAL_K = 1024;
constexpr unsigned GLOBAL_N = 1024;

constexpr unsigned NATIVE_M = 4;
constexpr unsigned NATIVE_K = 4;
constexpr unsigned NATIVE_N = 8;

constexpr unsigned BLOCK_M = 64;
constexpr unsigned BLOCK_N = 32;
constexpr unsigned K_CHUNK = 16;

constexpr unsigned PE_ROWS = 1;
constexpr unsigned PE_COLS = 32;

static_assert(GLOBAL_M % BLOCK_M == 0, "GLOBAL_M must be divisible by BLOCK_M");
static_assert(GLOBAL_N % BLOCK_N == 0, "GLOBAL_N must be divisible by BLOCK_N");
static_assert(GLOBAL_K % K_CHUNK == 0, "GLOBAL_K must be divisible by K_CHUNK");
static_assert(BLOCK_N % NATIVE_N == 0, "BLOCK_N must be divisible by NATIVE_N");
static_assert(GLOBAL_K % NATIVE_K == 0, "GLOBAL_K must be divisible by NATIVE_K");

constexpr unsigned AIE_ROWS = GLOBAL_M / BLOCK_M;
constexpr unsigned AIE_COLS = GLOBAL_N / BLOCK_N;
constexpr unsigned K_ITERS  = GLOBAL_K / K_CHUNK;

constexpr unsigned BLOCKS_PER_PE_ROW  = AIE_ROWS / PE_ROWS;
constexpr unsigned BLOCKS_PER_PE_COL  = AIE_COLS / PE_COLS;
constexpr unsigned BLOCKS_PER_PE      = BLOCKS_PER_PE_ROW * BLOCKS_PER_PE_COL;
constexpr unsigned INVOCATIONS_PER_PE = BLOCKS_PER_PE * K_ITERS;

// Tile-contiguous B layout parameters (fastest-to-slowest: nn, kk, n_t, k_t
// -- matches matB_buf's read_access buffer_dimension order in graph.h and
// tile_contig_B()'s nested-loop order in generate_stimulus_tiling.py).
constexpr unsigned N_TILES_TOTAL = BLOCK_N / NATIVE_N;
constexpr unsigned K_TILES_TOTAL = GLOBAL_K / NATIVE_K;

// -----------------------------------------------------------------------
// Data / PLIO word types.
//
// Two widths are in play, matching graph.h's actual PLIO declarations --
// NOT a single uniform width:
//   - inA  is plio_32_bits  -> 2 int16 samples per beat
//     -> hls::stream<ap_axiu<32, 0, 0, 0>> in dma_hls.cpp
//   - inB, outC are plio_64_bits -> 4 int16 samples per beat
//     -> hls::stream<ap_axiu<64, 0, 0, 0>> in dma_hls.cpp
// dma_hls.cpp uses ap_axiu<W, 0, 0, 0> directly at each stream
// declaration rather than a type alias, per request.
//
// pack2/pack4/unpack2/unpack4 below are UNUSED now that dma_hls.cpp reads
///writes matA/matB/matC as word-addressed ap_uint<32>/ap_uint<64>
// pointers directly (one word == one beat, no per-sample assembly left
// in the loop bodies). Left here in case per-sample packing is needed
// elsewhere.
//
// UNVERIFIED (never confirmed against real hardware): sample 0 goes in
// the lowest-order 16 bits of each beat/word, sample 1 next, etc. If a
// real run comes back with adjacent int16 values reordered, swap the
// ranges below.
//
// TLAST: asserted only on the very last beat written to a given stream
// across the ENTIRE kernel invocation (one long packet per port), not
// once per block/K-iteration. UNVERIFIED against real hardware -- if the
// AIE-side PLIO shim expects TLAST per logical transfer (e.g. once per
// row-block for A) rather than once for the whole run, this will need
// changing; I have no way to confirm which convention this platform
// wants without a real synthesis/hardware run.
// -----------------------------------------------------------------------
using data_t = int16_t;

inline ap_uint<32> pack2(data_t s0, data_t s1) {
    ap_uint<32> w = 0;
    w.range(15, 0)  = ap_uint<16>(s0);
    w.range(31, 16) = ap_uint<16>(s1);
    return w;
}

inline void unpack2(ap_uint<32> w, data_t &s0, data_t &s1) {
    s0 = static_cast<data_t>(static_cast<int16_t>(w.range(15, 0).to_uint()));
    s1 = static_cast<data_t>(static_cast<int16_t>(w.range(31, 16).to_uint()));
}

inline ap_uint<64> pack4(data_t s0, data_t s1, data_t s2, data_t s3) {
    ap_uint<64> w = 0;
    w.range(15, 0)  = ap_uint<16>(s0);
    w.range(31, 16) = ap_uint<16>(s1);
    w.range(47, 32) = ap_uint<16>(s2);
    w.range(63, 48) = ap_uint<16>(s3);
    return w;
}

inline void unpack4(ap_uint<64> w, data_t &s0, data_t &s1, data_t &s2, data_t &s3) {
    s0 = static_cast<data_t>(static_cast<int16_t>(w.range(15, 0).to_uint()));
    s1 = static_cast<data_t>(static_cast<int16_t>(w.range(31, 16).to_uint()));
    s2 = static_cast<data_t>(static_cast<int16_t>(w.range(47, 32).to_uint()));
    s3 = static_cast<data_t>(static_cast<int16_t>(w.range(63, 48).to_uint()));
}

#endif // HLS_GEMM_CONFIG_H
