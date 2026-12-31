// Copyright (c) 2026 Jose Nunez-Yanez
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <adf.h>
#include <string>
#include "kernels.h"
#include "softmax_rows.h"

using namespace adf;

// ---------------------------------------------------------------------------
// Broadcast-wired graph on top of the verified-correct ZERO-COPY
// matmult_block kernel (see matmult.cc's own header for that kernel's
// history -- this comment previously described an earlier row-major/
// gather-scatter matmult.cc, since replaced).
//
//   - inA has one shared PLIO per PE row (not per tile): every tile in
//     PE-row `pr` reads the same A row-strip data, since they all compute
//     output blocks sharing that row of C.
//   - inB has one shared PLIO per PE column (not per tile): every tile in
//     PE-column `pc` reads the same B column-strip data, since they all
//     compute output blocks sharing that column of C.
//   - C goes to memory tiles (c_grp -> c_all, see below), not to PLIOs: c_all
//     feeds the softmax kernel (outS) and streams the raw block out on outC.
//
// MEMORY-TILE BUFFERING FOR MATRIX A (ping-pong): inA[pr] fills a
// double-buffered AIE-ML Memory Tile buffer, matA_buf[pr], and it is
// THAT buffer's single read port that gets broadcast to the PE_COLS
// tiles in that row -- not inA[pr] directly. This lets the shim DMA the
// next BLOCK_M x K_CHUNK slice into the "back" buffer while the "front"
// buffer is still being read out to all PE_COLS compute tiles.
//
// HISTORY: this exact mechanism was tried once before, under Vitis
// 2024.2, and aiecompiler rejected it outright: "Shared buffer objects,
// mm_graph.matA_buf[0], are not supported in AIE architecture". That
// error's specific wording ("AIE architecture" as opposed to "AIE-ML
// architecture") suggested a build/platform target mismatch rather than
// this hardware genuinely lacking memory-tile support (VE2302 is AIE-ML
// silicon with real memory tiles, and shared_buffer/tiling for exactly
// this purpose is a normal, documented ADF mechanism elsewhere in AMD's
// own tooling ecosystem). Re-added here to retest under Vitis 2025.2,
// on the theory that the earlier rejection was a tool-version/platform-
// target issue rather than a fundamental incompatibility. Treat as
// UNVERIFIED against a real aiecompiler run until confirmed again.
// ---------------------------------------------------------------------------

class MatMultGraph : public graph {
private:
    kernel mm[PE_ROWS][PE_COLS];

    // One memory-tile buffer per PE-row, ping-ponged, holding the
    // FULL BLOCK_M x GLOBAL_K row-major slice of A as it arrives off
    // the PLIO (not just one K_CHUNK at a time -- see graph.h history
    // below), pre-tiled at write-time into the kernel's required
    // (m_t outer, k_t inner, flat NATIVE_M x NATIVE_K) layout so
    // matmult.cc's zero-copy reads stay untouched.
    adf::shared_buffer<int16> matA_buf[PE_ROWS];

    // C collect: the 32 DART C windows of one 64-row block land side by side in
    // a memory-tile buffer (BLOCK_M rows x GLOBAL_N columns, ping-pong), which is
    // read back ROWS_PER_CALL whole rows at a time by the softmax kernel.
    // Each memory tile has 6 input DMA channels, so the 32 windows are collected
    // in two levels: 6 group buffers (6+6+5+5+5+5 tiles), then one block buffer.
    // c_all has a second read port that streams each whole block row-major to outC,
    // so the PL (dma_hls) can write either C or the softmax result to DDR.
    static constexpr unsigned NGRP = 6;
    static constexpr unsigned grp_first(unsigned g) { return g < 2 ? 6 * g : 12 + 5 * (g - 2); }
    static constexpr unsigned grp_size(unsigned g)  { return g < 2 ? 6 : 5; }
    adf::shared_buffer<int16> c_grp[NGRP];
    adf::shared_buffer<int16> c_all;
    kernel smax;

    // --- Logical 4D shape of matA_buf, in element units ---------------
    // dim0 (fastest/contiguous) = kk   : 0..NATIVE_K-1   (within-tile col)
    // dim1                      = mm   : 0..NATIVE_M-1   (within-tile row)
    // dim2                      = k_t  : 0..K_TILES_TOTAL-1 (k-tile index over full GLOBAL_K)
    // dim3 (slowest)            = m_t  : 0..M_TILES_TOTAL-1 (m-tile index over BLOCK_M)
    // Total = NATIVE_K*NATIVE_M*K_TILES_TOTAL*M_TILES_TOTAL = BLOCK_M*GLOBAL_K,
    // and matches matmult.cc's a_ptr = a_base + (m_t*k_tiles + k_t)*MMUL::size_A
    // indexing exactly when read out K_CHUNK-wide (see read_access below).
    static constexpr unsigned K_TILES_TOTAL = GLOBAL_K / NATIVE_K; // 256/4 = 64
    static constexpr unsigned M_TILES_TOTAL = BLOCK_M / NATIVE_M;  // 64/4  = 16
    static constexpr unsigned K_TILES_PER_CHUNK = K_CHUNK / NATIVE_K; // 128/4 = 32

public:
    input_plio  inA[PE_ROWS];
    input_plio  inB[PE_COLS];
    output_plio outS;
    output_plio outC;

    MatMultGraph() {
        for (unsigned pr = 0; pr < PE_ROWS; ++pr) {
            const std::string tagA = std::to_string(pr);
            // Now carries the FULL BLOCK_M x GLOBAL_K row-major slice
            // for this PE-row in one delivery (64 x 256 = 16384
            // elements), not one K_CHUNK at a time.
            // 128-bit PLIO (8 int16 per beat): with 32 bits, delivering A took 109 us of the
            // 256^3 run and stalled the cores (aiesim, Oct 2026).
            inA[pr] = input_plio::create("inA_" + tagA, plio_128_bits, "data/peA_" + tagA + ".txt");

            // --- Memory-tile buffer for this row's A slice ---
            // Resized from BLOCK_M*K_CHUNK to BLOCK_M*GLOBAL_K to hold
            // the full row-strip. 1 write port (fed by inA[pr]), 1 read
            // port (broadcast to all PE_COLS tiles in this row via
            // multiple connect() calls below).
            matA_buf[pr] = adf::shared_buffer<int16>::create(
                {BLOCK_M * GLOBAL_K}, /*num_input_ports=*/1, /*num_output_ports=*/1);

            // Ping-pong: shim can fill the "next" full slice while the
            // compute tiles are still reading K_CHUNK pieces out of the
            // "current" one.
            adf::num_buffers(matA_buf[pr]) = 2;

            // --- WRITE SIDE: row-major PLIO stream -> pre-tiled buffer ---
            // Source arrives strictly row-major: element (r, c) with
            // r in [0,BLOCK_M), c in [0,GLOBAL_K), in that nested order
            // (c innermost/fastest, r outermost, matching plain
            // row-major streaming). We must land it at the 4D
            // coordinate (kk=c%NATIVE_K, mm=r%NATIVE_M, k_t=c/NATIVE_K,
            // m_t=r/NATIVE_M) of matA_buf's logical shape above.
            //
            // buffer_dimension is given fastest-first per the ADF
            // convention (dimension[0] contiguous): {kk, mm, k_t, m_t}.
            // tiling_dimension={1,1,1,1} + one traversing_parameters
            // entry per axis (innermost/i=0 first) reproduces the same
            // nested-loop order the row-major source arrives in: c%4,
            // then c/4, then r%4, then r/4 -- i.e. sweep kk fastest
            // (matches the source's fastest-moving index), then k_t,
            // then mm, then m_t slowest.
            //
            // UNVERIFIED: this assumes traversing_parameters.dimension
            // indexes buffer_dimension/tiling_dimension 0-based, and
            // that tile_traversal can express a full axis permutation
            // (not just rectangular sub-tile stepping within a fixed
            // dimension order). Neither is confirmed against a real
            // aiecompiler run -- verify this exact permutation against
            // a known A pattern (PE_ROWS=PE_COLS=1, dump matA_buf) in
            // x86simulator before trusting it across the full array.
            // If tile_traversal turns out not to support axis
            // permutation, this write-side descriptor needs to be
            // rebuilt on adf::buffer_descriptor()'s raw stepsize/wrap
            // vectors instead.
            adf::write_access(matA_buf[pr].in[0]) = adf::tiling({
                .buffer_dimension = {NATIVE_K, NATIVE_M, K_TILES_TOTAL, M_TILES_TOTAL},
                .tiling_dimension = {1, 1, 1, 1},
                .offset           = {0, 0, 0, 0},
                .tile_traversal   = {
                    /*i=0, innermost*/ {.dimension = 0, .stride = 1,    .wrap = NATIVE_K},       // kk = c % NATIVE_K
                    /*i=1*/             {.dimension = 2, .stride = 1,    .wrap = K_TILES_TOTAL},  // k_t = c / NATIVE_K
                    /*i=2*/             {.dimension = 1, .stride = 1,    .wrap = NATIVE_M},       // mm = r % NATIVE_M
                    /*i=3, outermost*/  {.dimension = 3, .stride = 1,    .wrap = M_TILES_TOTAL},  // m_t = r / NATIVE_M
                }
            });

            // --- READ SIDE: pre-tiled buffer -> kernel, one K_CHUNK slab per call ---
            // No permutation needed here -- the buffer is already in the
            // kernel's expected order. Each invocation needs the full
            // m_t range but only K_TILES_PER_CHUNK of the K_TILES_TOTAL
            // k-tiles, i.e. a rectangular sub-extraction of dim2, with
            // the dim2 base offset advancing by K_TILES_PER_CHUNK every
            // call and wrapping every K_ITERS calls (matching
            // matmult.cc's own k_iter_counter, which must stay in sync
            // with this wrap -- both are driven by K_ITERS).
            //
            // UNVERIFIED, same caveat as above: confirm in simulation
            // that this offset genuinely auto-advances per kernel
            // invocation (per repetition_count firing) and not per
            // graph::run() call -- if it advances at the wrong
            // granularity, k_iter_counter in matmult.cc and this
            // descriptor will desync silently.
            adf::read_access(matA_buf[pr].out[0]) = adf::tiling({
                .buffer_dimension = {NATIVE_K, NATIVE_M, K_TILES_TOTAL, M_TILES_TOTAL},
                .tiling_dimension = {NATIVE_K, NATIVE_M, K_TILES_PER_CHUNK, M_TILES_TOTAL},
                .offset           = {0, 0, 0, 0},
                .tile_traversal   = {
                    {.dimension = 2, .stride = K_TILES_PER_CHUNK, .wrap = K_ITERS}
                }
            });

            // PLIO -> memory tile. Refilled once per logical row-block
            // this PE-row is responsible for (BLOCKS_PER_PE_ROW times
            // over the run), each time delivering the full BLOCK_M x
            // GLOBAL_K row-strip for that block.
            connect<>(inA[pr].out[0], matA_buf[pr].in[0]);
        }
        for (unsigned pc = 0; pc < PE_COLS; ++pc) {
            const std::string tagB = std::to_string(pc);
            inB[pc] = input_plio::create("inB_" + tagB, plio_64_bits, "data/peB_" + tagB + ".txt");
        }

        for (unsigned g = 0; g < NGRP; ++g) {
            const unsigned w = grp_size(g) * BLOCK_N;
            c_grp[g] = adf::shared_buffer<int16>::create({w, BLOCK_M}, grp_size(g), 1);
            adf::num_buffers(c_grp[g]) = 2;
            adf::repetition_count(c_grp[g]) = BLOCKS_PER_PE;
            adf::read_access(c_grp[g].out[0]) = adf::tiling({
                .buffer_dimension = {w, BLOCK_M},
                .tiling_dimension = {w, BLOCK_M},
                .offset           = {0, 0}
            });
        }

        c_all = adf::shared_buffer<int16>::create({GLOBAL_N, BLOCK_M}, NGRP, 2);
        adf::num_buffers(c_all) = 2;
        adf::repetition_count(c_all) = BLOCKS_PER_PE;     // one fill per DART row block
        adf::read_access(c_all.out[0]) = adf::tiling({
            .buffer_dimension = {GLOBAL_N, BLOCK_M},
            .tiling_dimension = {GLOBAL_N, ROWS_PER_CALL},
            .offset           = {0, 0},
            .tile_traversal   = {{.dimension = 1, .stride = ROWS_PER_CALL, .wrap = BLOCK_M / ROWS_PER_CALL}}
        });
        adf::read_access(c_all.out[1]) = adf::tiling({
            .buffer_dimension = {GLOBAL_N, BLOCK_M},
            .tiling_dimension = {GLOBAL_N, BLOCK_M},
            .offset           = {0, 0}
        });

        smax = kernel::create(softmax_rows);
        source(smax) = "softmax_rows.cpp";
        runtime<ratio>(smax) = 0.9;
        repetition_count(smax) = GLOBAL_M / ROWS_PER_CALL;
        for (unsigned g = 0; g < NGRP; ++g) {
            connect<>(c_grp[g].out[0], c_all.in[g]);
            adf::write_access(c_all.in[g]) = adf::tiling({
                .buffer_dimension = {GLOBAL_N, BLOCK_M},
                .tiling_dimension = {grp_size(g) * BLOCK_N, BLOCK_M},
                .offset           = {(int)(grp_first(g) * BLOCK_N), 0}
            });
        }
        connect<>(c_all.out[0], smax.in[0]);
        dimensions(smax.in[0]) = {BUF_N};
        outS = output_plio::create("outS", plio_128_bits, "data/smax_out.txt");
        connect<>(smax.out[0], outS.in[0]);
        dimensions(smax.out[0]) = {BUF_N};
        outC = output_plio::create("outC", plio_128_bits, "data/c_out.txt");
        connect<>(c_all.out[1], outC.in[0]);

        for (unsigned pr = 0; pr < PE_ROWS; ++pr) {
            for (unsigned pc = 0; pc < PE_COLS; ++pc) {
                mm[pr][pc] = kernel::create(matmult_block);
                source(mm[pr][pc])         = "matmult.cc";
                runtime<ratio>(mm[pr][pc]) = 0.9;

                // Each physical tile is invoked once per (logical block,
                // K-chunk) pair it owns -- BLOCKS_PER_PE blocks, K_ITERS
                // chunks each. See scripts/generate_stimulus.py for the
                // matching per-row/per-column A/B stimulus file layout.
                repetition_count(mm[pr][pc]) = INVOCATIONS_PER_PE;

                const std::string tag = std::to_string(pr) + "_" + std::to_string(pc);

                // Simulation stimulus only -- see scripts/generate_stimulus.py.

                // A now comes from the memory-tile buffer instead of
                // straight off the PLIO -- every tile in PE-row pr
                // shares matA_buf[pr].out[0]; every tile in PE-column pc
                // still shares inB[pc] directly.
                // Buffer-API ports (same sizes as the former windows, in int16 elements).
                connect<>(matA_buf[pr].out[0], mm[pr][pc].in[0]);
                dimensions(mm[pr][pc].in[0]) = {BLOCK_M * K_CHUNK};
                connect<>(inB[pc].out[0], mm[pr][pc].in[1]);
                dimensions(mm[pr][pc].in[1]) = {K_CHUNK * BLOCK_N};
                // C is asynchronous: released only on the last K iteration of each
                // block (see matmult.cc), so each tile sends BLOCKS_PER_PE buffers per
                // run instead of INVOCATIONS_PER_PE.
                const unsigned g = pc < 12 ? pc / 6 : 2 + (pc - 12) / 5;
                const unsigned j = pc - grp_first(g);
                connect<>(mm[pr][pc].out[0], c_grp[g].in[j]);
                adf::write_access(c_grp[g].in[j]) = adf::tiling({
                    .buffer_dimension = {grp_size(g) * BLOCK_N, BLOCK_M},
                    .tiling_dimension = {BLOCK_N, BLOCK_M},
                    .offset           = {(int)(j * BLOCK_N), 0}
                });
                dimensions(mm[pr][pc].out[0]) = {BLOCK_M * BLOCK_N};
                // (No graph-level async(): with the buffer API the kernel signature's
                // output_async_buffer is what makes the port asynchronous.)
            }
        }
    }
};
