// Copyright (c) 2026 Jose Nunez-Yanez
// SPDX-License-Identifier: Apache-2.0
#include "kernels.h"
#include <aie_api/aie.hpp>
#include <aie_api/aie_adf.hpp>

// Optimized kernel (kopt): same buffers, data layouts and results as the clast128
// kernel, restructured for throughput:
//   - the first_k / last_k decisions are hoisted out of the loops (one template
//     instance per case), so the inner loop has no branches and can be software
//     pipelined;
//   - two M tiles are computed per iteration with independent accumulators that
//     share each B load, so MACs overlap with loads and with the SRS latency;
//   - C is narrowed and written with vector stores instead of 2048 scalar stores.
// Narrowing keeps the low 16 bits of each int32 sum, exactly like the former
// static_cast<int16>, so the output is bit-identical.

using MMUL = aie::mmul<NATIVE_M, NATIVE_K, NATIVE_N, int16, int16>;

constexpr unsigned m_tiles = BLOCK_M / NATIVE_M;
constexpr unsigned n_tiles = BLOCK_N / NATIVE_N;
constexpr unsigned k_tiles = K_CHUNK / NATIVE_K;
static_assert(m_tiles % 2 == 0, "M tiles are processed in pairs");

// Static persistent accumulation buffer on the local tile stack, (m_t, n_t) tile order
static int32 acc_buf[m_tiles * n_tiles * MMUL::size_C] __attribute__((aligned(32)));
static unsigned k_iter_counter = 0;

// Low 16 bits of each int32 lane (little-endian: the even int16 halves).
static inline aie::vector<int16, MMUL::size_C> low16(aie::vector<int32, MMUL::size_C> v) {
    return aie::filter_even(v.template cast_to<int16>());
}

// One NATIVE_M x NATIVE_N C tile, row-major in the BLOCK_M x BLOCK_N C buffer.
static inline void store_c_tile(int16* __restrict out, aie::vector<int16, MMUL::size_C> c) {
    if constexpr (BLOCK_N == NATIVE_N) {
        aie::store_v(out, c);                                  // rows are contiguous
    } else {
        for (unsigned mm = 0; mm < NATIVE_M; ++mm) chess_flatten_loop
            aie::store_v(out + mm * BLOCK_N, c.template extract<NATIVE_N>(mm));
    }
}

template <bool FIRST, bool LAST>
static inline void block_pass(const int16* __restrict a_base,
                              const int16* __restrict b_base,
                              int16* __restrict c_base) {
    for (unsigned n_t = 0; n_t < n_tiles; ++n_t) {
        const int16* __restrict pa = a_base;
        // 512 build: the chess scheduler never finished with the K loop flattened (with or
        // without pipelining here), so K stays a loop and is pipelined instead.
        for (unsigned m_t = 0; m_t < m_tiles; m_t += 2)
            chess_loop_range(m_tiles / 2, m_tiles / 2) {
            // A tiles (m_t, k_t) and (m_t + 1, k_t); B tile (k_t, n_t)
            const int16* __restrict pa1 = pa + k_tiles * MMUL::size_A;
            const int16* __restrict pb  = b_base + n_t * MMUL::size_B;
            MMUL acc0, acc1;
            {
                auto vb = aie::load_v<MMUL::size_B>(pb);
                acc0.mul(aie::load_v<MMUL::size_A>(pa), vb);
                acc1.mul(aie::load_v<MMUL::size_A>(pa1), vb);
            }
            for (unsigned k_t = 1; k_t < k_tiles; ++k_t)
                chess_prepare_for_pipelining chess_loop_range(k_tiles - 1, k_tiles - 1) {
                auto vb = aie::load_v<MMUL::size_B>(pb + k_t * n_tiles * MMUL::size_B);
                acc0.mac(aie::load_v<MMUL::size_A>(pa + k_t * MMUL::size_A), vb);
                acc1.mac(aie::load_v<MMUL::size_A>(pa1 + k_t * MMUL::size_A), vb);
            }
            pa += 2 * k_tiles * MMUL::size_A;

            int32* __restrict acc0_ptr = &acc_buf[(m_t * n_tiles + n_t) * MMUL::size_C];
            int32* __restrict acc1_ptr = acc0_ptr + n_tiles * MMUL::size_C;
            auto v0 = acc0.template to_vector<int32>();
            auto v1 = acc1.template to_vector<int32>();
            if constexpr (!FIRST) {
                v0 = aie::add(aie::load_v<MMUL::size_C>(acc0_ptr), v0);
                v1 = aie::add(aie::load_v<MMUL::size_C>(acc1_ptr), v1);
            }
            if constexpr (LAST) {
                // Partial sums are not needed after the last K chunk: narrow and emit C.
                int16* out0 = c_base + (m_t * NATIVE_M) * BLOCK_N + n_t * NATIVE_N;
                store_c_tile(out0, low16(v0));
                store_c_tile(out0 + NATIVE_M * BLOCK_N, low16(v1));
            } else {
                aie::store_v(acc0_ptr, v0);
                aie::store_v(acc1_ptr, v1);
            }
        }
    }
}

void matmult_block(adf::input_buffer<int16>& __restrict matA,
                   adf::input_buffer<int16>& __restrict matB,
                   adf::output_async_buffer<int16>& __restrict matC) {
    const bool first_k = (k_iter_counter == 0);
    const bool last_k  = (k_iter_counter == K_ITERS - 1);

    const int16* a_base = matA.data();
    const int16* b_base = matB.data();

    // The C buffer is only acquired on the last K iteration: it is the only one that writes C.
    if (last_k) {
        matC.acquire();
        int16* c_base = matC.data();
        if (first_k) block_pass<true, true>(a_base, b_base, c_base);
        else         block_pass<false, true>(a_base, b_base, c_base);
        matC.release();
    } else if (first_k) {
        block_pass<true, false>(a_base, b_base, nullptr);
    } else {
        block_pass<false, false>(a_base, b_base, nullptr);
    }

    // Keep state tracking locked to K_ITERS loop boundaries
    k_iter_counter = last_k ? 0 : (k_iter_counter + 1);
}
