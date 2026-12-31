// Copyright (c) 2026 Jose Nunez-Yanez
// SPDX-License-Identifier: Apache-2.0
// Optimized row softmax: int16 input, bfloat16 output (as int16 bits).
//
// Three passes per row instead of six, and each phase runs over all
// ROWS_PER_CALL rows before the next one starts, so the per-row reduction
// latencies (max, sum, 1/sum) overlap instead of stalling once per row:
//   A. row maxima
//   B. integer exp estimate written as bfloat16 bits to a scratch buffer, summed on the fly
//   C. 1/sum per row
//   D. scale scratch by 1/sum into the output buffer
#include <aie_api/aie.hpp>
#include <aie_api/aie_adf.hpp>
#include "softmax_rows.h"

alignas(32) static int16 ebuf[BUF_N];                      // exp estimates (bfloat16 bits)
alignas(32) static float sums[ROWS_PER_CALL][16];          // per-row partial sums

void softmax_rows(adf::input_buffer<int16>& __restrict in,
                  adf::output_buffer<int16>& __restrict out)
{
    aie::set_rounding(aie::rounding_mode::conv_even);
    aie::set_saturation(aie::saturation_mode::saturate);

    const int16* __restrict pin  = in.data();
    bfloat16* __restrict    pout = (bfloat16*)out.data();
    int16 row_max[ROWS_PER_CALL];

    // A. row maxima
    for (unsigned r = 0; r < ROWS_PER_CALL; r++)
        chess_prepare_for_pipelining
        chess_loop_count(ROWS_PER_CALL)
    {
        const int16* __restrict p = pin + r * ROW_N;
        aie::vector<int16, 32> vmax = aie::load_v<32>(p);
        for (unsigned i = 1; i < ROW_N / 32; i++)
            chess_unroll_loop(*)
        {
            vmax = aie::max(vmax, aie::load_v<32>(p + 32 * i));
        }
        row_max[r] = aie::reduce_max(vmax);
    }

    // B. bits = EXP_BIAS + ((x - max) * EXP_MUL >> EXP_SHIFT), clamped at 0, plus row sums
    aie::accum<acc32, 32> acc_bias;
    acc_bias.from_vector(aie::broadcast<int16, 32>(EXP_BIAS), EXP_SHIFT);

    for (unsigned r = 0; r < ROWS_PER_CALL; r++)
        chess_loop_count(ROWS_PER_CALL)
    {
        const int16* __restrict p = pin + r * ROW_N;
        int16* __restrict e_out = ebuf + r * ROW_N;
        const int16 m = row_max[r];
        aie::accum<accfloat, 16> accsum;
        accsum.from_vector(aie::zeros<bfloat16, 16>());

        for (unsigned i = 0; i < ROW_N / 32; i++)
            chess_prepare_for_pipelining
            chess_loop_count(ROW_N / 32)
        {
            aie::vector<int16, 32> d = aie::sub(aie::load_v<32>(p + 32 * i), m);
            aie::accum<acc32, 32> acc = aie::mac(acc_bias, d, (int16)EXP_MUL);
            aie::vector<int16, 32> bits = aie::max(acc.template to_vector<int16>(EXP_SHIFT), (int16)0);
            aie::store_v(e_out + 32 * i, bits);

            aie::vector<bfloat16, 32> e = bits.template cast_to<bfloat16>();
            accsum = aie::add(accsum, e.template extract<16>(0));
            accsum = aie::add(accsum, e.template extract<16>(1));
        }
        aie::store_v(sums[r], accsum.template to_vector<float>());
    }

    // C. 1/sum for all rows at once, as a bfloat16 vector (no scalar float division):
    //    first guess from the exponent bits, then two Newton steps y = y * (2 - x*y)
    alignas(32) float sumv[16];
    aie::store_v(sumv, aie::broadcast<float, 16>(1.0f));
    for (unsigned r = 0; r < ROWS_PER_CALL; r++)
        chess_loop_count(ROWS_PER_CALL)
    {
        sumv[r] = aie::reduce_add(aie::load_v<16>(sums[r]));
    }
    aie::accum<accfloat, 16> acc_x;
    acc_x.from_vector(aie::load_v<16>(sumv));
    const aie::vector<bfloat16, 16> x = acc_x.template to_vector<bfloat16>();
    aie::vector<bfloat16, 16> y =
        aie::sub(aie::broadcast<int16, 16>(0x7EF3), x.template cast_to<int16>()).template cast_to<bfloat16>();
    for (unsigned it = 0; it < 2; it++)
        chess_unroll_loop(*)
    {
        aie::accum<accfloat, 16> t;
        t.from_vector(aie::broadcast<float, 16>(2.0f));
        t = aie::msc(t, x, y);
        y = aie::to_vector<bfloat16>(aie::mul(y, t.template to_vector<bfloat16>()));
    }
    alignas(32) bfloat16 inv_sum[16];
    aie::store_v(inv_sum, y);

    // D. normalize scratch -> output
    for (unsigned r = 0; r < ROWS_PER_CALL; r++)
        chess_loop_count(ROWS_PER_CALL)
    {
        const bfloat16* __restrict e_in = (const bfloat16*)(ebuf + r * ROW_N);
        bfloat16* __restrict o = pout + r * ROW_N;
        const bfloat16 s = inv_sum[r];
        for (unsigned i = 0; i < ROW_N / 16; i++)
            chess_prepare_for_pipelining
            chess_loop_count(ROW_N / 16)
        {
            aie::store_v(o + 16 * i, aie::to_vector<bfloat16>(aie::mul(aie::load_v<16>(e_in + 16 * i), s)));
        }
    }
}
