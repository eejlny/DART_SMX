// Copyright (c) 2026 Jose Nunez-Yanez
// SPDX-License-Identifier: Apache-2.0
// C-simulation testbench for the mode-select output path of dma_hls.
// The AIE side is modelled by pre-filled streams: strmInp_from_C carries a known
// C pattern, strmInp_from_S a different known "softmax" pattern. For mode 0 and
// mode 1 the test checks that matC holds exactly the selected stream, that the
// other stream was fully drained, and that A and B were still streamed out.
#include <cstdio>
#include <vector>
#include "hls_gemm_config_1024.h"

#define B_ARGS(X) \
    X(0) X(1) X(2) X(3) X(4) X(5) X(6) X(7) X(8) X(9) X(10) X(11) X(12) X(13) X(14) X(15) \
    X(16) X(17) X(18) X(19) X(20) X(21) X(22) X(23) X(24) X(25) X(26) X(27) X(28) X(29) X(30) X(31)
#define B_PTR_DECL(p) const ap_uint<512> *matB##p,
#define B_STRM_DECL(p) hls::stream<ap_axiu<64, 0, 0, 0>> &strmOut_to_B##p,

extern "C" void dma_hls(const ap_uint<128> *matA, B_ARGS(B_PTR_DECL)
                        ap_uint<128> *matC, unsigned mode,
                        hls::stream<ap_axiu<128, 0, 0, 0>> &strmOut_to_A0,
                        B_ARGS(B_STRM_DECL)
                        hls::stream<ap_axiu<128, 0, 0, 0>> &strmInp_from_C,
                        hls::stream<ap_axiu<128, 0, 0, 0>> &strmInp_from_S);

static constexpr unsigned OUT_WORDS = GLOBAL_M * GLOBAL_N / 8;

static ap_uint<128> pattern(unsigned i, bool smax) {
    ap_uint<128> w;
    for (unsigned j = 0; j < 4; ++j)
        w.range(32 * j + 31, 32 * j) = (smax ? 0xA5000000u : 0x3C000000u) ^ (4 * i + j);
    return w;
}

static int run(unsigned mode) {
    std::vector<ap_uint<128> > A(GLOBAL_M * GLOBAL_K / 8), C(OUT_WORDS, 0);
    std::vector<ap_uint<512> > B(GLOBAL_K * GLOBAL_N / 32);
    for (unsigned i = 0; i < A.size(); ++i) A[i] = i;
    for (unsigned i = 0; i < B.size(); ++i) B[i] = i;

    hls::stream<ap_axiu<128, 0, 0, 0>> sA, sC("strmInp_from_C"), sS("strmInp_from_S");
    hls::stream<ap_axiu<64, 0, 0, 0>> sB[32];
    for (unsigned i = 0; i < OUT_WORDS; ++i) {
        ap_axiu<128, 0, 0, 0> c, s;
        c.data = pattern(i, false); c.last = (i == OUT_WORDS - 1);
        s.data = pattern(i, true);  s.last = (i == OUT_WORDS - 1);
        sC.write(c);
        sS.write(s);
    }

#define B_PTR_ARG(p) B.data(),
#define B_STRM_ARG(p) sB[p],
    dma_hls(A.data(), B_ARGS(B_PTR_ARG) C.data(), mode, sA, B_ARGS(B_STRM_ARG) sC, sS);

    int err = 0;
    for (unsigned i = 0; i < OUT_WORDS; ++i)
        if (C[i] != pattern(i, mode != 0)) {
            if (err < 5) printf("  mode %u: matC[%u] mismatch\n", mode, i);
            ++err;
        }
    if (!sC.empty() || !sS.empty()) {
        printf("  mode %u: output stream not drained (C %d, S %d left)\n", mode, (int)sC.size(), (int)sS.size());
        ++err;
    }
    unsigned na = 0, nb = 0;
    bool a_ok = true;
    while (!sA.empty()) { a_ok &= (sA.read().data == A[na]); ++na; }
    for (unsigned p = 0; p < 32; ++p)
        while (!sB[p].empty()) { sB[p].read(); ++nb; }
    if (na != A.size() || !a_ok) { printf("  mode %u: A stream wrong (%u beats)\n", mode, na); ++err; }
    if (nb == 0) { printf("  mode %u: no B beats\n", mode); ++err; }
    printf("mode %u (%s): %s, %u A beats, %u B beats, %d errors\n", mode,
           mode ? "softmax" : "DART C", err ? "FAIL" : "PASS", na, nb, err);
    return err;
}

int main() {
    int err = run(0) + run(1);
    printf(err ? "TEST FAILED\n" : "TEST PASSED\n");
    return err ? 1 : 0;
}
