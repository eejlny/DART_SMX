// Copyright (c) 2026 Jose Nunez-Yanez
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <adf.h>
#include "softmax_rows.h"
#include "config.h"

using namespace adf;

class softmax_rows_graph : public graph {
private:
    kernel k;

public:
    input_plio  din;
    output_plio dout;

    softmax_rows_graph()
    {
        din  = input_plio::create("DIN",  plio_64_bits, "data/in.txt");
        dout = output_plio::create("DOUT", plio_64_bits, "data/out_aie.txt");

        k = kernel::create(softmax_rows);
        source(k) = "src/softmax_rows.cpp";
        runtime<ratio>(k) = 0.9;

        connect(din.out[0], k.in[0]);
        connect(k.out[0], dout.in[0]);
        dimensions(k.in[0])  = {BUF_N};
        dimensions(k.out[0]) = {BUF_N};
    }
};
