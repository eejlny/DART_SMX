#pragma once

#include <adf.h>
#include "config.h"

void softmax_rows(adf::input_buffer<int16>& __restrict in,
                  adf::output_buffer<int16>& __restrict out);
