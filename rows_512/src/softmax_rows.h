// Copyright (c) 2026 Jose Nunez-Yanez
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <adf.h>
#include "config.h"

void softmax_rows(adf::input_buffer<int16>& __restrict in,
                  adf::output_buffer<int16>& __restrict out);
