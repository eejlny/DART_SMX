#!/bin/bash
# Copyright (c) 2026 Jose Nunez-Yanez
# SPDX-License-Identifier: Apache-2.0
# Stand-alone softmax kernel on one tile: compile, simulate, check and report cycles per row.
# usage: softmax.sh <rows folder> <row length> <rows per call>
set -euo pipefail
. "$(dirname "$0")/common.sh"
need_platform
cd "$ROOT/$1"
log "softmax kernel, N=$2, $3 rows per call"
run_with "$VITIS_AIE" "$PWD/softmax.log" make gen aiecom aiesim PLATFORM="$PLATFORM" ROW_N="$2" ROWS_PER_CALL="$3"
make --no-print-directory check ROW_N="$2" ROWS_PER_CALL="$3"
