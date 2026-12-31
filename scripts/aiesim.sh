#!/bin/bash
# Copyright (c) 2026 Jose Nunez-Yanez
# SPDX-License-Identifier: Apache-2.0
# AIE simulation, and check of C and softmax(C) against the reference. usage: aiesim.sh <size>
set -euo pipefail
. "$(dirname "$0")/common.sh"
D=$(aie_dir "$1"); cd "$D"
log "generating stimulus"
python3 scripts/generate_stimulus_tiling.py > /dev/null
rm -rf aiesim_out
log "aiesim, N=$1"
run_with "$VITIS_AIE" "$PWD/aiesim.log" aiesimulator --pkg-dir=build/Work --input-dir=. --output-dir=aiesim_out
{
  grep -oE 'Total Simulation time [0-9]+ ps, Wall clock time [0-9.]+ s' aiesim.log || true
  if python3 check_softmax.py aiesim_out; then echo "TEST PASSED"; else echo "TEST FAILED"; exit 1; fi
} | tee build/aiesim_result.txt
