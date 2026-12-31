#!/bin/bash
# Copyright (c) 2026 Jose Nunez-Yanez
# SPDX-License-Identifier: Apache-2.0
# HLS data mover (Vitis 2024.2). usage: hls.sh <size> csim|build
set -euo pipefail
. "$(dirname "$0")/common.sh"
D=$(aie_dir "$1"); cd "$D/pl"
if [ "$2" = csim ]; then
  log "HLS C simulation, N=$1"
  rm -rf build/csim; mkdir -p build
  run_with "$VITIS_HW" "$PWD/build/csim.log" vitis-run --mode hls --csim --config hls_config.cfg --work_dir build/csim
  grep -E '^mode |TEST (PASSED|FAILED)' build/csim.log
  grep -q 'TEST PASSED' build/csim.log
  exit
fi
log "HLS synthesis, N=$1"
rm -rf w
run_with "$VITIS_HW" "$PWD/hls.log" v++ -c --mode hls --config hls_config.cfg --work_dir w
run_with "$VITIS_HW" "$PWD/package_xo.log" vitis-run --mode hls --package --config hls_config.cfg --work_dir w
[ -f w/dma_hls.xo ] || die "no dma_hls.xo produced, see $PWD/package_xo.log"
# The host programs use fixed register offsets: stop if HLS moved them.
H=$(find w -name xdma_hls_hw.h -path '*impl*' | head -1)
[ -n "$H" ] || die "xdma_hls_hw.h not found in $PWD/w"
for e in "MATA 0x010" "MATB0 0x01c" "MATB31 0x190" "MATC 0x19c" "MODE 0x1a8"; do
  read -r name addr <<< "$e"
  grep -qE "#define XDMA_HLS_CONTROL_ADDR_${name}_DATA +${addr}\$" "$H" || die "register map changed: $name"
done
log "HLS done: $(grep -oE 'Estimated Fmax: [0-9.]+ MHz' hls.log | tail -1)"
