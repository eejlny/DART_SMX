#!/bin/bash
# Copyright (c) 2026 Jose Nunez-Yanez
# SPDX-License-Identifier: Apache-2.0
# v++ link at 300 MHz (Vitis 2024.2). If timing fails, runs a post-route phys_opt and
# links again from that checkpoint. usage: link.sh <size>
set -euo pipefail
. "$(dirname "$0")/common.sh"
A=$(aie_dir "$1"); D=$(hw_dir "$1"); need_platform
ADF=$A/build/libadf.a
cd "$D/link"; rm -f dart.xsa
link() {
  run_with "$VITIS_HW" "$PWD/link.log" v++ --platform "$PLATFORM" --target hw --link "$A/pl/w/dma_hls.xo" \
    --config link.cfg "$ADF" "$@" -o dart.xsa
}
log "link, N=$1 (this takes the longest)"
link || true
if [ ! -f dart.xsa ]; then
  grep -q 'design did not meet timing' link.log || die "link failed (not timing), see $PWD/link.log"
  cp link.log link_timing_fail.log
  I=$(find "$PWD/binary_container_1" -type d -path '*prj.runs/impl_1' | head -1)
  [ -n "$I" ] || die "implementation run not found in $PWD/binary_container_1"
  log "timing failed, running post-route phys_opt"
  mkdir -p "$D/timing_fix"; cd "$D/timing_fix"
  export ROUTED_DCP=$I/vu_sys_wrapper_routed.dcp
  run_with "$VIVADO_HW" "$PWD/vivado.out" vivado -mode batch -nojournal -source "$ROOT/scripts/physopt.tcl" -log physopt.log
  W=$(awk '/^FINAL_WNS/ {print $2}' physopt.log)
  log "WNS after phys_opt: ${W:-unknown}"
  awk -v w="${W:--1}" 'BEGIN{exit !(w >= 0)}' || die "timing not closed"
  cd "$D/link"
  link --reuse_impl ../timing_fix/postroute_physopt.dcp
  [ -f dart.xsa ] || die "link with the phys_opt checkpoint failed, see $PWD/link.log"
fi
log "link done: $PWD/dart.xsa"
