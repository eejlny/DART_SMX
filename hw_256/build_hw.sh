#!/bin/bash
# Hardware build of DART 256 + softmax with the mode-select dma_hls, adapted from
# /mnt/tmp/dart/hls_2025_2/build_clast.sh:
#   reuses the AIE graph already compiled and simulated in ../integ_256_v3 (2024.2),
#   packages ../integ_256_v3/pl (HLS 2025.2, 300 MHz) as an .xo and checks its register
#   map, builds the host ELF (2024.2), links with v++ 2025.2 at 300 MHz (post-route
#   phys_opt + --reuse_impl if timing fails) and packages the SD card image.
# usage: build_hw.sh
set -o pipefail
D=$(cd "$(dirname "$0")" && pwd)
AIE=$(cd "$D/../integ_256_v3" && pwd)
PL=$AIE/pl
PFM=/mnt/tmp/workspace_2026_rc/base_pfm_ve2302/export/base_pfm_ve2302/base_pfm_ve2302.xpfm
ADF=$AIE/build/libadf.a
log() { echo "[$(date +%T)] $*"; }

[ -f $ADF ] || { log "no AIE build at $ADF"; exit 1; }

log "HLS (2025.2) synthesis + package started"
( cd $PL && rm -rf w && source /tools/Xilinx/2025.2/Vitis/settings64.sh &&
  v++ -c --mode hls --config hls_config.cfg --work_dir w > hls.log 2>&1 &&
  vitis-run --mode hls --package --config hls_config.cfg --work_dir w > package_xo.log 2>&1 ) || { log "HLS FAILED"; exit 1; }
XO=$(find $PL/w -name dma_hls.xo | head -1)
[ -f "$XO" ] || { log "no dma_hls.xo"; exit 1; }
log "HLS done: $(grep -oE 'Estimated Fmax: [0-9.]+ MHz' $PL/hls.log), $XO"
H=$(find $PL/w -name xdma_hls_hw.h -path '*impl*' | head -1)
for e in "MATA 0x010" "MATB0 0x01c" "MATB31 0x190" "MATC 0x19c" "MODE 0x1a8"; do set -- $e
  grep -qE "#define XDMA_HLS_CONTROL_ADDR_$1_DATA +$2\$" "$H" || { log "register map changed: $1"; exit 3; }; done

( cd $D/app && rm -rf build && make > make.log 2>&1 ) || { log "HOST BUILD FAILED"; exit 1; }
log "host ELF built"

source /tools/Xilinx/2025.2/Vitis/settings64.sh
cd $D/link && rm -rf binary_container_1 dart.xsa
v++ --platform $PFM --target hw --link $XO --config link.cfg $ADF -o dart.xsa > link.log 2>&1
if [ ! -f dart.xsa ]; then
  grep -q 'design did not meet timing' link.log || { log "LINK FAILED (not timing)"; exit 1; }
  I=$(find $D/link/binary_container_1 -type d -path '*prj.runs/impl_1' | head -1)
  log "timing failed: $(grep -A2 -E '^\s+WNS\(ns\)' $I/route_report_timing_summary_0.rpt | tail -1 | awk '{print "WNS",$1,"endpoints",$3}'); running post-route phys_opt"
  cp link.log link_timing_fail.log
  sed "s#^open_checkpoint .*#open_checkpoint $I/vu_sys_wrapper_routed.dcp#" /mnt/tmp/dart/hls_2025_2/kopt_256_300/timing_fix/physopt.tcl > $D/timing_fix/physopt.tcl
  ( cd $D/timing_fix && source /tools/Xilinx/2025.2/Vivado/settings64.sh && vivado -mode batch -nojournal -source physopt.tcl -log physopt.log > /dev/null 2>&1 )
  W=$(grep -E '^FINAL_WNS' $D/timing_fix/physopt.log | awk '{print $2}')
  log "after phys_opt: WNS $W"
  awk -v w="$W" 'BEGIN{exit !(w >= 0)}' || { log "TIMING NOT CLOSED"; exit 2; }
  v++ --platform $PFM --target hw --link $XO --config link.cfg $ADF --reuse_impl ../timing_fix/postroute_physopt.dcp -o dart.xsa > link.log 2>&1
  [ -f dart.xsa ] || { log "REUSE_IMPL LINK FAILED"; exit 1; }
fi
log "link done"

cd $D/package && rm -rf package package.build &&
  v++ --platform $PFM --target hw --package --config package.cfg ../link/dart.xsa $ADF -o dart.xclbin > package.log 2>&1 || { log "PACKAGE FAILED"; exit 1; }
log "BUILD_OK: $D/package/package/sd_card.img"
