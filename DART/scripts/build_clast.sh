#!/bin/bash
# Full build of one "C only on last K" DART folder (clast_<size>_300):
#   AIE graph (2024.2) and dma_hls HLS (2025.2, 300 MHz) in parallel, register-map check,
#   host ELF (2024.2) from the new aie_control.cpp, v++ 2025.2 link at 300 MHz,
#   automatic post-route phys_opt + --reuse_impl if timing fails, then the SD image.
# usage: build_clast.sh <folder>
#   REUSE_AIE=1 build_clast.sh <folder>  keeps an existing aie/build (already compiled and
#   simulated) instead of recompiling the graph.
set -o pipefail
D=$(cd "$1" && pwd) || exit 1
PFM=/mnt/tmp/workspace_2026_rc/base_pfm_ve2302/export/base_pfm_ve2302/base_pfm_ve2302.xpfm
ADF=$D/aie/build/libadf.a
log() { echo "[$(date +%T)] $*"; }

if [ "$REUSE_AIE" = 1 ] && [ -f $ADF ]; then
  log "reusing AIE build $ADF; HLS (2025.2) started"
  true & AIE_PID=$!
else
log "AIE (2024.2) and HLS (2025.2) started"
( cd $D/aie && rm -rf build && mkdir build && cd build && source /tools/Xilinx/Vitis/2024.2/settings64.sh &&
  v++ -c --mode aie --target hw --config $D/aie/aiecompiler.cfg --platform $PFM --work_dir $D/aie/build/Work $D/aie/graph.cpp > aie.log 2>&1 ) &
AIE_PID=$!
fi
( cd $D/pl && rm -rf w && source /tools/Xilinx/2025.2/Vitis/settings64.sh &&
  v++ -c --mode hls --config hls_config.cfg --work_dir w > hls.log 2>&1 &&
  vitis-run --mode hls --package --config hls_config.cfg --work_dir w > package_xo.log 2>&1 ) || { log "HLS FAILED"; exit 1; }
log "HLS done: $(grep -oE 'Estimated Fmax: [0-9.]+ MHz' $D/pl/hls.log)"
H=$(find $D/pl/w -name xdma_hls_hw.h -path '*impl*' | head -1)
for e in "MATA 0x010" "MATB0 0x01c" "MATB31 0x190" "MATC 0x19c"; do set -- $e
  grep -qE "#define XDMA_HLS_CONTROL_ADDR_$1_DATA +$2\$" "$H" || { log "register map changed: $1"; exit 3; }; done
wait $AIE_PID || { log "AIE FAILED"; exit 1; }
[ -f $ADF ] || { log "AIE produced no libadf.a"; exit 1; }
log "AIE done"

( cd $D/app && rm -rf build && make > make.log 2>&1 ) || { log "HOST BUILD FAILED"; exit 1; }
log "host ELF built"

source /tools/Xilinx/2025.2/Vitis/settings64.sh
cd $D/link
v++ --platform $PFM --target hw --link ../pl/w/dma_hls.xo --config link.cfg $ADF -o dart.xsa > link.log 2>&1
if [ ! -f dart.xsa ]; then
  grep -q 'design did not meet timing' link.log || { log "LINK FAILED (not timing)"; exit 1; }
  I=$(find $D/link/binary_container_1 -type d -path '*prj.runs/impl_1' | head -1)
  log "timing failed: $(grep -A2 -E '^\s+WNS\(ns\)' $I/route_report_timing_summary_0.rpt | tail -1 | awk '{print "WNS",$1,"endpoints",$3}'); running post-route phys_opt"
  cp link.log link_timing_fail.log
  sed "s#^open_checkpoint .*#open_checkpoint $I/vu_sys_wrapper_routed.dcp#" /mnt/tmp/dart/hls_2025_2/b1burst_1024_300/timing_fix/physopt.tcl > $D/timing_fix/physopt.tcl
  ( cd $D/timing_fix && source /tools/Xilinx/2025.2/Vivado/settings64.sh && vivado -mode batch -nojournal -source physopt.tcl -log physopt.log > /dev/null 2>&1 )
  W=$(grep -E '^FINAL_WNS' $D/timing_fix/physopt.log | awk '{print $2}')
  log "after phys_opt: WNS $W"
  awk -v w="$W" 'BEGIN{exit !(w >= 0)}' || { log "TIMING NOT CLOSED"; exit 2; }
  v++ --platform $PFM --target hw --link ../pl/w/dma_hls.xo --config link.cfg $ADF --reuse_impl ../timing_fix/postroute_physopt.dcp -o dart.xsa > link.log 2>&1
  [ -f dart.xsa ] || { log "REUSE_IMPL LINK FAILED"; exit 1; }
fi
log "link done"

sed -i "s#^ps_elf=.*#ps_elf=$D/app/build/dart_app_component.elf,a72-0#" $D/package/package.cfg
cd $D/package && rm -rf package package.build &&
  v++ --platform $PFM --target hw --package --config package.cfg ../link/dart.xsa $ADF -o dart.xclbin > package.log 2>&1 || { log "PACKAGE FAILED"; exit 1; }
log "BUILD_OK: $D/package/package/sd_card.img"
