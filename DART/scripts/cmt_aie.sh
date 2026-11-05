#!/bin/bash
# AIE compile + profiled aiesim + outC check of one cmt_<size>_300 folder.
# usage: [NOSIM=1] cmt_aie.sh <folder>   (NOSIM=1: compile only)
D=$(cd "$1" && pwd); PFM=/mnt/tmp/workspace_2026_rc/base_pfm_ve2302/export/base_pfm_ve2302/base_pfm_ve2302.xpfm
log() { echo "[$(date +%T)] $*"; }
log "AIE compile started"
( cd $D/aie && rm -rf build && mkdir build && cd build && source /tools/Xilinx/Vitis/2024.2/settings64.sh &&
  v++ -c --mode aie --target hw --config $D/aie/aiecompiler.cfg --platform $PFM --work_dir $D/aie/build/Work $D/aie/graph.cpp > aie.log 2>&1 )
[ -f $D/aie/build/libadf.a ] || { log "AIE FAILED"; grep -E 'ERROR|error:' $D/aie/build/aie.log | head -20; exit 1; }
[ "$NOSIM" = 1 ] && { log "AIE done (NOSIM)"; exit 0; }
log "AIE done; aiesim started"
/mnt/tmp/dart/hls_2025_2/run_aiesim_cmt.sh $D > $D/aiesim_result.txt 2>&1
cat $D/aiesim_result.txt; log "aiesim done"
