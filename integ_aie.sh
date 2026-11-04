#!/bin/bash
# AIE compile (2024.2) + aiesim + check (raw C on outC and softmax on outS) of one integ_<size> folder.
# usage: integ_aie.sh <folder>
D=$(cd "$1" && pwd)
PFM=/mnt/tmp/workspace_2026_rc/base_pfm_ve2302/export/base_pfm_ve2302/base_pfm_ve2302.xpfm
log() { echo "[$(date +%T)] $*"; }
source /tools/Xilinx/Vitis/2024.2/settings64.sh >/dev/null
log "AIE compile started"
( cd $D && rm -rf build && mkdir build && cd build &&
  v++ -c --mode aie --target hw --config $D/aiecompiler.cfg --platform $PFM --work_dir ./Work $D/graph.cpp > compile.log 2>&1 )
[ -f $D/build/libadf.a ] || { log "AIE FAILED"; grep -E 'ERROR|error:' $D/build/compile.log | head -20; exit 1; }
log "AIE done; aiesim started"
cd $D && rm -rf aiesim_out && aiesimulator --pkg-dir=build/Work --input-dir=. --output-dir=aiesim_out > aiesim.log 2>&1
echo "aiesim rc=$?"; grep -oE 'Total Simulation time [0-9]+ ps, Wall clock time [0-9.]+ s' aiesim.log
python3 check_softmax.py
log "aiesim done"
