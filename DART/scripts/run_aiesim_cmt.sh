#!/bin/bash
# Profiled aiesim of one cmt_<size>_300 graph (C collected in memory tiles, one
# row-major outC stream) + C check of data/c_out.txt against data/reference_C.npy.
# usage: run_aiesim_cmt.sh <folder>
D=$(cd "$1/aie" && pwd)
cd $D && source /tools/Xilinx/Vitis/2024.2/settings64.sh
rm -rf aiesim_out
aiesimulator --pkg-dir=build/Work --input-dir=. --output-dir=aiesim_out --profile > aiesim.log 2>&1
echo "aiesim rc=$?"; grep -oE 'Total Simulation time [0-9]+ ps, Wall clock time [0-9.]+ s' aiesim.log
grep -E '^\s+[0-9]+\s+[0-9]+.*matmult_block|^\s+1\s+[0-9]+.*main _main' aiesim_out/profile_funct_1_0.txt | head -2 | awk '{print "calls",$1,"cycles_tot",$2,"min",$4,"avg",$5,"max",$6,"incl",$7,$NF}' | cut -c1-120
python3 - "$D" <<'PY'
import sys,re,numpy as np
d=sys.argv[1]; ref=np.load(d+'/data/reference_C.npy').astype(np.int64)
e=(((ref+32768)%65536)-32768).ravel()
t=open(f'{d}/aiesim_out/data/c_out.txt').read()
ts=[int(x) for x in re.findall(r'^T (\d+) ps',t,re.M)]
v=np.array([int(x) for l in t.splitlines() if l and l[0]!='T' for x in l.split()],dtype=np.int64)
bad=int((v!=e).sum()) if v.size==e.size else -1
print(f"C checked {v.size} (expected {e.size}), mismatches {bad}, first C beat {min(ts)/1e6:.2f} us, last C beat {max(ts)/1e6:.2f} us")
PY
