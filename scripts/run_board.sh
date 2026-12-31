#!/bin/sh
# Copyright (c) 2026 Jose Nunez-Yanez
# SPDX-License-Identifier: Apache-2.0
# Runs on the TE0950 (as root), next to softmax_linux.elf and aie_work/.
# usage: ./run_board.sh [runs]     default: 10
# Every run tests mode 0 (C to DDR) and mode 1 (softmax(C) to DDR), each in its own process:
# both modes in one process hang. Writes results.csv and full logs to run_<n>_mode<m>.log.
cd "$(dirname "$0")" || exit 1
runs=${1:-10}
[ "$(id -u)" = 0 ] || { echo "Run as root: the program uses /dev/mem and /dev/aie0"; exit 1; }
[ -e "${AIE_DEV:-/dev/aie0}" ] || { echo "/dev/aie0 not found: is the board booted with the BOOT.BIN of this design?"; exit 1; }
echo "run,c_ms,softmax_ms,a72_best_ms" > results.csv
i=1
while [ "$i" -le "$runs" ]; do
  for m in 0 1; do
    log=run_${i}_mode$m.log
    if ! ./softmax_linux.elf $m ./aie_work > "$log" 2>&1 || ! grep -q 'OVERALL: PASSED' "$log"; then
      tail -n 5 "$log"; echo "TEST FAILED in run $i, mode $m, see $log"; exit 1
    fi
  done
  c=$(sed -n 's/.*dma_hls completed after \([0-9.]*\) ms.*/\1/p' "run_${i}_mode0.log")
  s=$(sed -n 's/.*dma_hls completed after \([0-9.]*\) ms.*/\1/p' "run_${i}_mode1.log")
  sw=$(sed -n 's/.*SW  A72 NEON, 1 core, GEMM + softmax: *\([0-9.]*\) ms.*/\1/p' "run_${i}_mode1.log")
  echo "$i,$c,$s,$sw" >> results.csv
  echo "run $i: PASSED  C $c ms  softmax(C) $s ms  A72 $sw ms"
  i=$((i + 1))
done
summary() { # <column> <name>
  tail -n +2 results.csv | cut -d, -f"$1" | sort -n | awk -v name="$2" '
    { v[NR] = $1 }
    END { m = NR % 2 ? v[(NR + 1) / 2] : (v[NR / 2] + v[NR / 2 + 1]) / 2
          printf "%-22s median %.3f ms  min %.3f  max %.3f  (%d runs)\n", name, m, v[1], v[NR], NR }'
}
echo "ALL TESTS PASSED"
summary 2 "C (mode 0)"
summary 3 "softmax(C) (mode 1)"
summary 4 "A72 GEMM + softmax"
