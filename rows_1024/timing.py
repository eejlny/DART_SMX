#!/usr/bin/env python3
# Copyright (c) 2026 Jose Nunez-Yanez
# SPDX-License-Identifier: Apache-2.0
"""Kernel cycles (from aiesim --profile) and output rate (from PLIO timestamps)."""
import glob
import re
import sys

row_n, rows_per_call = int(sys.argv[1]), int(sys.argv[2])

for f in sorted(glob.glob("aiesimulator_output/profile_funct_*.txt")):
    for line in list(dict.fromkeys(open(f))):
        v = line.split()
        if "softmax_rows" in line and v[0].isdigit():
            calls = int(v[0])
            avg = int(v[6]) / calls          # inclusive: kernel plus the functions it calls
            print(f"kernel: {calls} calls, avg {avg:.0f} cycles/call = {avg / rows_per_call:.0f} cycles/row "
                  f"= {avg / rows_per_call / row_n:.2f} cycles/value  ({f.split('/')[-1]})")
            print(f"        64-row block: {64 * avg / rows_per_call:.0f} cycles")

t = []
for line in open("aiesimulator_output/data/out_aie.txt"):
    m = re.match(r"T (\d+(?:\.\d+)?) (ps|ns|us)", line)
    if m:
        t.append(float(m.group(1)) * {"ps": 1e-6, "ns": 1e-3, "us": 1.0}[m.group(2)])
if t:
    beats_per_row = row_n // 4
    rows = len(t) // beats_per_row
    # skip the first call (pipeline fill), measure the rest
    first = t[beats_per_row * rows_per_call]
    n = rows - rows_per_call
    print(f"output: first value {t[0]:.2f} us, last {t[-1]:.2f} us; "
          f"steady {(t[-1] - first) / n:.3f} us/row = {64 * (t[-1] - first) / n:.2f} us per 64-row block")
