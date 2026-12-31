#!/usr/bin/env python3
# Copyright (c) 2026 Jose Nunez-Yanez
# SPDX-License-Identifier: Apache-2.0
"""Draws the AIE-ML array floorplan of this build from the mapping report
(build/Work/reports/graph_mapping_analysis_report.txt) to floorplan.svg."""
import re
from collections import defaultdict

rpt = open("build/Work/reports/graph_mapping_analysis_report.txt").read()
COLS = 17
core = {}                                        # (col, row) -> variable name
for m in re.finditer(r"^i\d+:(\w+)\s+CR\((\d+),(\d+)\)\s+\S+\s+\S+\s+(\S+)", rpt, re.M):
    core[(int(m.group(2)), int(m.group(3)))] = m.group(4)
plio = defaultdict(list)                         # shim column -> PLIO names
for m in re.finditer(r"^i\d+:PLIO\s+IO\((\d+)\)\s+(\S+)", rpt, re.M):
    plio[int(m.group(1))].append(m.group(2).replace("[", "").replace("]", ""))
mt = defaultdict(set)                            # memory tile column -> shared buffers
for m in re.finditer(r"MT\((\d+),0\):\d.*?\b(c_grp\[\d\]|c_all|matA_buf\[0\])", rpt):
    mt[int(m.group(1))].add(m.group(2).replace("[", "").replace("]", ""))

def grp(pc):                                     # C collect group of DART column pc (graph.h)
    return pc // 6 if pc < 12 else 2 + (pc - 12) // 5
GC = ["#7aa6d6", "#f5b06a", "#8cc47f", "#ee8a8c", "#c6a3c9", "#c2a38a"]
SM, MA, FREE = "#ffd84d", "#a8d8e8", "#f2f2f2"

W, Hh, X0, Y0 = 92, 74, 110, 60
out = []
def box(col, r, fc, lines, fs=12, dash=False):
    x, y = X0 + col * W, Y0 + (3 - r) * (Hh + 8)
    out.append(f'<rect x="{x}" y="{y}" width="{W-6}" height="{Hh}" rx="5" fill="{fc}" '
               f'stroke="{"#bbb" if dash else "#333"}" stroke-width="1.2"/>')
    n = len(lines)
    for i, t in enumerate(lines):
        ty = y + Hh / 2 + (i - (n - 1) / 2) * (fs + 2) + fs / 3
        out.append(f'<text x="{x + (W-6)/2}" y="{ty}" font-size="{fs}" text-anchor="middle">{t}</text>')

for c in range(COLS):
    for row in (0, 1):                           # compute rows (row 1 on top)
        lab = core.get((c, row))
        if lab is None:
            box(c, row + 2, FREE, ["free"], dash=True)
        elif lab == "smax":
            box(c, row + 2, SM, ["softmax", "smax"], 13)
        else:
            pc = int(re.search(r"\[(\d+)\]$", lab).group(1))
            box(c, row + 2, GC[grp(pc)], [f"DART mm{pc}", f"→ c_grp{grp(pc)}"])
    b = sorted(mt.get(c, []))
    fc = SM if "c_all" in b else GC[int(next(x for x in b if x.startswith("c_grp"))[5])] \
        if any(x.startswith("c_grp") for x in b) else (MA if b else FREE)
    box(c, 1, fc, b or ["-"], dash=not b)
    p = sorted(plio.get(c, []))
    box(c, 0, "#dedede" if p else FREE, p or ["-"], fs=10 if len(p) < 5 else 9, dash=not p)
    out.append(f'<text x="{X0 + c*W + (W-6)/2}" y="{Y0 - 10}" font-size="13" text-anchor="middle">col {c}</text>')

for r, (a, bb) in ((3, ("compute", "row 1")), (2, ("compute", "row 0")), (1, ("memory", "tiles")), (0, ("shim", "PLIOs"))):
    y = Y0 + (3 - r) * (Hh + 8) + Hh / 2
    out.append(f'<text x="{X0-12}" y="{y-3}" font-size="14" text-anchor="end">{a}</text>')
    out.append(f'<text x="{X0-12}" y="{y+14}" font-size="14" text-anchor="end">{bb}</text>')

nplio = sum(map(len, plio.values()))
title = (f"integ_256_v3 on VE2302: {len(core)}/34 compute tiles, {len(mt)}/17 memory tiles, {nplio} PLIOs. "
         "Colour = C collect group (c_grp0..5 → c_all → softmax); yellow = softmax path; blue = A buffer")
Wt, Ht = X0 + COLS * W + 20, Y0 + 4 * (Hh + 8) + 20
svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{Wt}" height="{Ht}" font-family="sans-serif">'
       f'<rect width="100%" height="100%" fill="white"/>'
       f'<text x="{X0}" y="24" font-size="15" font-weight="bold">{title}</text>' + "".join(out) + "</svg>")
open("floorplan.svg", "w").write(svg)
print("floorplan.svg:", len(core), "cores;", {k: sorted(v) for k, v in sorted(mt.items())})
