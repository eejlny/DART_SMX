#!/usr/bin/env python3
# Copyright (c) 2026 Jose Nunez-Yanez
# SPDX-License-Identifier: Apache-2.0
"""Test vectors and checker for the row softmax.

  softmax_ref.py gen   ROW_N NROWS [SCALE_LOG2]   -> data/in.txt, data/ref.npy
  softmax_ref.py check ROW_N NROWS [aie output]   -> error report against data/ref.npy
"""
import sys
import numpy as np

def write_plio64_int16(path, vals):
    vals = np.asarray(vals, dtype=np.int16).reshape(-1, 4)
    with open(path, "w") as f:
        for row in vals:
            f.write(" ".join(str(int(v)) for v in row) + "\n")

def read_plio_int16(path):
    out = []
    for line in open(path):
        s = line.strip()
        if not s or s[0] == "T" or "TLAST" in s:
            continue
        out.extend(int(t) for t in s.split())
    return np.array(out, dtype=np.int64)

def gen(n, nrows, scale_log2=10):
    rng = np.random.default_rng(1)
    # attention-like scores: mostly spread out, some rows with one or a few dominant entries
    x = rng.normal(0, 3000, size=(nrows, n))
    for r in range(0, nrows, 4):
        x[r, rng.integers(n)] += 12000
    x[1::8] *= 0.1                                  # nearly uniform rows
    x = np.clip(np.round(x), -32768, 32767).astype(np.int16)
    write_plio64_int16("data/in.txt", x.ravel())
    real = x.astype(np.float64) / 2.0 ** scale_log2
    e = np.exp(real - real.max(axis=1, keepdims=True))
    np.save("data/ref.npy", e / e.sum(axis=1, keepdims=True))
    print(f"wrote data/in.txt: {nrows} rows x {n}, scale 2^-{scale_log2}")

def check(n, nrows, path="data/out_aie.txt"):
    ref = np.load("data/ref.npy")
    bits = read_plio_int16(path)
    if bits.size != n * nrows:
        print(f"FAIL: expected {n * nrows} values, got {bits.size}")
        return 1
    out = ((bits & 0xFFFF).astype(np.uint32) << 16).view(np.float32).astype(np.float64).reshape(nrows, n)
    abs_err = np.abs(out - ref)
    row_sum = out.sum(axis=1)
    big = ref > 1e-3
    rel = abs_err[big] / ref[big]
    print(f"rows {nrows} x {n}")
    print(f"max abs error        {abs_err.max():.3e}")
    print(f"max rel error (p>1e-3) {rel.max():.3%}   mean {rel.mean():.3%}")
    print(f"row sums             {row_sum.min():.5f} .. {row_sum.max():.5f}")
    print(f"argmax matches       {(out.argmax(1) == ref.argmax(1)).mean():.1%}")
    ok = abs_err.max() < 0.05 and np.all(np.abs(row_sum - 1) < 0.02)
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1

if __name__ == "__main__":
    mode, n, nrows = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    if mode == "gen":
        gen(n, nrows, int(sys.argv[4]) if len(sys.argv) > 4 else 10)
    else:
        sys.exit(check(n, nrows, *sys.argv[4:]))
