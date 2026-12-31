#!/usr/bin/env python3
# Copyright (c) 2026 Jose Nunez-Yanez
# SPDX-License-Identifier: Apache-2.0
"""End-to-end check: softmax over rows of DART's C (low 16 bits, scale 2^-SCALE_LOG2)
against the AIE output data/smax_out.txt (bfloat16 bits), plus output timing.
If data/c_out.txt exists (outC, the raw C stream), it must equal C's low 16 bits."""
import re
import sys
import numpy as np

out_dir = sys.argv[1] if len(sys.argv) > 1 else "aiesim_out"
SCALE_LOG2 = int(re.search(r"#define\s+SCALE_LOG2\s+(\d+)", open("config.h").read()).group(1))

c = np.load("data/reference_C.npy").astype(np.int64)
c16 = ((c + 32768) % 65536) - 32768                      # DART keeps the low 16 bits
x = c16.astype(np.float64) / 2.0 ** SCALE_LOG2
e = np.exp(x - x.max(axis=1, keepdims=True))
ref = e / e.sum(axis=1, keepdims=True)
M, N = ref.shape



def read_plio(path):
    """Values and timestamps (us) of an aiesim output PLIO file."""
    vals, times = [], []
    for line in open(path):
        s = line.strip()
        if not s:
            continue
        m = re.match(r"T (\d+) ps", s)
        if m:
            times.append(int(m.group(1)) / 1e6)
            continue
        if s[0] == "T" or "TLAST" in s:
            continue
        vals.extend(int(t) for t in s.split())
    return np.array(vals, dtype=np.int64), times


c_ok = True
try:
    cv, ct = read_plio(f"{out_dir}/data/c_out.txt")
except FileNotFoundError:
    cv = None
if cv is not None:
    c_ok = cv.size == c16.size and np.array_equal(cv, c16.ravel())
    nbad = np.count_nonzero(cv != c16.ravel()) if cv.size == c16.size else -1
    print(f"outC (raw C): {cv.size} values, mismatches {nbad}, "
          f"first {ct[0]:.2f} us, last {ct[-1]:.2f} us -> {'OK' if c_ok else 'BAD'}")

bits, times = read_plio(f"{out_dir}/data/smax_out.txt")
if bits.size != M * N:
    print(f"FAIL: expected {M * N} values, got {bits.size}")
    sys.exit(1)
out = ((bits & 0xFFFF).astype(np.uint32) << 16).view(np.float32).astype(np.float64).reshape(M, N)

abs_err = np.abs(out - ref)
big = ref > 1e-3
rel = abs_err[big] / ref[big]
sums = out.sum(axis=1)
print(f"softmax over {M} rows x {N}, input scale 2^-{SCALE_LOG2}")
print(f"max abs error          {abs_err.max():.3e}")
print(f"max rel error (p>1e-3) {rel.max():.3%}   mean {rel.mean():.3%}")
print(f"row sums               {sums.min():.5f} .. {sums.max():.5f}")
print(f"argmax matches         {(out.argmax(1) == ref.argmax(1)).mean():.1%}")
if times:
    print(f"softmax output: first {times[0]:.2f} us, last {times[-1]:.2f} us")
ok = c_ok and abs_err.max() < 0.05 and np.all(np.abs(sums - 1) < 0.02)
print("PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
