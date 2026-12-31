#!/usr/bin/env python3
# Copyright (c) 2026 Jose Nunez-Yanez
# SPDX-License-Identifier: Apache-2.0
"""
Generate stimulus files for the zero-copy tile-contiguous matmult_block
kernel where Matrix A is tiled ON-CHIP by the Memory Tile DMA, and 
Matrix B is tiled host-side.

DATA LAYOUT:
  - A: Flat row-major BLOCK_M x GLOBAL_K slices (64 x 256 elements).
       No tiling is performed on the host; the Memory Tile DMA's 
       tiling_dimension and tile_traversal patterns organize it on-chip.
  - B: Still pre-tiled host-side as before (K_CHUNK x BLOCK_N blocks).
"""
import json
import numpy as np
from pathlib import Path

# Must match kernels.h exactly
GLOBAL_M = GLOBAL_K = GLOBAL_N = 1024
BLOCK_M  = 64
BLOCK_N  = 32
K_CHUNK  = 16
NATIVE_M = 4
NATIVE_K = 4
NATIVE_N = 8
PE_ROWS  = 1
PE_COLS  = 32

AIE_ROWS = GLOBAL_M // BLOCK_M   # 256/64 = 4
AIE_COLS = GLOBAL_N // BLOCK_N   # 256/8  = 32
K_ITERS  = GLOBAL_K // K_CHUNK   # 256/128 = 2

assert AIE_ROWS % PE_ROWS == 0 and AIE_COLS % PE_COLS == 0
assert BLOCK_M % NATIVE_M == 0
assert BLOCK_N % NATIVE_N == 0
assert K_CHUNK % NATIVE_K == 0

BLOCKS_PER_PE_ROW = AIE_ROWS // PE_ROWS   
BLOCKS_PER_PE_COL = AIE_COLS // PE_COLS   

PLIO_BITS_A      = 128  # 128-bit A PLIO (clast128 graph)
PLIO_BITS_B      = 64   # matrix B moves to a 64-bit PLIO
PLIO_BITS_C      = 64   

SAMPLE_BITS      = 16
SAMPLES_PER_LINE_A = PLIO_BITS_A // SAMPLE_BITS  # 2
SAMPLES_PER_LINE_B = PLIO_BITS_B // SAMPLE_BITS  # 4

OUT_DIR = Path(__file__).resolve().parent.parent / "data"
rng = np.random.default_rng(seed=42)

A = rng.integers(-8, 8, size=(GLOBAL_M, GLOBAL_K), dtype=np.int16)
B = rng.integers(-8, 8, size=(GLOBAL_K, GLOBAL_N), dtype=np.int16)
C_ref = A.astype(np.int32) @ B.astype(np.int32)

OUT_DIR.mkdir(exist_ok=True)


def write_flat(path, data, samples_per_line):
    """Write int16 array as PLIO text file: samples_per_line per line."""
    flat = np.asarray(data, dtype=np.int16).flatten()
    assert flat.size % samples_per_line == 0, (
        f"{path.name}: {flat.size} samples not divisible by "
        f"samples_per_line={samples_per_line}"
    )
    with open(path, "w") as f:
        for i in range(0, flat.size, samples_per_line):
            f.write(" ".join(str(int(v)) for v in flat[i:i+samples_per_line]))
            f.write("\n")


def tile_contig_B(b_slice):
    """K_CHUNK x BLOCK_N -> tile-contiguous: k_t OUTER, n_t INNER, each
    NATIVE_K x NATIVE_N tile stored row-major."""
    n_tiles = BLOCK_N // NATIVE_N
    k_tiles = K_CHUNK // NATIVE_K
    chunks = []
    for k_t in range(k_tiles):
        for n_t in range(n_tiles):
            tile = b_slice[k_t*NATIVE_K:(k_t+1)*NATIVE_K, n_t*NATIVE_N:(n_t+1)*NATIVE_N]
            chunks.append(tile.flatten(order='C'))  # row-major within tile
    return np.concatenate(chunks)


# --- Broadcast A: Flat row-major slices (Tiling is done on-chip!) ---
for pr in range(PE_ROWS):
    windows = []
    for dr in range(BLOCKS_PER_PE_ROW):
        r = pr * BLOCKS_PER_PE_ROW + dr
        # Extract the BLOCK_M x GLOBAL_K strip
        row_strip = A[r * BLOCK_M:(r + 1) * BLOCK_M, :]  # 64 x 256
        # Flatten directly in C-contiguous (row-major) order!
        windows.append(row_strip.flatten(order='C'))
    write_flat(OUT_DIR / f"peA_{pr}.txt", np.concatenate(windows), SAMPLES_PER_LINE_A)


# --- Broadcast B: One file per physical column, tile-contiguous slices ---
for pc in range(PE_COLS):
    windows = []
    for dr in range(BLOCKS_PER_PE_ROW):                   # dr doesn't affect B
        for dc in range(BLOCKS_PER_PE_COL):
            c = pc * BLOCKS_PER_PE_COL + dc
            col_strip = B[:, c * BLOCK_N:(c + 1) * BLOCK_N]  # GLOBAL_K x BLOCK_N
            for k in range(K_ITERS):
                b_slice = col_strip[k * K_CHUNK:(k + 1) * K_CHUNK, :]  # K_CHUNK x BLOCK_N
                windows.append(tile_contig_B(b_slice))
    write_flat(OUT_DIR / f"peB_{pc}.txt", np.concatenate(windows), SAMPLES_PER_LINE_B)


# --- Per-tile output block order (for check_output.py) ---
valid_block_order = {}
for pr in range(PE_ROWS):
    for pc in range(PE_COLS):
        order = []
        for dr in range(BLOCKS_PER_PE_ROW):
            for dc in range(BLOCKS_PER_PE_COL):
                r = pr * BLOCKS_PER_PE_ROW + dr
                c = pc * BLOCKS_PER_PE_COL + dc
                order.append((r, c))
        valid_block_order[f"{pr}_{pc}"] = order

np.save(OUT_DIR / "reference_C.npy", C_ref)

with open(OUT_DIR / "pe_block_order.json", "w") as f:
    json.dump({
        "GLOBAL_M": GLOBAL_M, "GLOBAL_N": GLOBAL_N,
        "BLOCK_M":  BLOCK_M,  "BLOCK_N":  BLOCK_N,
        "K_ITERS":  K_ITERS,
        "PE_ROWS":  PE_ROWS,  "PE_COLS":  PE_COLS,
        "BLOCKS_PER_PE_ROW": BLOCKS_PER_PE_ROW,
        "BLOCKS_PER_PE_COL": BLOCKS_PER_PE_COL,
        "block_order": {tag: order
                        for tag, order in valid_block_order.items()},
    }, f, indent=2)

with open(OUT_DIR / "pe_block_order.txt", "w") as f:
    for tag, order in valid_block_order.items():
        f.write(f"PE {tag}: {order}\n")

total_pes = PE_ROWS * PE_COLS
blocks_per_pe = BLOCKS_PER_PE_ROW * BLOCKS_PER_PE_COL
print(f"Wrote {PE_ROWS} peA_<pr>.txt (row-major) + {PE_COLS} peB_<pc>.txt (tiled) "
      f"+ reference + metadata to {OUT_DIR}")
print(f"PE_ROWS={PE_ROWS} PE_COLS={PE_COLS} -> {total_pes} tiles, "
      f"{blocks_per_pe} blocks/tile, {blocks_per_pe*K_ITERS} invocations/tile")
