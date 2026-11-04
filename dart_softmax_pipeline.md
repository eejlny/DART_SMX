# DART → PL merge → softmax: streaming rows as soon as they are ready

Yes, softmax can start on a row as soon as that row exists, and a PL block in between
is the right idea. With DART's current output layout it's even simpler than a FIFO
that stores rows. Two details matter.

## 1. Rows finish 64 at a time, not one by one

Each DART tile works on a 64-row block (`BLOCK_M = 64`). Its output only leaves the
tile, as one 64×8 window, after the last K chunk (`last_k`), and all 32 tiles finish
at about the same time. In the last DART aiesim, tile 0 and tile 31 started outputting
about 20 ns apart.

So the first 64 rows are all complete together at about 69 µs, then the next 64 rows
about every 52 µs (measured: the valid windows arrive at ~68.8, 121.2, 173.7 and
226.1 µs). Softmax can start on row 0 as soon as the
first block arrives. It doesn't have to wait for the whole matrix.

## 2. The PL only has to interleave the 32 streams, not reorder rows

Each tile's 64×8 window is stored row by row
(`out_ptr = c_base + (m_t*NATIVE_M)*BLOCK_N + ...`), so every stream sends 8 values of
row 0, then 8 values of row 1, and so on. Rows come out in order if the PL block does
this:

```
for each row r:
    for tile t = 0..31:
        take the next 8 int16 values (2 beats of 64 bits) from stream t
        → append to the output stream
```

That produces whole 256-value rows, in order, on one stream:

```
AIE: DART 32 tiles ──32 PLIO──► PL: round-robin merge ──1 PLIO──► AIE: softmax (256-value rows) ──► out
```

- **No large buffer needed.** AXI-Stream pauses a sender that isn't being read, so the
  merger just pauses the streams it isn't reading yet. Small per-stream FIFOs of a few
  beats cover the slight difference in when tiles finish. A big FIFO only helps if you'd
  rather DART never wait on softmax.
- **Bandwidth is fine.** The merged stream needs about 128 KB per ~170 µs, under 1 GB/s.
  One 64-bit PLIO carries about 5 GB/s.
- **The int16 → bfloat16 conversion** can go in the merger or at the start of the
  softmax kernel.

## 3. Softmax speed against DART

For each 64-row block, softmax has to process 64 × 256 = 16,384 values before the next
block arrives about 52 µs later. At the measured speed (12.7 µs per 2048 values) one
core needs about **100 µs**, so it falls behind and DART ends up waiting on it.

Ways to keep up:

- **Use both free tiles:** send even rows to one softmax core and odd rows to the other
  (the merger alternates rows). That's about 50 µs per block, which is close.
- **Speed up the kernel:** merge its six passes over the data into about three, which
  should bring it well under 52 µs.
- Rows of 256 values mean each loop runs only 16 times, so fixed per-call overhead counts
  for more than in the 2048-value test. That needs measuring, not estimating.

**Fix DART's truncating `static_cast<int16>` in `matmult.cc` first**, or the softmax
input will be wrong (overflowing int32 sums wrap around instead of clamping).

## 4. Suggested next steps

1. Change the softmax kernel to 256-value rows (`BUFFSZ = 256`) with int16 input and a
   scale factor, and check it in aiesim against a Python reference.
2. Write a Python model of the merger that turns the existing DART aiesim outputs
   (`peC_0_*.txt`) into the merged row stream. Feed it into the softmax aiesim to check
   correctness and timing from start to finish without any PL yet.
3. Write the merger in HLS: 32 AXI-Stream inputs and 1 output, pipelined to process one
   64-bit word every cycle.
4. Move to two softmax cores and/or the faster kernel if step 2 shows softmax falling
   behind.

## 5. How much FIFO the PL needs

Measured from DART's aiesim output (`peC_0_0.txt`; all 32 tiles look the same):

- `K_CHUNK = 64`, so `K_ITERS = 4` (the comment in `kernels.h` saying 2 is stale) and
  each tile runs 16 times per matrix.
- **Every** call sends a 1 KB output window (64×8 int16 = 128 beats of 64 bits), so each
  tile sends 16 windows (16 KB). **Only every 4th window (`last_k`) holds real data**; the
  other 3 hold stale buffer contents. `scripts/check_output.py` already skips them.
- Output timing for block 0 (tile 0_0): windows start at 59.0, 61.3, 63.3 and **68.8 µs**
  (valid). Block 1 starts at 111.5 µs. So the 4 calls of a block take about 10 µs, then
  DART is idle for about 42 µs while the next 64×256 slice of A arrives over a single
  32-bit PLIO. DART is limited by loading A, not by compute.
- Each valid window arrives as a ~0.8 µs burst, from all 32 tiles at the same time:
  **32 KB of real rows in about 0.8 µs**, then nothing real for ~52 µs.

### How much slack the AIE already gives

DART's output windows are double-buffered in the AIE tile. After the valid window of
block *b* (68.8 µs), the next call (111.5 µs) writes the other buffer; the call after that
(~113.7 µs) needs the valid window's buffer back. So **the merger has ~44 µs to drain
each block** before DART stalls, even with no PL FIFO.

### Required FIFO size

| Softmax speed per 64-row block | FIFO in the PL |
|---|---|
| ≤ ~44 µs (merged-pass kernel, or 2 cores plus some tuning) | **None** beyond a few registers per stream. The AIE's own ping-pong buffer covers it. |
| ~50 µs (2 cores at today's speed) | **Small**: about 16 beats (128 B) per stream, roughly 4 KB in total, to hold the end of the block that softmax hasn't reached when the 44 µs runs out. |
| ~100 µs (1 core at today's speed) | No FIFO size fixes this in steady state. **32 KB** (one block) lets DART run one block ahead; **96–128 KB** lets DART finish a whole 256×256 matrix without waiting, while softmax runs on behind it. |
| Correct results only, speed doesn't matter | **None.** The merger reads round-robin and AXI-Stream back-pressure stalls the DART tiles it isn't reading. There is no deadlock: every tile can always finish its block without the others. |

### Where to put it

- **Per-stream FIFOs in front of the round-robin.** The 32 tiles burst at the same time,
  so the FIFO has to accept 32 writes in parallel; one shared buffer would need 32-way
  banking. A 128 × 64-bit FIFO (1 KB) is one 72-bit-wide BRAM36, or about 128 LUTs as
  LUTRAM; a 16-deep one is a few LUTs as SRL/LUTRAM.
- **Discard the 3 invalid windows per block before the FIFO.** Each stream gets a counter
  that drops windows 0–2 and keeps window 3 of every group of 4. Dropping happens at full
  stream rate and needs no storage. Because the invalid windows also occupy the AIE
  ping-pong buffers, they must be drained promptly or they eat into the 44 µs of slack.
- Better long-term fix: change DART so it only sends the `last_k` window. That cuts its
  output traffic by 4×, and the merger no longer needs the discard logic.

### Recommendation

**32 × 1 KB per-stream FIFOs (32 KB total), plus the discard logic.** This is far more
than the ~4 KB needed with two softmax cores, but it's cheap in the VE2302's PL, it
absorbs timing variation, and it still works if softmax runs slower than planned.
Getting softmax under ~44 µs per block (2 cores and/or the merged-pass kernel) matters
more than the FIFO size.

## 6. Larger matrices (C = A·B with A M×K, B K×N; softmax over rows of length N)

Everything above assumes 256×256×256. Each dimension affects the design differently.

### M (more rows): no change
More 64-row blocks, one after another. The FIFO sizing per block stays the same.

### N (longer rows): the main issue
With 32 tiles and `BLOCK_N = 8`, each tile owns N/256 column blocks per row block, and
`generate_stimulus_tiling.py` orders them row-block outer, column-block inner. Each tile's
stream then carries N/256 separate 64×8 windows per row block, one after another, and
row r needs 8 values from **every** one of them.

- **The FIFO becomes necessary for correctness, not just speed.** To build row 0, the
  merger needs the first row of the tile's last window while the earlier windows are still
  in front of it in the stream. Without enough buffering it deadlocks. Minimum per stream:
  (N/256 − 1) windows of 1 KB; in total about **one row block of C = 64 × N × 2 bytes**
  (N = 1024: ~96–128 KB; N = 4096: ~0.5 MB, which needs URAM).
- **Better: scale DART's `BLOCK_N` with N** (`BLOCK_N = N/32`), so each tile sends a
  single 64 × (N/32) window per row block. The merger then stays a simple round-robin
  (taking N/32 values per tile per row) and the FIFO sizing in section 5 still applies.
  Tile memory limits this: the output window (ping-pong) plus the int32 accumulator take
  about 64 × (N/32) × (2×2 + 4) bytes, so around N = 2048–4096 `BLOCK_M` has to drop below
  64 to fit in the 64 KB tile.
- **The softmax kernel holds a whole row** in two buffers of N bfloat16: 4 × N bytes
  (8 KB at N = 2048). That fits in a tile up to roughly N = 8K. Beyond that, keep the row
  in a memory tile or switch to a two-pass "online" softmax (running max and sum on the
  first pass, normalize on the second).
- Softmax work per row block grows with N, and so does DART's (more column blocks per
  tile), so their ratio doesn't change much with N.

### K (longer inner dimension): makes softmax easier to keep up
DART's time per row block grows with K (more MACs and more A to load); softmax's doesn't.
So larger K gives softmax more time per block and moves the design toward the
"no FIFO needed" row of section 5. On DART's side, the double-buffered A slice in the
memory tile is 2 × 64 × K × 2 bytes, so the current scheme fits up to about K = 2048 in a
512 KB memory tile.

### What to do
- Fix the target sizes (largest M, K, N) before sizing the PL FIFO.
- Prefer scaling `BLOCK_N` with N in DART so the merger and FIFO stay small, instead of
  building a reorder buffer the size of a row block.
- Re-measure DART's block period and the softmax time per block in aiesim at the target
  sizes; the 44 µs / 52 µs numbers above are for 256×256×256 only.

## 7. Merging DART's 32 outputs into one stream inside the AIE array

VE2302 AIE-ML array (from the compiled design): 17 columns × 2 compute rows = 34 tiles,
plus one row of 17 memory tiles (512 KB each, 6 input + 6 output DMA channels each).

### Option A: two-level memory-tile gather (recommended)
- Level 1: the 32 DART outputs go into 6 memory-tile buffers (≤ 6 inputs each, e.g.
  6+6+5+5+5+5). Each buffer's read side (tiling descriptor) emits its part of each row,
  row by row.
- Level 2: those 6 streams go into one memory-tile buffer of 64 × 256 int16 (32 KB,
  ping-pong 64 KB) whose read side emits whole 256-value rows in order → **one stream**.
- That stream can go to the PL FIFO and back, or **straight to the softmax kernel**: the
  ping-pong memory-tile buffer already acts as a one-block FIFO, so the PL round trip
  becomes optional.
- Costs: 7 of 17 memory tiles (DART already uses 1 for A), more DMA/routing, and the
  memory-tile tiling descriptors need verifying in simulation (as noted for DART's A).
- Limit: the level-2 buffer is 64 × N × 2 bytes per half → fits for N ≤ ~1024 with
  ping-pong (N = 2048 needs `BLOCK_M = 32` or single buffering).

### Option B: packet merge
- `pktmerge` combines the 32 outputs into one packet-switched stream to one PLIO.
- Packets arrive in arbitrary order with an ID header, so the PL needs a row-block
  assembly buffer (64 × N × 2 bytes, 32 KB at N = 256) addressed by ID, not a plain FIFO.
- Needs checking: the maximum pktmerge fan-in, and packet switching on buffer (window)
  outputs.

### Option C: cascade chain through the DART tiles
Each tile forwards its neighbours' data plus its own along the cascade. Possible, but it
spends DART compute cycles on data movement. Not recommended.

### Prerequisite for any option
**DART must stop sending the 3 invalid windows per block.** A plain PL merger can drop
them with a counter, but a memory-tile buffer or packet merge would store and forward
them as if they were real data.
