# Softmax on AIE-ML (TE0950 / VE2302) — session notes

Last updated: 2026-10-26. Summary of the work and discussion so far, so it can be picked
up later. The detailed DART → softmax pipeline analysis is in
[`dart_softmax_pipeline.md`](dart_softmax_pipeline.md).

## 1. Origin

Copied from the AMD tutorial
`/mnt/tmp/Vitis-Tutorials/AI_Engine_Development/AIE-ML/Design_Tutorials/05-Softmax-Function`
(written for VEK280 / Vitis 2025.2).

- Single kernel (`aie-ml/src/softmax_kernel.cpp`) → **1 AIE-ML core**.
- 2048 bfloat16 values per run (`BUFFSZ=2048`), `NRUN=10`, 16-lane SIMD.
- Stream in / stream out over 64-bit PLIOs (`DIN`, `DOUT`).
- Two 4 KB work buffers (`wbufA`, `wbufB`) kept in the kernel's tile memory.
- Six sequential passes: read and find the max → subtract the max → `185·y + 16256`
  (bfloat16 exp shortcut) → convert to int16 and clamp to [0, 16256] → sum and invert →
  scale and write.

## 2. Changes made

- `aie-ml/Makefile`: targets the TE0950 platform instead of VEK280:
  `PLATFORM ?= /mnt/tmp/workspace_2026_rc/base_pfm_ve2302/export/base_pfm_ve2302/base_pfm_ve2302.xpfm`
- `aie-ml/check_aiesim.py`: Python port of `matlab/check_aiesim_aie_ml_bfloat16.m`
  (MATLAB is not installed). Run it from `aie-ml/`; it exits non-zero on a mismatch.
  Pass a different output file as the first argument if needed.

## 3. How to build and run

```bash
source /tools/Xilinx/2025.2/Vitis/settings64.sh
cd /mnt/tmp/claude_code/softmax_aie/aie-ml
make aiecom          # ~2 min; log in aiecom.log
make aiesim          # ~2.3 min wall time; log in aiesim.log
python3 check_aiesim.py
```

Expected critical warning: the platform was created with 2024.2 and is a PRE_SYNTH
platform, so 2025.2 reports it as unsupported. This is harmless for AIE compile and
aiesim, but may matter for a full `v++ -l` link.

## 4. Results (aiesim, TE0950 platform)

- Compile: 0 errors.
- aiesim: completed, `Sim result: 0`, 134.42 µs of simulated time.
- **All 10 test vectors match** `data/smax_output_ref.txt` (within 2 LSBs).
- Against the double-precision reference: each vector sums to 0.995–1.0015; the largest
  single-value error is about 0.046 (vector 6).
- **Speed: ~12.71 µs per 2048-value softmax** at steady state. PLIO throughput was about
  331 MB/s in and 354 MB/s out, so the kernel's compute is the limit, not the stream
  (a 64-bit PLIO at 625 MHz carries about 5 GB/s).

## 5. Known issues

- `softmax_kernel.cpp:20`: `float max_val = -2 ^ 127;` is XOR, so the starting value is
  **-127**, not a very large negative number. Wrong results if every input is below
  -127. Fix: `-std::numeric_limits<float>::infinity()` (or `-3.39e38f`). **Not fixed
  yet**; the tutorial's test vectors don't trigger it.
- DART `matmult.cc` (in `/mnt/tmp/workspace_2026_rc/dart_aie_component`):
  `static_cast<int16>(acc_ptr[...])` keeps only the low 16 bits of the int32 sum, so
  overflow wraps around instead of clamping. Use a shift-and-saturate conversion
  (`to_vector<int16>(shift)` with saturation) before feeding softmax. **Not fixed yet.**

## 6. Discussion: why only 1 core, and scaling options

The compiler never splits a kernel across cores; more cores means more kernels in the
graph. Softmax needs a global max and sum, so splitting one vector across cores needs a
partial max/sum exchange.

| Approach | What it gives you | Effort |
|---|---|---|
| N copies side by side, each on a different vector | ~N× throughput, same time per vector | Low |
| Split one vector across N cores: each core finds its local max mₖ and sum sₖ; combine M = max mₖ, S = Σ sₖ·e^(mₖ−M); each core scales its slice by e^(mₖ−M)/S | Lower time per vector | Medium |
| One stage per core | More throughput across vectors, not lower time per vector | Medium, limited gain |

Merging the six passes in the single kernel is the first optimization to make.

## 7. Discussion: DART (32 cores) + softmax (rest of the 34 VE2302 tiles)

DART = `/mnt/tmp/workspace_2026_rc/dart_aie_component`: an int16 256×256×256 matmul
on a 1×32 grid. Each tile owns 8 columns (`BLOCK_N=8`) and processes 4 blocks of 64 rows
(`BLOCK_M=64`), with `K_ITERS=4` (`K_CHUNK=64`; the comment in `kernels.h` saying 2 is stale). In its last aiesim, the full run took ~227 µs, and
output appeared between ~59 µs and ~227 µs.

Softmax is over **rows** of C (256 values per row).

Conclusions (details in `dart_softmax_pipeline.md`):

- 32 + 1 tiles fits, but a single softmax core taking all of C would need ~400 µs per
  matrix (estimate), against ~227 µs for DART.
- Rows become complete **in blocks of 64**, about every 52 µs (measured from the valid
  output windows at ~68.8, 121.2, 173.7 and 226.1 µs).
- **PL round-robin merge:** take 8 int16 values (2 beats of 64 bits) from each of the 32
  streams in turn → whole 256-value rows, in order, on one stream. Only small per-stream
  FIFOs are needed (AXI-Stream lets the merger pause the other streams). The bandwidth
  needed is under 1 GB/s.
- Per block, softmax needs ~100 µs on one core against ~52 µs for DART → use both free
  tiles (even and odd rows) and/or the faster merged-pass kernel.
- Alternative design: re-partition DART so each tile owns whole rows and does the softmax
  in its `last_k` epilogue. This gives 32 parallel softmax units with no gather, but every
  tile then needs all of B (128 KB, more than a tile's 64 KB), so B has to be streamed
  through a memory tile in K chunks.

## 7b. PL FIFO sizing (details in `dart_softmax_pipeline.md`, section 5)

- Each DART tile sends one 1 KB window (64×8 int16 = 128 beats of 64 bits) per kernel
  call, which is 4 calls per block. **Only the 4th window (`last_k`) holds real data**; the
  merger must throw away the other 3, or DART should be changed to stop sending them.
- The 4 calls of a block take ~10 µs, then DART waits ~42 µs for the next A slice (it's
  limited by loading A). Valid windows: a ~0.8 µs burst from all 32 tiles (32 KB).
- The AIE output ping-pong already gives **~44 µs to drain each block** with no PL FIFO.
- FIFO needed: none if softmax takes ≤ ~44 µs per block; ~4 KB if ~50 µs (2 cores today);
  for 1 core (~100 µs) no size fixes steady state (32 KB = one block of run-ahead,
  96–128 KB = a whole matrix).
- Recommended: 32 per-stream FIFOs of 128 × 64-bit (32 KB in total), plus the discard logic.

## 7c. Larger matrices (DART may need more than 256×256; details in section 6 of `dart_softmax_pipeline.md`)

- M: no change. K: larger K helps softmax keep up; DART's memory-tile A buffer limits K
  to ~2048.
- N (row length) is the main issue: with `BLOCK_N = 8` each tile sends N/256 windows per
  row block, and the merger then **needs** about 64 × N × 2 bytes of reorder buffering or
  it deadlocks. Preferred fix: `BLOCK_N = N/32` in DART (one window per tile per row
  block); tile memory then forces `BLOCK_M` below 64 around N = 2048–4096.
- The softmax row buffer is 4 × N bytes, which fits a tile up to ~N = 8K; beyond that use a
  memory tile or two-pass online softmax.
- **Open question: target sizes (max M, K, N).**

## 7d. Merging DART's outputs into one stream inside the AIE (section 7 of `dart_softmax_pipeline.md`)

- VE2302: 17 columns × 2 rows = 34 tiles, 17 memory tiles (512 KB, 6 in/6 out DMA each).
- Recommended: two-level memory-tile gather (32 → 6 buffers → 1 buffer of 64 × N int16)
  → one row-ordered stream, straight to softmax or via the PL. The memory tile acts as the
  FIFO. Fits N ≤ ~1024.
- Alternative: pktmerge to one PLIO plus a PL reassembly buffer by packet ID.
- Prerequisite: DART must only send the `last_k` window.

## 7e. The merger already exists in DART's PL kernel

`/mnt/tmp/dart/dma_hls.cpp` (HLS component `dart_hls_component`, 200 MHz) already does
the merge:
- `read_C_port()` × 32: one reader per AIE stream, drops the 3 invalid windows per block,
  and writes the valid beats into `cfifo[pc]` (depth `C_FIFO_DEPTH` = 128 × 64-bit = 1 KB,
  32 KB in total; the same sizing as section 7b).
- `write_C_fifos()`: reads the 32 FIFOs in row order (`pc = (i / 2) % 32`, 2 words = 8 int16
  per tile per row) and writes them to DDR (`matC`).

SGRACE's `writec()` (`/mnt/tmp/claude_code/bambu/sgrace_bambu/gcn_pre.cpp:432`) uses the
same pattern: for each row it reads `write_fifo[0..15]` in turn, dequantizes
(`deq_factor`, optional ReLU), and writes one stream `CS`.

**To feed softmax:** give `write_C_fifos()` an AXI-Stream output (like SGRACE's `CS`)
connected to a softmax PLIO, instead of or as well as `matC`; the int16 → bfloat16 scaling
can go there too.

## 8. Agreed plan: DART → dma_hls → stream → softmax AIE

Modify `dma_hls` so `write_C_fifos()` also writes the row-ordered C to a new AXI-Stream
output, which goes back into the AIE array as the softmax input.

```
dma_hls ──A,B──► DART (32 tiles) ──32 C streams──► dma_hls: read_C_port ×32 → cfifo (32 KB)
                                                    write_C_fifos → strmOut_to_SMX (+ matC)
softmax AIE (1–2 tiles) ◄──────────────────────────────────┘
        └──► strmInp_from_SMX → dma_hls → DDR
```

Changes:
1. `dma_hls.cpp`: add `strmOut_to_SMX` (64-bit AXI-Stream) written in `write_C_fifos()`;
   add `strmInp_from_SMX` read by its **own** DATAFLOW process that writes the softmax
   result to DDR. It must run alongside the others, not after them, or the design
   deadlocks.
2. int16 → bfloat16 scaling: preferably in the softmax AIE kernel (vectorized, keeps the
   PL simple); the PL is the alternative (as SGRACE does with `deq_factor`).
3. AIE graph: add the softmax kernel to the same graph as DART, with `BUFFSZ = GLOBAL_N`,
   one run per row (GLOBAL_M rows), and PLIOs `inSMX` / `outSMX`. Rows are counted, so no
   TLAST is needed.
4. Link config: `stream_connect=dma_hls_1.strmOut_to_SMX:ai_engine_0.inSMX` and
   `stream_connect=ai_engine_0.outSMX:dma_hls_1.strmInp_from_SMX`.
5. Testing: aiesim can't loop back through the PL, so test the softmax AIE part with an
   input file built from DART's aiesim output (Python model of the merge), then test the
   full system in hw_emu.

## 8b. Does a 512×512×512 DART make softmax relatively faster? (estimate, not measured)

`dart_aie_component_512`: `BLOCK_N = 16` (= N/32, one window per tile per row block, so
the merger is simple: 4 words per tile per row), `K_CHUNK = 32` → `K_ITERS = 16` (15 of 16
output windows are invalid), 8 row blocks. No aiesim output exists for it yet.

- At 256³, DART's block time is set by loading A (64 × K int16 per row block over one
  32-bit PLIO at ~0.8 GB/s: ~42 µs), not by compute (~10 µs).
- Per 64-row block: A load ∝ K, softmax work ∝ N, DART compute ∝ K·N.
- 512³ while still limited by loading A: A load ~84 µs, softmax (1 tile, today's kernel)
  ~200 µs → ratio about the same as at 256 (~1.9–2.4×). **No gain.**
- Softmax only gains (2×) once DART is limited by compute instead: e.g. a 64-bit or
  several A PLIOs, or a faster PL clock for the A stream.
- To confirm: run aiesim on DART 512 and measure the block period.

## 8c. Option: fixed-point int16 softmax (not built)

- Input int16 straight from DART (no bfloat16 conversion). Max and subtract are exact in
  integers; the sum goes into an int32 accumulator; one scalar reciprocal per row; scale
  and shift → Q15 output (0..1).
- exp in fixed point: `aie::linear_approx<int16, aie::lut<4, ...>>` (piecewise-linear LUT,
  present for AIE-ML in the 2025.2 `aie_api/detail/aie2/linear_approx.hpp`), or
  2^i·2^f = shift by the integer part plus a polynomial for the fractional part.
- DART's quantization scale s must be folded in: exp(s·(x − max)) → constant
  s·log2(e), set at compile time or as an RTP.
- Pros: 32 int16 lanes vs 16 for bfloat16 here (potentially ~2× faster), no conversion,
  exp can be more accurate than today's bfloat16 shortcut (up to ~4% error).
- Cons: Q15 output has a fixed step of 3e-5 (probabilities below that become 0; ~1%
  resolution around 1/N for N = 256–512), and more scaling/shift choices to get right.

## 8d. Preferred long-term design: keep C in memory tiles, softmax reads from there

- DART's memory-tile A buffer works in Vitis 2025.2: `scripts/check_output.py` passes
  ("PASS: all 32 peC files ... matched the golden 256x256 result").
- Path: 32 DART outputs → ~6 memory-tile buffers (≤ 6 input DMA channels each) → 1
  memory-tile buffer of 64 × N (ping-pong; 32 KB at N = 256, 64 KB at N = 512) → whole rows
  in order → softmax tile (max 2 DMA inputs). ~7 of 17 memory tiles, plus 1 for A.
- Gains: no C/softmax PLIOs (−34), `dma_hls` only feeds A/B and collects results, the
  memory tile acts as the FIFO, and the **whole chain can be tested in aiesim**.
- **Required:** DART must only send the `last_k` window (e.g. an async output buffer with
  acquire/release on `last_k`, or a restructured K loop). A memory tile would store the
  invalid windows as data.
- Optional: a spare memory-tile output channel → PLIO if C is still needed in DDR.
- Order: (1) softmax row kernel in aiesim, (2) DART valid-window-only output,
  (3) small 4-producer memory-tile collect test, (4) the full graph in aiesim. The PL
  `dma_hls` route (section 8) stays as the fallback.

## 8e. CORRECTION: the current DART is the kopt version (supersedes timing in 7, 7b, 8b)

Sections 7–8b used the older `/mnt/tmp/workspace_2026_rc/dart_aie_component`. The current
DART is **kopt**: `/mnt/tmp/dart/hls_2025_2/kopt_{256,512,1024}_300` (script
`kopt_aie.sh`, aiesim via `run_aiesim.sh`; aiesim was built with Vitis 2024.2 settings).

- `matC` is an `output_async_buffer`, acquired/released only on `last_k`: **one valid
  window per tile per block, no invalid windows**. Prerequisite in 8d is already met.
- `BLOCK_N = N/32` at every size (8 / 16 / 32), so one window per tile per row block.
- C is still the low 16 bits of the int32 sum (`low16()`, the same as the old `static_cast`).
- All three sizes match the reference (0 mismatches).

Measured row-block period (tile 0_0 output, 64 rows per block):

| Size | Block period | Whole C done | Softmax estimate per block (1 tile, today's bf16 kernel, 6.2 ns/value) | Softmax ÷ DART |
|---|---|---|---|---|
| 256³ | ~8.2 µs | 45.7 µs | ~100 µs | ~12× |
| 512³ | ~20.7 µs | 187 µs | ~200 µs | ~10× |
| 1024³ | ~112 µs | 1833 µs | ~400 µs | ~3.6× |

- DART kopt is now limited by compute, so the user's point holds: larger sizes help
  softmax keep up (block time grows ~K·N, softmax ~N).
- Even with int16 (~2×) plus merged passes (~2×), 1 tile is ~3× too slow at 256 and ~2.5×
  at 512; it could roughly keep up at 1024.
- At 256/512 the chain would be limited by softmax unless more tiles go to softmax (e.g.
  fewer DART tiles), or softmax time is overlapped with other work.
- The ~44 µs slack figure in 7b no longer applies; the FIFO/memory-tile sizing (one block)
  is still right: 32 KB / 64 KB / 128 KB for 256 / 512 / 1024.

## 8f. Optimized row softmax (`rows/`, standalone, N = 256, aiesim, AIE clock 1 GHz)

`rows/src/softmax_rows.cpp`: int16 input (DART C, scale 2^-SCALE_LOG2), bfloat16 output.
Integer exp estimate written directly as bfloat16 bits (32 lanes), sum on the fly; phases
run over all rows of a call so reduction latencies overlap; 1/sum as a bfloat16 vector
(bit-trick guess + 2 Newton steps) instead of scalar float division (`float32_div` cost
~270 cycles/row). `make all ROW_N=… ROWS_PER_CALL=…`, check with `softmax_ref.py`.

| Version | cycles/row | µs per 64-row block |
|---|---|---|
| first (3 passes, stream I/O style per row) | 419 | 26.8 |
| phases over rows, but float division | 455 (incl. div) | 29.1 |
| vector reciprocal, 4 rows/call | 154 | 9.8 |
| vector reciprocal, 8 rows/call | 141 | 9.0 |

Accuracy (vector reciprocal): max rel error 5.45% (p > 1e-3), row sums 0.994–1.006,
argmax 100%. User judged this performance sufficient (512/1024 have more DART time).

## 8g. Integrated DART + softmax via memory tiles (`integ_256/`) — WORKS in aiesim

Based on kopt_256_300 (Vitis 2024.2, as kopt). Changes in `graph.h`:
- 32 C outputs → 6 group shared_buffers (6+6+5+5+5+5 inputs, 64 × group width) → one
  `c_all` shared_buffer (64 × 256, ping-pong, 6 inputs) → softmax, `ROWS_PER_CALL` rows
  per call → `outS` PLIO. `repetition_count(...) = BLOCKS_PER_PE` on the shared buffers
  (needed because DART's C is async: 4 fills per run, not 16).
- A single 32-input shared_buffer passes rate checks but the placer fails.
- Resources: 33/34 compute tiles (softmax at CR(4,1)), 8/17 memory tiles, 34 PLIOs.
  Compile ~35 min (placer ~30 min, same as kopt).
- Result: PASS (max abs error 0.0063, row sums 0.9943–1.0081, argmax 100%).
- Timing: softmax output 25.4 → 80.0 µs (DART alone finishes C at 45.7 µs). Limited by the
  64-bit `outS` PLIO at 300 MHz: 13.65 µs per block.
- `integ_256_v2/`: `outS` 128-bit and ROWS_PER_CALL = 8 → PASS (same accuracy), softmax
  output 26.4 → 63.5 µs, **~9.1 µs per 64-row block** (now limited by the softmax kernel,
  141 cycles/row; DART ~8.2 µs per block). Total 63.5 µs vs 80.0 µs for v1 and 45.7 µs for
  DART alone.
- Check: `python3 check_softmax.py aiesim_out` (softmax of low-16-bit reference_C).

## 9. Next steps (not started)

1. Change the softmax kernel to 256-value rows (`BUFFSZ=256`) with int16 input and a scale
   factor; also fix the `max_val` bug. Check it in aiesim against a Python reference.
2. Write a Python model of the merger that turns DART's aiesim outputs
   (`dart_aie_component/build/hw/aiesimulator_output/data/peC_0_*.txt`) into one merged
   row stream, then feed it into the softmax aiesim to check correctness and timing from
   start to finish.
3. Write the merger in HLS: 32 AXI-Stream inputs → 1 output, pipelined to process one
   64-bit word every cycle.
4. Move to two softmax cores and/or the merged-pass kernel if step 2 shows softmax
   falling behind.
5. Fix DART's int16 truncation.

## 8h. integ_256_v3: DART C or softmax to DDR, selected by `mode` (Oct 27 2026)
- AIE (`integ_256_v3/`): same as v2 plus a second read port on `c_all` that streams each
  64-row block row-major to a new 128-bit PLIO `outC` (35 PLIOs). aiesim (2024.2 build):
  outC = low 16 bits of reference C, 65536 values, 0 mismatches (24.3 -> 57.1 us);
  softmax PASS, same accuracy as v2, last value 66.3 us (v2: 63.5 us).
- PL (`integ_256_v3/pl/dma_hls.cpp`, Vitis HLS 2025.2): 32 C stream ports, read_C_port,
  cfifo and write_C_fifos removed. New ports strmInp_from_C / strmInp_from_S (128 bit),
  matC is ap_uint<128>*, new AXI-Lite scalar `mode` (0 = C, else softmax). read_out()
  drains both streams (the unselected one is discarded, otherwise the AIE stalls);
  write_out() bursts the selected one to matC. DDR layout unchanged (row-major 16 bit).
  csim (tb_dma_hls.cpp): PASS for mode 0 and 1. csynth 300 MHz: output path slack
  +0.24 ns, latency 8317 cycles (kopt 16462), LUT 64% (kopt 74%); the -0.22 ns in
  distribute_B is unchanged from kopt.
- Hardware build (`hw_256/`, script build_hw.sh, log build.out): link.cfg connects
  outC -> strmInp_from_C, outS -> strmInp_from_S; host app/main.cpp writes mode (0x1a8)
  and by default runs mode 0 then mode 1 (OUT_MODE=2; mm_graph.wait() + run(1) between,
  untested on DART), checking C exactly and softmax vs a float reference on the A72.
  v++ 2025.2 link at 300 MHz met timing directly (WNS +0.004 ns, 24 min), image
  hw_256/package/package/sd_card.img built Oct 27 2026. NOT yet run on the board.

## 8i. integ_512 / integ_1024 + hw_512 / hw_1024 (Oct 29 2026)
- Same structure as integ_256_v3. Per size, from /mnt/tmp/dart/hls_2025_2/cmt_<n>_300/aie:
  kernels.h, data/, scripts/ AND matmult.cc (it differs per size: 512 keeps the K loop
  pipelined, flattened it never finishes in chess; first 512 attempt used the 256 kernel
  and hung >75 min, old file kept as integ_512/matmult_from256.cc.bak).
  config.h: 512 ROW_N 512 / ROWS_PER_CALL 8; 1024 ROW_N 1024 / ROWS_PER_CALL 4.
  pl/ uses hls_gemm_config_<n>.h; csim PASS both modes. Script: ../integ_aie.sh <folder>.
- 1024 needed constraints: unconstrained the router failed (memory tiles with 5 north
  inputs, only 4 ports). integ_1024/cmt_1024_placement.aiecst = node constraints of the
  routed cmt_1024 (32 DART kernel tiles + PLIO shim channels, reserved_memory removed;
  the buffer entries pinned all broadcast A buffers into tile (5,0) and failed).
- Standalone softmax (rows_512, rows_1024, 128 rows): 235 / 483 cycles per row.
- aiesim (AIE 1 GHz):
  | n    | C (outC) first..last | softmax first..last | DART-only cmt last C | softmax err / argmax |
  | 256  | 24.3 .. 57.1 us      | 26.6 .. 66.3 us     | 56.9 us              | 6.3e-3 / 100%        |
  | 512  | 46.8 .. 208.1 us     | 50.9 .. 212.2 us    | 207.5 us             | 9.9e-3 / 100%        |
  | 1024 | 154.3 .. 1812.0 us   | 158.5 .. 1816.2 us  | 1836.7 us            | 1.3e-2 / 99.9%       |
  C exact at all sizes. At 512/1024 softmax per block is faster than DART, so it only
  adds the last block (~4 us); at 256 softmax is the slower stage.
- Hardware: hw_512 and hw_1024 (same link.cfg/app as hw_256, GEMM_SIZE in main.cpp, BSP
  aie_a2z_pfm_ve2302_<n>). Both met 300 MHz directly (WNS 0.000 ns). Images:
  hw_512/package/package/sd_card.img, hw_1024/package/package/sd_card.img.
  NOT yet run on the board (user runs them; ask before touching the board).

## 8j. PetaLinux images for the board (Oct 29 2026)
- The board (TE0950, ssh petalinux@10.100.4.147, see /mnt/tmp/claude_code/sgrace_versal_dart/BOARD.md)
  runs PetaLinux; the bare-metal sd_card.img images of 8h/8i are not used there.
- hw_<n>/app_linux/: Linux host (main.cpp from DART's cmt_<n>_300/app_linux + mode loop
  and softmax check of hw_<n>/app/main.cpp). Every mode resets the AIE partition and
  re-inits the graph (no wait()/run() reuse). OUT_MODE 2 = mode 0 then mode 1.
  Build output: build/softmax_linux.elf + build/aie_work/ (33 core ELFs).
- ../package_linux.sh <n>: host build + v++ 2025.2 --package defer_aie_run no_image from
  the existing hw_<n>/link/dart.xsa (no relink) + bootgen with cmt_<n>_300/linux_boot
  -> hw_<n>/package_linux/BOOT.BIN. Built for 256/512/1024. NOT yet on the board.
- Board use: copy BOOT.BIN + softmax_linux.elf + aie_work/ to ~/softmax<n>/, install BOOT.BIN
  on /run/media/mmcblk0p1, reboot, run as root. The board is shared: ask the user first.
- BOARD RESULTS (Oct 29 2026, PetaLinux, logs in board_runs/): all PASS, run as separate
  processes per mode (`sudo ./softmax_linux.elf 0` / `... 1`), 3 runs each, dma_hls start->done:
  | n    | mode 0 (C)      | mode 1 (softmax) | softmax max err / argmax | A72 NEON 1 core |
  | 256  | 0.065-0.066 ms  | 0.068-0.070 ms   | 3.1e-4 / 256 of 256      | 6.58 ms         |
  | 512  | 0.393-0.396 ms  | 0.398-0.400 ms   | 4.9e-5 / 512 of 512      | 57.8 ms         |
  | 1024 | 2.705-2.710 ms  | 2.713-2.715 ms   | 0 / 1024 of 1024 (*)     | 3092 ms         |
  (*) with the board test data (fill_matrices) the 1024 C rows are so spread that the
  softmax is one-hot: a weak softmax test at 1024; aiesim data (1.3e-2, 99.9%) is the real one.
  Mode 2 in one process hangs on the second run (second partition reset + init()); see
  the note in hw_<n>/app_linux/main.cpp. Old DART board numbers (/mnt/tmp/dart/summary.txt,
  older DART version): 0.077 / 0.43 / 3.52 ms.
  The board was restored to sgrace_dart (BOOT.BIN md5 a55b09ea...) afterwards.
- A72 NEON softmax (hw_<n>/app_linux/softmax_a72.h, Oct 29 2026): timed on g_Cref after the
  GEMM, checked against the scalar expf reference (tol 0.005; board: max err 1.0e-5 / 1.2e-5 / 0).
  Board best times: 0.852 / 3.40 / 13.55 ms (256/512/1024); GEMM 6.53 / 57.8 / 3089 ms.
  LaTeX table: board_runs/perf_table.tex (speedup of DART + softmax vs A72 GEMM + softmax:
  109x / 153x / 1143x). Logs: board_runs/softmax<n>_swsm.log. Board restored to sgrace_dart.
