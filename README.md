# DART-SMX

**DART-SMX** fuses a matrix multiplication (GEMM) with a row-wise softmax on AMD Versal AI Edge
devices. It runs on the AI Engine-ML (AIE-ML) array of the VE2302 and has been tested on the Trenz
TE0950 board. It builds on [DART](https://github.com/eejlny/DART), which computes the GEMM.

A GEMM followed by a row softmax appears in classifiers, attention layers, mixture-of-experts
routers and graph neural networks. The softmax is usually left to the host CPU or to programmable
logic (PL). DART-SMX computes it inside the AIE-ML array, on one extra tile, while the GEMM works
on the next block of rows. This hides almost all of the softmax time.

- `C = A B` with int16 matrices of 256, 512 and 1024, then `softmax(C)` over each row in bfloat16
- 33 of the 34 AIE-ML tiles (32 GEMM, 1 softmax), 7 or 8 Memory Tiles and no DSP slices
- A run-time register selects the output: C or softmax(C), with the same bitstream
- Writing softmax(C) instead of C adds 3.0%, 1.3% and 0.3% to the run time at 256, 512 and 1024
- 84x, 114x and 137x faster than NEON code for both steps on one Cortex-A72 core of the same board

This repository has the full source and the scripts to build and test DART-SMX. The board platform
and the Linux boot files come from the DART repository. The design and its evaluation are
described in the [paper](#paper).

## How it works

```
A (row-major) --> matA_buf --+--> 32 GEMM tiles --> c_grp[0..5] --> c_all --+--> softmax tile --> outS --+
                             |       (DART)            (Memory Tiles)       |                            |
B (32 PLIOs) ----------------+                                              +------------------> outC ---+--> dma_hls --> DDR
```

- **GEMM**: the 32 DART tiles compute C in blocks of 64 rows. Each tile holds only N/32 columns of
  each row, but the softmax needs complete rows.
- **Gather**: two levels of Memory Tile buffers put the 32 slices together. Six group buffers
  (`c_grp`) feed one row-ordered block buffer (`c_all`). It is double-buffered, so the softmax
  reads one block while the GEMM writes the next.
- **Softmax**: one tile reads C as fixed-point numbers `C * 2^-8`. It computes the exponential as
  an integer estimate of the bfloat16 bits and normalizes with a vector reciprocal instead of a
  division. It processes 8 rows per call (4 at N = 1024) to hide the pipeline latency.
- **PL**: `dma_hls` (HLS, 300 MHz) reads A and B from DDR and receives both C and softmax(C). It
  writes the one selected by its `mode` register (0 = C, 1 = softmax) and discards the other.

C keeps the low 16 bits of each int32 sum and does not saturate, so choose the range of A and B so
that the sums fit in int16.

## Quick start

```bash
git clone https://github.com/eejlny/DART_SMX && cd DART_SMX
cp settings.sh.example settings.sh      # then edit the paths
make platform                           # clones DART to ../DART and unpacks the TE0950 platform
make check-env                          # shows what is missing

make csim   SIZE=256                    # test the PL data mover (C simulation)
make aiesim SIZE=256                    # test the AIE graph (compile, simulate, check C and softmax)
```

To test on the board, see [below](#test-on-the-te0950-board). `SIZE` is 256 (default), 512 or
1024. Start with 256: its AIE compilation takes about 35 minutes, and the larger sizes simulate for
longer. `make` lists all targets.

## Requirements

| What | Needed for |
|---|---|
| Linux build machine, Bash, GNU make, git, Python 3 with numpy | everything |
| Vitis and Vivado 2024.2 | everything: AIE compiler and simulator, HLS, link, boot image, Arm compilers |
| [DART](https://github.com/eejlny/DART) checkout (`make platform`) | TE0950 platform and Linux boot files: everything except `csim` |
| TE0950 with an SD card that boots Linux from AMD's Versal common image 2024.1 (PetaLinux, with the AI Engine driver) | board test |

If you already have DART, set `DART_DIR` in `settings.sh`. The Linux image is not included:
the common image is a download from AMD. [GFADES_TRAINING/versal_test](https://github.com/eejlny/GFADES_TRAINING/tree/main/versal_test)
describes how the SD card was first made.

## Test without a board

| Command | What it tests | Pass |
|---|---|---|
| `make csim SIZE=<n>` | `dma_hls` sends A and B, writes the selected output and drains the other, in both modes | `TEST PASSED` |
| `make aiesim SIZE=<n>` | the AIE graph: every element of C, and softmax(C) against a double-precision reference | `TEST PASSED` |
| `make softmax SIZE=<n>` | the softmax kernel alone on one tile, with its cycles per row | `PASS` |

All return a non-zero exit code on failure. The softmax passes if the absolute error is below 0.05
and every row sums to 1 within 0.02. Expected `aiesim` results:

| Size | C, first to last (µs) | softmax(C), first to last (µs) | Max. abs. error | Same top class |
|---|---|---|---|---|
| 256  | 24.3 to 57.1 | 26.6 to 66.3 | 6.3e-3 | 100% |
| 512  | 46.8 to 208.1 | 50.9 to 212.2 | 9.9e-3 | 100% |
| 1024 | 154.3 to 1812.0 | 158.5 to 1816.2 | 1.3e-2 | 99.9% |

The softmax kernel alone takes 141, 235 and 483 cycles per row.

## Test on the TE0950 board

1. **Build** the boot image and the test program:
   ```bash
   make all SIZE=256
   ```
   This creates `hw_256/package_linux/BOOT.BIN` and `hw_256/app_linux/build/softmax_linux.elf`.
   If the link misses timing at 300 MHz, a post-route optimization runs automatically.

2. **Boot** the board with the new image. On the boot partition of the PetaLinux SD card, back up
   the existing `BOOT.BIN`, copy the new one in its place, and boot. `BOOT.BIN` holds the PL
   design, the AIE configuration and a device tree that reserves 32 MB at 0x7a000000 for the
   matrices. The root file system is expected in the second partition (`/dev/mmcblk0p2`).

3. **Copy and run** the test over ssh:
   ```bash
   make deploy SIZE=256 BOARD=root@<board ip>
   make run    SIZE=256 BOARD=root@<board ip> RUNS=10
   ```
   Without a network, copy `softmax_linux.elf`, `aie_work/` and `scripts/run_board.sh` into one
   folder on the board and run `sh run_board.sh 10` there as root.

Each run tests both modes. C must match a Cortex-A72 NEON reference exactly, and softmax(C) is
checked against a floating-point reference. The script stops at the first failure; otherwise it
prints the median, minimum and maximum and writes `results.csv`:

```
run 1: PASSED  C <ms> ms  softmax(C) <ms> ms  A72 <ms> ms
...
ALL TESTS PASSED
C (mode 0)             median <ms> ms  min <ms>  max <ms>  (10 runs)
```

Expected times, from the start of `dma_hls` until the output is in DDR:

| Size | C (ms) | softmax(C) (ms) | Difference | A72 NEON, 1 core, GEMM + softmax (ms) | Speedup |
|---|---|---|---|---|---|
| 256  | 0.066 | 0.068 | 3.0% | 5.73 | 84x |
| 512  | 0.394 | 0.399 | 1.3% | 45.7 | 114x |
| 1024 | 2.708 | 2.715 | 0.3% | 372 | 137x |

The 256 design was also built with Vitis 2024.2 alone and gives the same times on the board. The 512 and
1024 times were measured with HLS and link of Vitis 2025.2.

The logs are in `board_runs/`. `BOOT.BIN` and the test program must have the same `SIZE`: to test
another size, repeat all steps. To run one mode by hand, use `./softmax_linux.elf <mode>` as root.

## How the time is measured

`hw_<n>/app_linux/main.cpp` does the following in every run:

1. Writes A and B, row-major, to their DDR buffers. The buffers are in the reserved 32 MB region,
   mapped uncached through `/dev/mem`.
2. Computes the reference C and its softmax on one Cortex-A72 core with NEON code, three times
   each. The best times are the A72 result. The GEMM time includes packing B into 16-column
   panels, which avoids cache misses.
3. Clears the output buffer, sets `mode`, resets the AIE partition, loads and configures the graph
   (`mm_graph.init()`) and starts it (`mm_graph.run(1)`). The AIE cores then wait for data.
4. **Starts the timer** (`CLOCK_MONOTONIC_RAW`) and writes `ap_start` to `dma_hls`.
5. Reads the `dma_hls` control register in a loop, without sleeping, and **stops the timer** when
   `ap_done` is set. The complete output is in DDR at that point.
6. Checks the output against the reference.

The time therefore includes reading A and B from DDR, the AIE computation and writing the output
to DDR. It does not include steps 1 to 3. The AIE array does the same work in both modes; only the
output written to DDR changes.

## If something fails

| Problem | What to do |
|---|---|
| `settings64.sh not found`, `platform not found` | run `make platform`, fix the paths in `settings.sh`, check with `make check-env` |
| `not a DART checkout` | set `DART_DIR` in `settings.sh` to a clone of DART |
| A build step fails | the error names the log file to read |
| `register map changed` | HLS moved the `dma_hls` registers: update the offsets in `app*/main.cpp` |
| `missing boot component` | `v++ --package` failed: see `hw_<n>/package_linux/package.log` |
| `/dev/aie0 not found` on the board | the board did not boot with this `BOOT.BIN`, or its kernel has no AI Engine driver |
| `dma_hls is busy` | reboot the board |
| The second mode hangs | run each mode as its own process, as `run_board.sh` does; do not use mode 2 |

`make clean SIZE=<n>` removes all build outputs of one size.

## Layout

| Path | Contents |
|---|---|
| `Makefile`, `scripts/` | build and test flow |
| `settings.sh.example` | template for the tool, DART and platform paths |
| `integ_256_v3`, `integ_512`, `integ_1024` | AIE graph: `matmult.cc` (GEMM), `softmax_rows.cpp` (softmax), `graph.h` (gather); `scripts/` writes the test data and `check_softmax.py` checks the result |
| `integ_*/pl` | `dma_hls` HLS source, testbench and config |
| `rows`, `rows_512`, `rows_1024` | stand-alone softmax kernel |
| `hw_<n>/link/link.cfg` | v++ link config (300 MHz, stream connections) |
| `hw_<n>/app_linux` | PetaLinux test program and the A72 NEON softmax |
| `hw_<n>/app` | bare-metal test program and the A72 NEON GEMM |
| `board_runs` | logs of the board tests |

`make baremetal SIZE=<n>` builds an SD card image that runs the test without Linux. It also needs
`BSP` in `settings.sh`.

## Paper

J. Nunez-Yanez and A. Otero, "DART-SMX: Fused DMA-Descriptor-Retiled GEMM and Row-Wise Softmax on
Versal AI Edge," accepted at the 35th Euromicro International Conference on Parallel, Distributed,
and Network-Based Processing ([PDP 2027](https://www.pdp2027.org)), Barcelona, Spain, March 2027.

The link to the published paper will be added here when it is available. If you use DART-SMX,
please cite:

```bibtex
@inproceedings{dartsmx2027,
  author    = {Nunez-Yanez, Jose and Otero, Andr{\'e}s},
  title     = {{DART-SMX}: Fused {DMA}-Descriptor-Retiled {GEMM} and Row-Wise Softmax on {Versal}
               {AI} {Edge}},
  booktitle = {35th Euromicro International Conference on Parallel, Distributed, and
               Network-Based Processing (PDP)},
  year      = {2027},
  note      = {Accepted}
}
```

The GEMM engine is described in the [DART paper](https://github.com/eejlny/DART#paper).

## License

Copyright (c) 2026 Jose Nunez-Yanez. Licensed under the [Apache License 2.0](LICENSE), except for the
files listed in [THIRD_PARTY.md](THIRD_PARTY.md).
