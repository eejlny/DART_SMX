# DART: int16 GEMM on AIE-ML with A and C retiled in the memory tiles

`C = A B` (int16, M = N = K = 256, 512, 1024) on 32 of the 34 AIE-ML compute tiles of the
VE2302, as one row of 32 PEs. For each 64-row block of C, each tile computes a 64 x N/32
slice, accumulating over K in chunks.

- **A**: one PLIO fills a double-buffered memory-tile buffer (`matA_buf`), which retiles the
  row-major A for the kernels and broadcasts it to all 32 tiles. A is
  sent row-major from DDR, with no host-side tiling.
- **B**: one PLIO per tile (32), pre-tiled on the host.
- **C**: the 32 slices are collected in the memory tiles (`c_grp` -> `c_all`) and leave as
  row-major 64-row blocks on one 128-bit PLIO (`outC`).
- **PL**: `dma_hls` (HLS, 300 MHz) reads A and B from DDR and writes C back.

## AIE simulation (C exact against the reference in all three)

| Size | First C (µs) | Last C (µs) |
|---|---|---|
| 256  | 24.1 | 56.9 |
| 512  | 46.6 | 207.5 |
| 1024 | 154.0 | 1836.7 |

## Layout

| Path | Contents |
|---|---|
| `<n>/aie` | AIE graph and `matmult_block` kernel; `scripts/generate_stimulus_tiling.py` writes `data/` (A, B, reference C) |
| `<n>/pl` | `dma_hls` HLS source, testbench and config |
| `<n>/app` | bare-metal host with the A72 NEON GEMM reference |
| `<n>/app_linux` | PetaLinux host (`dart_linux.elf [aie_work_dir]`) |
| `<n>/boot_linux.bif` | bootgen recipe for the Linux `BOOT.BIN` (`<DART_n>` = the build folder) |
| `<n>/aiesim_result.txt` | aiesim output check |
| `linux_boot` | ATF, U-Boot and device tree (32 MB no-map buffer region at 0x7a000000) |
| `scripts` | `cmt_aie.sh` (AIE compile + aiesim), `run_aiesim_cmt.sh`, `build_clast.sh` (HLS + v++ link + package), `physopt.tcl` |

## Build

Tools: Vitis 2024.2 (AIE) and 2025.2 (HLS, link, package). The scripts expect a build folder
`<folder>` with `aie/`, `pl/` and `app/` (one size folder here) and use absolute paths from
the original build machine that have to be adapted: the VE2302 platform
(`/mnt/tmp/workspace_2026_rc/...`), `/mnt/tmp/dart/hls_2025_2` for the helper scripts, and
`/tools/Xilinx`. Each `aie/aiecompiler.cfg` also holds its folder's absolute path.

1. `python3 <n>/aie/scripts/generate_stimulus_tiling.py`
2. `scripts/cmt_aie.sh <n>`: AIE compile + aiesim + C check.
3. `REUSE_AIE=1 scripts/build_clast.sh <n>`: HLS, v++ link at 300 MHz, SD image.
4. Linux: v++ `--package.defer_aie_run --package.no_image`, then bootgen with
   `<n>/boot_linux.bif` (same flow as `../DART_SMX/package_linux.sh`).
