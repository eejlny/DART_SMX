# DART_SMX
GEMM+softmax on AIE-ML

Two designs for the AMD Versal VE2302 (TE0950 board), each for M = N = K = 256, 512 and 1024:

| Folder | Design |
|---|---|
| [`DART`](DART) | DART int16 GEMM on 32 AIE-ML tiles, with A and C retiled in the memory tiles; `dma_hls` writes C to DDR |
| [`DART_SMX`](DART_SMX) | DART + a row softmax (int16 in, bfloat16 out) on one more tile, fed from the same C memory-tile buffer; `dma_hls` writes C or softmax(C), selected by a `mode` register |

DART_SMX is built on DART: its 32 GEMM kernels and the A/B dataflow are the same.

## Results (TE0950, PetaLinux)

| Size | A72 NEON GEMM + softmax (ms) | DART, C to DDR (ms) | DART + softmax (ms) | Softmax overhead | Speedup vs. A72 |
|---|---|---|---|---|---|
| 256  | 7.38 | 0.066 | 0.068 | 3.0% | 109x |
| 512  | 61.2 | 0.394 | 0.399 | 1.3% | 153x |
| 1024 | 3102 | 2.708 | 2.715 | 0.3% | 1143x |

The DART column is DART_SMX with `mode` = 0 (same AIE computation, C written to DDR).
Details in [`DART_SMX/board_runs`](DART_SMX/board_runs).
