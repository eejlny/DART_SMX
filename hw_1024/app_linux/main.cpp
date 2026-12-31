// Copyright (c) 2026 Jose Nunez-Yanez
// SPDX-License-Identifier: Apache-2.0
/*
 * main.cpp : hardware test of the DART GEMM + row softmax under PetaLinux (TE0950 /
 * VE2302), with a Cortex-A72 NEON software reference and a software-vs-hardware
 * performance comparison. Linux port of ../app/main.cpp (bare-metal), following DART's
 * cmt_<n>_300/app_linux/main.cpp for everything Linux-specific.
 *
 * DART + softmax (integ_<n> AIE graph, Oct 2026): dma_hls has a scalar `mode` register.
 *   mode 0: matC receives DART's C (int16, low 16 bits of the int32 sum), checked exactly
 *           against the NEON reference.
 *   mode 1: matC receives the row softmax of C (bfloat16 bits; C is read as
 *           C * 2^-SCALE_LOG2), checked against a float softmax of the NEON reference.
 * OUT_MODE selects what this program runs: 0, 1, or 2 = both, one after the other
 * (default). Each run resets the AIE partition and configures the graph from scratch,
 * so the two runs are independent (no mm_graph.wait() between them).
 * Command line: softmax_linux.elf [mode [aie_work_dir]] overrides OUT_MODE at run time.
 * BOARD (Oct 29 2026): mode 2 HANGS in the second run (dma_hls never sees ap_done after
 * the second partition reset + mm_graph.init() in the same process). Run each mode as
 * its own process (`softmax_linux.elf 0`, then `softmax_linux.elf 1`): that works,
 * repeatedly, without a reboot.
 *
 * Flow:
 *   1. fill A and B (row-major int16, exactly the buffers the PL reads: no pre-tiling),
 *   2. compute the reference C on one Cortex-A72 core with the hand-written NEON
 *      kernel in gemm_a72.S (normal cached memory), timed SW_REPEAT times,
 *   3. copy A/B into the physical buffers, then per mode: configure and run the hardware
 *      (AIE graph + dma_hls) and time it,
 *   4. check the hardware result against the reference and print SW vs HW performance.
 *
 * What changes against the bare-metal version (as in DART's Linux port):
 *   - BOOT.BIN loads the PL, the AIE configuration (defer_aie_run) and Linux, so this
 *     program only has to start the graph and dma_hls.
 *   - dma_hls registers and the A/B/C buffers are reached through /dev/mem (needs root).
 *     The buffers live in DART_BUF_PHYS, a no-map reserved-memory region declared in the
 *     device tree packaged in BOOT.BIN, so Linux never touches them.
 *   - /dev/mem maps that region as Device memory (uncached), so no cache maintenance is
 *     needed, but glibc memcpy/memset must not be used on it (unaligned accesses and
 *     DC ZVA fault on Device memory): copies use aligned 64-bit volatile accesses.
 *   - The AIE driver uses the Linux backend (/dev/aie0). The partition is requested
 *     with XAIE_PART_NOT_RST_ON_RELEASE (aie_linux_shim.c).
 *   - Every run resets the AIE partition and configures it from scratch: aie_control.cpp
 *     is built with __PS_INIT_AIE__, so mm_graph.init() loads the core ELFs (from
 *     aie_work/ next to the executable, or the directory given as argv[1]) and applies
 *     the whole graph configuration.
 *   - dma_hls is ap_ctrl_chain: ap_done is acknowledged with ap_continue.
 *   - Time is CLOCK_MONOTONIC_RAW instead of XTime.
 *
 * SIZE: set GEMM_SIZE to 256, 512 or 1024 (-DGEMM_SIZE=512). It MUST equal
 * GLOBAL_M/K/N of the AIE graph and PL kernel build.
 *
 * Other build-time options:
 *   OUT_MODE           0, 1 or 2 (both, default) when no mode is given on the command line
 *   SW_REPEAT          number of timed software runs (default 3; best and average reported)
 *   SW_SELFCHECK       1 = also verify the NEON result on a few rows against plain C (default 1)
 *   DMA_HLS_TIMEOUT_S  give up waiting for ap_done after this many seconds (default 10)
 *
 * Start order (unchanged): mm_graph.init(), mm_graph.run(1) (cores enabled and waiting
 * for data), then the timer starts and dma_hls is started. The device time is
 * dma_hls start -> ap_done.
 */

#ifndef GEMM_SIZE
#define GEMM_SIZE 1024
#endif
#ifndef OUT_MODE
#define OUT_MODE 2
#endif
#ifndef SW_REPEAT
#define SW_REPEAT 3
#endif
#ifndef SW_SELFCHECK
#define SW_SELFCHECK 1
#endif
#ifndef DMA_HLS_TIMEOUT_S
#define DMA_HLS_TIMEOUT_S 10
#endif

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include <errno.h>
#include <fcntl.h>
#include <time.h>
#include <unistd.h>
#include <sys/mman.h>

#include "graph.cpp"           // compiled AIE graph; declares the global mm_graph
#include "gemm_a72.h"          // Cortex-A72 NEON int16 GEMM (gemm_a72.S)
#include "softmax_a72.h"       // Cortex-A72 NEON row softmax (same format as the AIE one)
extern "C"
{
  #include <xaiengine.h>
}

extern XAie_DevInst DevInst;   // AIE device instance, defined in aie_control.cpp

#include "adf/adf_api/AIEControlConfig.h"   // adf::setWorkDirectory
#include <string>

#define GLOBAL_M ((unsigned)GEMM_SIZE)
#define GLOBAL_K ((unsigned)GEMM_SIZE)
#define GLOBAL_N ((unsigned)GEMM_SIZE)

static_assert(GEMM_SIZE % 16 == 0, "GEMM_SIZE must be a multiple of 16 for the NEON kernel");
static_assert(SW_REPEAT >= 1, "SW_REPEAT must be at least 1");

// From the hw_<n> hardware (dart.xsa: VitisRegion_dma_hls_1 s_axi_control), same as DART.
#define DMA_HLS_PHYS        0xA4000000ull
#define DMA_HLS_SPAN        0x10000u

// Reserved-memory region of the packaged device tree (dart_buffers@7a000000, no-map).
// It is inside DDR 0x0-0x7FFFFFFF, which all three dma_hls m_axi ports can reach.
#define DART_BUF_PHYS       0x7A000000ull
#define DART_BUF_SPAN       0x02000000u

#define DMA_HLS_CTRL_OFFSET 0x00u   // bit0=ap_start, bit1=ap_done, bit2=ap_idle, bit3=ap_ready,
                                    // bit4=ap_continue (ap_ctrl_chain)
#define DMA_HLS_MATA_LO     0x10u
#define DMA_HLS_MATA_HI     0x14u
#define DMA_HLS_MATB_LO(i)  (0x1cu + 12u * (i))
#define DMA_HLS_MATB_HI(i)  (0x20u + 12u * (i))
#define DMA_HLS_NUM_B       32u
#define DMA_HLS_MATC_LO     0x19cu
#define DMA_HLS_MATC_HI     0x1a0u
#define DMA_HLS_MODE        0x1a8u  // 0 = C to matC, otherwise softmax

#define AP_START  (1u << 0)
#define AP_DONE   (1u << 1)
#define AP_IDLE   (1u << 2)
#define AP_READY  (1u << 3)
#define AP_CONTINUE (1u << 4)

#define DMA_HLS_HEARTBEAT_PERIOD_S 5

// GEMM_SIZE^2 * 2 bytes each: 128 KB, 512 KB, 2 MB. Placed back to back, 4 KB aligned.
#define BUF_BYTES   ((size_t)GLOBAL_M * GLOBAL_N * sizeof(int16_t))
#define BUF_STRIDE  ((BUF_BYTES + 4095u) & ~(size_t)4095u)
static_assert(3 * BUF_STRIDE <= DART_BUF_SPAN, "A/B/C do not fit the reserved region");

// Software-side copies in normal (cached) memory.
#define BUF_ALIGN 4096
static int16_t g_A   [GLOBAL_M * GLOBAL_K] __attribute__((aligned(BUF_ALIGN)));
static int16_t g_B   [GLOBAL_K * GLOBAL_N] __attribute__((aligned(BUF_ALIGN)));
static int16_t g_C   [GLOBAL_M * GLOBAL_N] __attribute__((aligned(BUF_ALIGN)));
static int16_t g_Cref[GLOBAL_M * GLOBAL_N] __attribute__((aligned(BUF_ALIGN)));
static int16_t g_Bp  [GLOBAL_K * GLOBAL_N] __attribute__((aligned(BUF_ALIGN)));  // packed B (NEON)

// NEON GEMM reference: B packed into K x 16 panels, A/C in slabs of this many rows.
#define SW_SLAB_ROWS 128u
static uint16_t g_Ssw[GLOBAL_M * GLOBAL_N] __attribute__((aligned(BUF_ALIGN)));   // A72 softmax
static float   g_Stmp[GLOBAL_N] __attribute__((aligned(64)));

static volatile uint32_t *g_dma;    // dma_hls control registers

static inline uint64_t now_ns(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC_RAW, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

static inline double ns_to_ms(uint64_t ns)
{
    return (double)ns / 1.0e6;
}

static inline uint32_t reg_rd(uint32_t off)             { return g_dma[off / 4u]; }
static inline void     reg_wr(uint32_t off, uint32_t v) { g_dma[off / 4u] = v; }

static void *map_phys(int fd, uint64_t phys, size_t span, const char *what)
{
    void *p = mmap(NULL, span, PROT_READ | PROT_WRITE, MAP_SHARED, fd, (off_t)phys);
    if (p == MAP_FAILED) {
        printf("mmap of %s (0x%llx, 0x%zx bytes) failed: %s\n", what,
               (unsigned long long)phys, span, strerror(errno));
        return NULL;
    }
    return p;
}

// Copies between normal memory and the Device-mapped buffers with aligned 64-bit accesses.
static void copy_to_dev(volatile uint64_t *dst, const void *src, size_t bytes)
{
    const uint64_t *s = (const uint64_t *)src;
    for (size_t i = 0; i < bytes / 8u; ++i) dst[i] = s[i];
}

static void copy_from_dev(void *dst, const volatile uint64_t *src, size_t bytes)
{
    uint64_t *d = (uint64_t *)dst;
    for (size_t i = 0; i < bytes / 8u; ++i) d[i] = src[i];
}

static void zero_dev(volatile uint64_t *dst, size_t bytes)
{
    for (size_t i = 0; i < bytes / 8u; ++i) dst[i] = 0;
}

// Writes a 64-bit physical address to a LO/HI register pair and reads it back.
// Returns 0 on match, 1 on mismatch.
static int dma_hls_set_ptr(uint32_t lo_off, uint32_t hi_off, uint64_t addr, const char *name)
{
    reg_wr(lo_off, (uint32_t)(addr & 0xFFFFFFFFu));
    reg_wr(hi_off, (uint32_t)(addr >> 32));

    uint64_t rb = ((uint64_t)reg_rd(hi_off) << 32) | reg_rd(lo_off);
    if (rb != addr) {
        printf("  PTR MISMATCH %s: wrote 0x%llx, read back 0x%llx\n", name,
               (unsigned long long)addr, (unsigned long long)rb);
        return 1;
    }
    return 0;
}

// dma_hls uses ap_ctrl_chain: ap_done stays set until ap_continue is written, and the
// kernel cannot finish its next run until it gets it.
static void dma_hls_continue(void)
{
    reg_wr(DMA_HLS_CTRL_OFFSET, AP_CONTINUE);
}

static void dma_hls_start(void)
{
    // ap_start as a one-shot pulse.
    reg_wr(DMA_HLS_CTRL_OFFSET, AP_START);
    reg_wr(DMA_HLS_CTRL_OFFSET, 0u);
}

// Busy-polls ap_done (no sleep, so the measured time is not quantised) and prints
// a heartbeat every DMA_HLS_HEARTBEAT_PERIOD_S seconds if it takes long.
// t_start is the timestamp taken just before dma_hls was started.
// Returns the elapsed time in ns, or 0 on timeout.
static uint64_t dma_hls_wait_done(uint64_t t_start)
{
    int saw_idle_clear = 0;
    uint64_t t_now, t_last_heartbeat = t_start;

    for (;;) {
        uint32_t v = reg_rd(DMA_HLS_CTRL_OFFSET);
        t_now = now_ns();
        if (!(v & AP_IDLE)) saw_idle_clear = 1;

        if (v & AP_DONE) {
            uint64_t delta = t_now - t_start;
            dma_hls_continue();
            printf("  dma_hls completed after %.3f ms, ctrl=0x%08x\n", ns_to_ms(delta), v);
            return delta;
        }

        if (t_now - t_start >= (uint64_t)DMA_HLS_TIMEOUT_S * 1000000000ull) {
            printf("  TIMEOUT after %d s: ctrl=0x%08x, idle-ever-cleared=%d\n",
                   (int)DMA_HLS_TIMEOUT_S, v, saw_idle_clear);
            return 0;
        }

        if (t_now - t_last_heartbeat >= (uint64_t)DMA_HLS_HEARTBEAT_PERIOD_S * 1000000000ull) {
            printf("  ... still waiting (%.1f ms elapsed, ctrl=0x%08x, idle-ever-cleared=%d)\n",
                   ns_to_ms(t_now - t_start), v, saw_idle_clear);
            t_last_heartbeat = t_now;
        }
    }
}

// Directory holding the core ELFs (<work>/aie/<col>_<row>/Release/<col>_<row>), copied
// from the AIE compiler's Work directory: "aie_work" next to this executable unless a
// path is given on the command line.
static std::string aie_work_dir(int argc, char **argv)
{
    if (argc > 2) return argv[2];
    char exe[4096];
    ssize_t n = readlink("/proc/self/exe", exe, sizeof(exe) - 1);
    if (n <= 0) return "aie_work";
    exe[n] = 0;
    std::string dir(exe);
    return dir.substr(0, dir.find_last_of('/')) + "/aie_work";
}

static void fill_matrices(int16_t *A, int16_t *B, unsigned M, unsigned K, unsigned N)
{
    // Tagged test data: the tag (4*(row/64) + k/64 for A, 4*(k/64) for B) makes every
    // 64-row strip / 64-wide K chunk window distinct, so a wrongly routed or
    // repeated window changes the result instead of cancelling out.
    for (unsigned i = 0; i < M; ++i)
        for (unsigned k = 0; k < K; ++k)
            A[i * K + k] = (int16_t)(((i * 7 + k * 3 + 4 * (i / 64) + (k / 64)) % 16) - 8);

    for (unsigned k = 0; k < K; ++k)
        for (unsigned j = 0; j < N; ++j)
            B[k * N + j] = (int16_t)(((k * 5 + j * 11 + 4 * (k / 64)) % 16) - 8);
}

// Plain-C reference for ONE row of C, with the same semantics as the AIE kernel and the
// NEON kernel: int32 accumulation (wrapping), low 16 bits kept.
static void reference_row_c(const int16_t *A, const int16_t *B, int16_t *crow,
                            unsigned i, unsigned K, unsigned N)
{
    for (unsigned j = 0; j < N; ++j) {
        uint32_t acc = 0;
        for (unsigned k = 0; k < K; ++k)
            acc += (uint32_t)((int32_t)A[i * K + k] * (int32_t)B[k * N + j]);
        crow[j] = (int16_t)acc;
    }
}

#if SW_SELFCHECK
// Verifies the NEON result on 8 evenly spread rows (incl. first and last) against plain C.
// Returns the number of mismatching elements.
static unsigned selfcheck_neon(const int16_t *A, const int16_t *B, const int16_t *Cneon,
                               unsigned M, unsigned K, unsigned N)
{
    static int16_t row[GLOBAL_N];
    unsigned bad = 0;
    for (unsigned r = 0; r < 8; ++r) {
        unsigned i = (r * (M - 1)) / 7;
        reference_row_c(A, B, row, i, K, N);
        for (unsigned j = 0; j < N; ++j)
            if (row[j] != Cneon[i * N + j]) ++bad;
    }
    return bad;
}
#endif

// Checks the hardware softmax (bfloat16 bits in out) against a float softmax of the
// reference C, row by row, with C read as C * 2^-SCALE_LOG2 (SCALE_LOG2 from the AIE
// config.h). Same criteria as the aiesim check (check_softmax.py): max abs error < 0.05,
// every row sum within 0.02 of 1 (max_tol is 0.05 for the hardware; the A72 softmax is
// held to a tighter one); the argmax agreement is reported. what names the result checked.
static int check_softmax(const int16_t *out, const int16_t *cref, unsigned M, unsigned N,
                         float max_tol, const char *what)
{
    static float ref[GLOBAL_N];
    const float scale = 1.0f / (float)(1 << SCALE_LOG2);
    float max_abs = 0.0f, sum_lo = 1e9f, sum_hi = -1e9f;
    unsigned argmax_ok = 0, bad_rows = 0;
    for (unsigned i = 0; i < M; ++i) {
        const int16_t *c = cref + i * N;
        const int16_t *o = out + i * N;
        int16_t cmax = c[0];
        for (unsigned j = 1; j < N; ++j) if (c[j] > cmax) cmax = c[j];
        float s = 0.0f;
        for (unsigned j = 0; j < N; ++j) { ref[j] = expf((float)(c[j] - cmax) * scale); s += ref[j]; }
        float hs = 0.0f, hmax = -1.0f, rmax = -1.0f;
        unsigned harg = 0, rarg = 0;
        for (unsigned j = 0; j < N; ++j) {
            const float r = ref[j] / s;
            uint32_t bits = (uint32_t)(uint16_t)o[j] << 16;
            float h;
            memcpy(&h, &bits, sizeof(h));
            const float e = fabsf(h - r);
            if (!(e <= max_abs)) max_abs = e;       // also catches NaN
            hs += h;
            if (h > hmax) { hmax = h; harg = j; }
            if (r > rmax) { rmax = r; rarg = j; }
        }
        if (hs < sum_lo) sum_lo = hs;
        if (hs > sum_hi) sum_hi = hs;
        argmax_ok += (harg == rarg);
        if (!(fabsf(hs - 1.0f) < 0.02f)) {
            if (++bad_rows <= 10)
                printf("Row %u: hardware softmax sums to %.5f\n", i, (double)hs);
        }
    }
    const int ok = (max_abs < max_tol) && bad_rows == 0;
    printf("  softmax: max abs error %.3e, row sums %.5f .. %.5f, argmax matches %u / %u\n",
           (double)max_abs, (double)sum_lo, (double)sum_hi, argmax_ok, M);
    printf("%s (%s): softmax output %s the float reference (scale 2^-%d)\n",
           ok ? "TEST PASSED" : "TEST FAILED", what, ok ? "matches" : "does NOT match", SCALE_LOG2);
    return ok;
}

int main(int argc, char **argv)
{
    setvbuf(stdout, NULL, _IOLBF, 0);
    uint64_t t_program_start = now_ns();

    const int out_mode = (argc > 1) ? atoi(argv[1]) : OUT_MODE;
    if (out_mode < 0 || out_mode > 2) {
        printf("usage: %s [mode 0|1|2 [aie_work_dir]]\n", argv[0]);
        return -1;
    }
    printf("Starting DART GEMM + softmax hardware test (Linux) with A72 NEON reference\n");
    printf("GLOBAL_M=%u GLOBAL_K=%u GLOBAL_N=%u  (must match the AIE/PL build), mode %d\n",
           GLOBAL_M, GLOBAL_K, GLOBAL_N, out_mode);

    int memfd = open("/dev/mem", O_RDWR | O_SYNC);
    if (memfd < 0) {
        printf("open /dev/mem failed: %s (run as root)\n", strerror(errno));
        return -1;
    }
    g_dma = (volatile uint32_t *)map_phys(memfd, DMA_HLS_PHYS, DMA_HLS_SPAN, "dma_hls");
    volatile uint8_t *bufs = (volatile uint8_t *)map_phys(memfd, DART_BUF_PHYS, DART_BUF_SPAN,
                                                          "reserved buffers");
    if (!g_dma || !bufs) return -1;

    const uint64_t phys_A = DART_BUF_PHYS;
    const uint64_t phys_B = DART_BUF_PHYS + BUF_STRIDE;
    const uint64_t phys_C = DART_BUF_PHYS + 2 * BUF_STRIDE;
    volatile uint64_t *dev_A = (volatile uint64_t *)(bufs);
    volatile uint64_t *dev_B = (volatile uint64_t *)(bufs + BUF_STRIDE);
    volatile uint64_t *dev_C = (volatile uint64_t *)(bufs + 2 * BUF_STRIDE);

    printf("Physical buffers: A=0x%llx B=0x%llx C=0x%llx, SW_REPEAT=%d\n",
           (unsigned long long)phys_A, (unsigned long long)phys_B,
           (unsigned long long)phys_C, (int)SW_REPEAT);
    printf("------------------------------------\n");

    const unsigned C_ELEMS = GLOBAL_M * GLOBAL_N;
    const double   MACS    = (double)GLOBAL_M * (double)GLOBAL_K * (double)GLOBAL_N;

    printf("Filling A/B test data\n");
    fill_matrices(g_A, g_B, GLOBAL_M, GLOBAL_K, GLOBAL_N);
    copy_to_dev(dev_A, g_A, sizeof(g_A));
    copy_to_dev(dev_B, g_B, sizeof(g_B));
    printf("Done\n");

    // ---- Software reference: Cortex-A72 NEON, same row-major A and B as the hardware ----
    printf("Computing reference on the Cortex-A72 (NEON assembly, 1 core, packed-B tiling)\n");
    uint64_t sw_best = ~0ull, sw_total = 0;
    for (int r = 0; r < SW_REPEAT; ++r) {
        uint64_t t0 = now_ns();
        int rc = gemm_i16_a72_tiled(g_A, g_B, g_Bp, g_Cref, GLOBAL_M, GLOBAL_K, GLOBAL_N,
                                    SW_SLAB_ROWS);   // includes packing B
        uint64_t dt = now_ns() - t0;
        if (rc) {
            printf("gemm_i16_a72 rejected the sizes (need M%%4, K%%8, N%%16 == 0) -- stopping.\n");
            return -1;
        }
        sw_total += dt;
        if (dt < sw_best) sw_best = dt;
        printf("  SW run %d: %.3f ms\n", r + 1, ns_to_ms(dt));
    }
    const double sw_best_ms = ns_to_ms(sw_best);
    const double sw_avg_ms  = ns_to_ms(sw_total) / (double)SW_REPEAT;
    printf("SW (A72 NEON, 1 core): best %.3f ms, avg %.3f ms over %d runs, %.3f GMAC/s (best)\n",
           sw_best_ms, sw_avg_ms, (int)SW_REPEAT, MACS / (sw_best_ms * 1.0e6));

#if SW_SELFCHECK
    unsigned sc_bad = selfcheck_neon(g_A, g_B, g_Cref, GLOBAL_M, GLOBAL_K, GLOBAL_N);
    printf("NEON self-check vs plain C (8 rows): %s (%u mismatches)\n",
           sc_bad ? "FAILED" : "OK", sc_bad);
    if (sc_bad) {
        printf("The software reference is wrong -- stopping.\n");
        return -1;
    }
#endif

    // ---- Software softmax: Cortex-A72 NEON on the reference C, same format as mode 1 ----
    printf("Computing the row softmax on the Cortex-A72 (NEON, 1 core)\n");
    uint64_t sm_best = ~0ull, sm_total = 0;
    for (int r = 0; r < SW_REPEAT; ++r) {
        uint64_t t0 = now_ns();
        softmax_rows_a72(g_Cref, g_Ssw, GLOBAL_M, GLOBAL_N, SCALE_LOG2, g_Stmp);
        uint64_t dt = now_ns() - t0;
        sm_total += dt;
        if (dt < sm_best) sm_best = dt;
        printf("  SW softmax run %d: %.3f ms\n", r + 1, ns_to_ms(dt));
    }
    const double sm_best_ms = ns_to_ms(sm_best);
    printf("SW softmax (A72 NEON, 1 core): best %.3f ms, avg %.3f ms over %d runs\n",
           sm_best_ms, ns_to_ms(sm_total) / (double)SW_REPEAT, (int)SW_REPEAT);
    if (!check_softmax((const int16_t *)g_Ssw, g_Cref, GLOBAL_M, GLOBAL_N, 0.005f, "A72 NEON softmax")) {
        printf("The software softmax is wrong -- stopping.\n");
        return -1;
    }

    // Control register BEFORE anything is configured: a read that returns
    // immediately means the control interface is reachable.
    uint32_t ctrl0 = reg_rd(DMA_HLS_CTRL_OFFSET);
    printf("dma_hls ctrl before configuration = 0x%08x (idle bit expected set)\n", ctrl0);
    if (!(ctrl0 & AP_IDLE)) {
        printf("dma_hls is busy (left running by an earlier run) -- reboot to reset the PL.\n");
        return -1;
    }
    if (ctrl0 & AP_DONE) {
        // Left over from a previous run that did not acknowledge it.
        dma_hls_continue();
        printf("Cleared stale ap_done: ctrl = 0x%08x\n", reg_rd(DMA_HLS_CTRL_OFFSET));
    }

    printf("Configuring dma_hls pointers (with readback)\n");
    int bad = 0;
    bad += dma_hls_set_ptr(DMA_HLS_MATA_LO, DMA_HLS_MATA_HI, phys_A, "matA");
    for (unsigned i = 0; i < DMA_HLS_NUM_B; ++i) {
        char name[16];
        snprintf(name, sizeof(name), "matB%u", i);
        bad += dma_hls_set_ptr(DMA_HLS_MATB_LO(i), DMA_HLS_MATB_HI(i), phys_B, name);
    }
    bad += dma_hls_set_ptr(DMA_HLS_MATC_LO, DMA_HLS_MATC_HI, phys_C, "matC");
    printf("Pointer readback: %s (%d mismatches)\n", bad ? "FAILED" : "OK", bad);
    if (bad) {
        printf("Register map does not match this hardware build -- stopping.\n");
        return -1;
    }

    std::string work = aie_work_dir(argc, argv);
    adf::setWorkDirectory(work);

    const unsigned first_mode = (out_mode == 1) ? 1u : 0u;
    const unsigned last_mode  = (out_mode == 0) ? 0u : 1u;
    int fails = 0;
    double hw_ms[2] = {0.0, 0.0};
    for (unsigned mode = first_mode; mode <= last_mode; ++mode) {
        printf("------------------------------------\n");
        printf("Run with mode %u (%s to DDR)\n", mode, mode ? "softmax" : "DART C");

        // Fresh output buffer, so a run that writes nothing cannot pass on old data.
        zero_dev(dev_C, sizeof(g_C));

        reg_wr(DMA_HLS_MODE, mode);
        if (reg_rd(DMA_HLS_MODE) != mode) {
            printf("mode register readback failed -- stopping.\n");
            return -1;
        }

        // ORDER: graph init, then enable the cores (they wait for data), then start the DMA.
        // Full AIE configuration on every run: reset the partition (columns, shim, locks,
        // DMAs, stream switches), then init() loads the core ELFs and applies the whole
        // graph configuration (aie_control.cpp is built with __PS_INIT_AIE__).
        printf("Resetting AIE partition\n");
        if (XAie_PartitionInitialize(&DevInst, NULL) != XAIE_OK) {
            printf("XAie_PartitionInitialize failed -- stopping.\n");
            return -1;
        }

        printf("Graph initialization (core ELFs from %s)\n", work.c_str());
        if (mm_graph.init() != adf::return_code::ok) {
            printf("mm_graph.init() failed -- stopping.\n");
            return -1;
        }
        printf("Done\n");

        printf("Enable graph\n");
        if (mm_graph.run(1) != adf::return_code::ok) {
            printf("mm_graph.run(1) failed -- stopping.\n");
            return -1;
        }

        printf("Starting dma_hls\n");
        uint64_t t_dev_start = now_ns();
        dma_hls_start();

        // No mm_graph.wait() on purpose: wait() disables the cores on timeout, and
        // dma_hls ap_done already means the whole output has been written to DDR.
        uint64_t hw_ns = dma_hls_wait_done(t_dev_start);
        if (hw_ns == 0) {
            printf("TEST FAILED (mode %u): dma_hls did not complete\n", mode);
            printf("OVERALL: FAILED\n");
            return -1;
        }
        hw_ms[mode] = ns_to_ms(hw_ns);
        printf("Done\n");

        // The buffers are Device memory: no stale cached copy to drop, just read them out.
        copy_from_dev(g_C, dev_C, sizeof(g_C));

        printf("Checking output data:\n");
        if (mode == 0) {
            unsigned err = 0;
            for (unsigned i = 0; i < C_ELEMS; ++i) {
                if (g_C[i] != g_Cref[i]) {
                    ++err;
                    if (err <= 20)
                        printf("Mismatch at %u: got %d expected %d\n", i, g_C[i], g_Cref[i]);
                }
            }
            if (err > 0)
                printf("TEST FAILED (mode 0): %u / %u elements mismatched\n", err, C_ELEMS);
            else
                printf("TEST PASSED (mode 0): DART GEMM output matches the A72 NEON reference\n");
            fails += (err > 0);
        } else {
            fails += check_softmax(g_C, g_Cref, GLOBAL_M, GLOBAL_N, 0.05f, "mode 1") ? 0 : 1;
        }
    }

    printf("------------------------------------\n");
    printf("Performance, %ux%ux%u int16 GEMM (%.1f M MAC):\n", GLOBAL_M, GLOBAL_K, GLOBAL_N, MACS / 1.0e6);
    printf("  SW  A72 NEON, 1 core, GEMM          : %9.3f ms   %8.3f GMAC/s\n",
           sw_best_ms, MACS / (sw_best_ms * 1.0e6));
    printf("  SW  A72 NEON, 1 core, softmax       : %9.3f ms\n", sm_best_ms);
    printf("  SW  A72 NEON, 1 core, GEMM + softmax: %9.3f ms   %8.3f GMAC/s\n",
           sw_best_ms + sm_best_ms, MACS / ((sw_best_ms + sm_best_ms) * 1.0e6));
    for (unsigned mode = first_mode; mode <= last_mode; ++mode) {
        // mode 0 against the SW GEMM, mode 1 against SW GEMM + softmax (the same work)
        const double sw_ms = mode ? sw_best_ms + sm_best_ms : sw_best_ms;
        printf("  HW  AIE + PL, mode %u (%-7s)        : %9.3f ms   %8.3f GMAC/s   speedup %.2f x\n",
               mode, mode ? "softmax" : "C", hw_ms[mode], MACS / (hw_ms[mode] * 1.0e6),
               sw_ms / hw_ms[mode]);
    }

    printf("Total program time (incl. SW reference and check): %.3f ms\n",
           ns_to_ms(now_ns() - t_program_start));
    printf(fails ? "OVERALL: FAILED\n" : "OVERALL: PASSED\n");

    return fails == 0 ? 0 : -1;
}
