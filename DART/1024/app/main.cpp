/*
 * main.cpp : hardware test of the DART GEMM (bare-metal, TE0950 / VE2302) with a
 * Cortex-A72 NEON software reference and a software-vs-hardware performance comparison.
 *
 * Flow:
 *   1. fill A and B (row-major int16, exactly the buffers the PL reads: no pre-tiling),
 *   2. compute the reference C on one Cortex-A72 core with the hand-written NEON
 *      kernel in gemm_a72.S (D-cache ON), timed SW_REPEAT times,
 *   3. configure and run the hardware (AIE graph + dma_hls) and time it,
 *   4. compare the hardware result with the reference and print SW vs HW performance.
 *
 * SIZE: set GEMM_SIZE to 256, 512 or 1024 (compile with -DGEMM_SIZE=512, or edit the
 * default below). It MUST equal GLOBAL_M/K/N of the AIE graph and PL kernel build
 * (hls_gemm_config.h / kernels.h): this file only sizes the buffers and the reference.
 *
 * Other build-time options:
 *   SW_REPEAT    number of timed software runs (default 3; best and average reported)
 *   SW_SELFCHECK 1 = also verify the NEON result on a few rows against plain C (default 1)
 *
 * Build: add gemm_a72.S and gemm_a72.h to the application sources.
 *
 * Start order (unchanged from main_hw): mm_graph.init(), mm_graph.run(1) (cores enabled and
 * waiting for data; the runtime prints its two lines here, outside the timing), then the
 * timer starts and dma_hls is started. The device time is dma_hls start -> ap_done.
 *
 * CACHES: the D-cache is ENABLED (needed for a meaningful software time). To keep the PL
 * and the caches consistent: A and B are flushed to DDR before dma_hls starts, g_C is
 * zeroed and flushed so no dirty line can overwrite the PL's writes later, and g_C is
 * invalidated after ap_done before it is read.
 */

#ifndef GEMM_SIZE
#define GEMM_SIZE 1024
#endif
#ifndef SW_REPEAT
#define SW_REPEAT 3
#endif
#ifndef SW_SELFCHECK
#define SW_SELFCHECK 1
#endif

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

#include "xil_printf.h"
#include "xil_cache.h"
#include "xil_io.h"
#include "sleep.h"
#include "xiltimer.h"
#include "xparameters.h"

#include "graph.cpp"           // compiled AIE graph; declares the global mm_graph
#include "gemm_a72.h"          // Cortex-A72 NEON int16 GEMM (gemm_a72.S)

#define GLOBAL_M ((unsigned)GEMM_SIZE)
#define GLOBAL_K ((unsigned)GEMM_SIZE)
#define GLOBAL_N ((unsigned)GEMM_SIZE)

static_assert(GEMM_SIZE % 16 == 0, "GEMM_SIZE must be a multiple of 16 for the NEON kernel");
static_assert(SW_REPEAT >= 1, "SW_REPEAT must be at least 1");

#define DMA_HLS_BASE        XPAR_XDMA_HLS_0_BASEADDR

#define DMA_HLS_CTRL_OFFSET 0x00u   // bit0=ap_start, bit1=ap_done, bit2=ap_idle, bit3=ap_ready
#define DMA_HLS_MATA_LO     0x10u
#define DMA_HLS_MATA_HI     0x14u
#define DMA_HLS_MATB_LO(i)  (0x1cu + 12u * (i))
#define DMA_HLS_MATB_HI(i)  (0x20u + 12u * (i))
#define DMA_HLS_NUM_B       32u
#define DMA_HLS_MATC_LO     0x19cu
#define DMA_HLS_MATC_HI     0x1a0u

#define AP_START  (1u << 0)
#define AP_DONE   (1u << 1)
#define AP_IDLE   (1u << 2)
#define AP_READY  (1u << 3)

#define DMA_HLS_HEARTBEAT_PERIOD_S 5

// 4 KB-aligned static buffers (GEMM_SIZE^2 * 2 bytes each: 128 KB, 512 KB, 2 MB).
#define BUF_ALIGN 4096
static int16_t g_A   [GLOBAL_M * GLOBAL_K] __attribute__((aligned(BUF_ALIGN)));
static int16_t g_B   [GLOBAL_K * GLOBAL_N] __attribute__((aligned(BUF_ALIGN)));
static int16_t g_C   [GLOBAL_M * GLOBAL_N] __attribute__((aligned(BUF_ALIGN)));
static int16_t g_Cref[GLOBAL_M * GLOBAL_N] __attribute__((aligned(BUF_ALIGN)));

static inline double xtime_to_ms(XTime ticks)
{
    return (double)ticks * 1000.0 / (double)COUNTS_PER_SECOND;
}

// Writes a 64-bit pointer to a LO/HI register pair and reads it back.
// Returns 0 on match, 1 on mismatch.
static int dma_hls_set_ptr(uint32_t base, uint32_t lo_off, uint32_t hi_off,
                           const void *ptr, const char *name)
{
    uint64_t addr = (uint64_t)(uintptr_t)ptr;
    Xil_Out32(base + lo_off, (uint32_t)(addr & 0xFFFFFFFFu));
    Xil_Out32(base + hi_off, (uint32_t)(addr >> 32));

    uint64_t rb = ((uint64_t)Xil_In32(base + hi_off) << 32) | Xil_In32(base + lo_off);
    if (rb != addr) {
        printf("  PTR MISMATCH %s: wrote 0x%llx, read back 0x%llx\n", name,
               (unsigned long long)addr, (unsigned long long)rb);
        return 1;
    }
    return 0;
}

static void dma_hls_start(uint32_t base)
{
    // ap_start as a one-shot pulse.
    Xil_Out32(base + DMA_HLS_CTRL_OFFSET, AP_START);
    Xil_Out32(base + DMA_HLS_CTRL_OFFSET, 0u);
}

// Busy-polls ap_done (no sleep, so the measured time is not quantised) and prints
// a heartbeat every DMA_HLS_HEARTBEAT_PERIOD_S seconds if it takes long.
// t_start is the timestamp taken just before dma_hls was started.
// Returns the elapsed time in ticks.
static XTime dma_hls_wait_done(uint32_t base, XTime t_start)
{
    int saw_idle_clear = 0;
    XTime t_now, t_last_heartbeat = t_start;

    for (;;) {
        uint32_t v = Xil_In32(base + DMA_HLS_CTRL_OFFSET);
        XTime_GetTime(&t_now);
        if (!(v & AP_IDLE)) saw_idle_clear = 1;

        if (v & AP_DONE) {
            XTime delta_ticks = t_now - t_start;
            printf("  dma_hls completed after %.3f ms (%llu ticks @ %llu Hz), ctrl=0x%08x\n",
                   xtime_to_ms(delta_ticks),
                   (unsigned long long)delta_ticks,
                   (unsigned long long)COUNTS_PER_SECOND, v);
            return delta_ticks;
        }

        if ((t_now - t_last_heartbeat) >=
            (XTime)((XTime)DMA_HLS_HEARTBEAT_PERIOD_S * COUNTS_PER_SECOND)) {
            XTime delta_ticks = t_now - t_start;
            printf("  ... still waiting (%.1f ms elapsed, ctrl=0x%08x, idle-ever-cleared=%d)\n",
                   xtime_to_ms(delta_ticks), v, saw_idle_clear);
            t_last_heartbeat = t_now;
        }
    }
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

int main()
{
    // D-cache ON: required for a meaningful software (NEON) time. Coherency with the PL is
    // handled explicitly with flush/invalidate below.
    Xil_DCacheEnable();

    XTime t_program_start;
    XTime_GetTime(&t_program_start);

    printf("Starting DART GEMM hardware test with A72 NEON reference\n");
    printf("GLOBAL_M=%u GLOBAL_K=%u GLOBAL_N=%u  (must match the AIE/PL build)\n",
           GLOBAL_M, GLOBAL_K, GLOBAL_N);
    printf("Buffers: A=%p B=%p C=%p (4 KB aligned), SW_REPEAT=%d\n",
           (void *)g_A, (void *)g_B, (void *)g_C, (int)SW_REPEAT);
    printf("------------------------------------\n");

    const unsigned C_ELEMS = GLOBAL_M * GLOBAL_N;
    const double   MACS    = (double)GLOBAL_M * (double)GLOBAL_K * (double)GLOBAL_N;

    printf("Filling A/B test data\n");
    fill_matrices(g_A, g_B, GLOBAL_M, GLOBAL_K, GLOBAL_N);
    memset(g_C, 0, sizeof(g_C));
    // Make DDR hold the A/B data the PL will read, and make sure no dirty line of g_C can
    // be evicted later on top of what the PL writes.
    Xil_DCacheFlushRange((UINTPTR)g_A, sizeof(g_A));
    Xil_DCacheFlushRange((UINTPTR)g_B, sizeof(g_B));
    Xil_DCacheFlushRange((UINTPTR)g_C, sizeof(g_C));
    printf("Done\n");

    // ---- Software reference: Cortex-A72 NEON, same row-major A and B as the hardware ----
    printf("Computing reference on the Cortex-A72 (NEON assembly, 1 core)\n");
    XTime sw_best = ~(XTime)0, sw_total = 0;
    for (int r = 0; r < SW_REPEAT; ++r) {
        XTime t0, t1;
        XTime_GetTime(&t0);
        int rc = gemm_i16_a72_blocked(g_A, g_B, g_Cref, GLOBAL_M, GLOBAL_K, GLOBAL_N);
        XTime_GetTime(&t1);
        if (rc) {
            printf("gemm_i16_a72 rejected the sizes (need M%%4, K%%8, N%%16 == 0) -- stopping.\n");
            return -1;
        }
        XTime dt = t1 - t0;
        sw_total += dt;
        if (dt < sw_best) sw_best = dt;
        printf("  SW run %d: %.3f ms\n", r + 1, xtime_to_ms(dt));
    }
    const double sw_best_ms = xtime_to_ms(sw_best);
    const double sw_avg_ms  = xtime_to_ms(sw_total) / (double)SW_REPEAT;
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

    // Control register BEFORE anything is configured: a read that returns
    // immediately means the control interface is reachable.
    uint32_t ctrl0 = Xil_In32(DMA_HLS_BASE + DMA_HLS_CTRL_OFFSET);
    printf("dma_hls ctrl before configuration = 0x%08x (idle bit expected set)\n", ctrl0);

    printf("Configuring dma_hls pointers (with readback)\n");
    int bad = 0;
    bad += dma_hls_set_ptr(DMA_HLS_BASE, DMA_HLS_MATA_LO, DMA_HLS_MATA_HI, g_A, "matA");
    for (unsigned i = 0; i < DMA_HLS_NUM_B; ++i) {
        char name[16];
        snprintf(name, sizeof(name), "matB%u", i);
        bad += dma_hls_set_ptr(DMA_HLS_BASE, DMA_HLS_MATB_LO(i), DMA_HLS_MATB_HI(i), g_B, name);
    }
    bad += dma_hls_set_ptr(DMA_HLS_BASE, DMA_HLS_MATC_LO, DMA_HLS_MATC_HI, g_C, "matC");
    printf("Pointer readback: %s (%d mismatches)\n", bad ? "FAILED" : "OK", bad);
    if (bad) {
        printf("Register map does not match this hardware build -- stopping.\n");
        return -1;
    }

    // ORDER: graph init, then enable the cores (they wait for data), then start the DMA.
    printf("Graph initialization\n");
    mm_graph.init();
    printf("Done\n");

    printf("Enable graph\n");
    mm_graph.run(1);

    printf("Starting dma_hls\n");
    XTime t_dev_start;
    XTime_GetTime(&t_dev_start);
    dma_hls_start(DMA_HLS_BASE);

    // No mm_graph.wait() on purpose: wait() disables the cores on timeout, and
    // dma_hls ap_done already means all of C has been written to DDR.
    XTime hw_ticks = dma_hls_wait_done(DMA_HLS_BASE, t_dev_start);
    const double hw_ms = xtime_to_ms(hw_ticks);
    printf("Done\n");

    // The PL wrote g_C straight to DDR: drop any stale cached copy before reading it.
    Xil_DCacheInvalidateRange((UINTPTR)g_C, sizeof(g_C));

    printf("Checking output data:\n");
    unsigned err = 0;
    for (unsigned i = 0; i < C_ELEMS; ++i) {
        if (g_C[i] != g_Cref[i]) {
            ++err;
            if (err <= 20)
                printf("Mismatch at %u: got %d expected %d\n", i, g_C[i], g_Cref[i]);
        }
    }

    if (err > 0)
        printf("TEST FAILED: %u / %u elements mismatched\n", err, C_ELEMS);
    else
        printf("TEST PASSED: DART GEMM output matches the A72 NEON reference\n");

    printf("------------------------------------\n");
    printf("Performance, %ux%ux%u int16 GEMM (%.1f M MAC):\n", GLOBAL_M, GLOBAL_K, GLOBAL_N, MACS / 1.0e6);
    printf("  SW  A72 NEON, 1 core, D-cache on : %9.3f ms   %8.3f GMAC/s\n",
           sw_best_ms, MACS / (sw_best_ms * 1.0e6));
    printf("  HW  AIE + PL (dma_hls start->done): %9.3f ms   %8.3f GMAC/s\n",
           hw_ms, MACS / (hw_ms * 1.0e6));
    printf("  Speedup HW vs SW (best SW run)    : %9.2f x\n", sw_best_ms / hw_ms);

    XTime t_program_end;
    XTime_GetTime(&t_program_end);
    printf("Total program time (incl. SW reference and check): %.3f ms\n",
           xtime_to_ms(t_program_end - t_program_start));

    return err == 0 ? 0 : -1;
}
