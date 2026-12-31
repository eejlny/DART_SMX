// Copyright (c) 2026 Jose Nunez-Yanez
// SPDX-License-Identifier: Apache-2.0
// dma_hls.cpp
//
// DART + softmax version (integ_1024, Oct 2026): the 32 C streams are gone. The AIE
// graph merges C in memory tiles and returns two row-major 128-bit streams, raw C and
// its row softmax; the scalar `mode` (AXI-Lite) selects which one goes to matC
// (0 = C, otherwise softmax). matC is now ap_uint<128>*; the bytes in DDR keep the
// same row-major layout (int16 C, or bfloat16 softmax). See read_out() below.
// The notes that follow describe the DART-only history of this file.
//
// Individually-named-port version, for PE_ROWS=1 / PE_COLS=32, mirroring
// the structure of a previously validated TEMPUS-era dma_hls kernel
// (strmOut_to_A<i>, strmOut_to_B<i>, strmInp_from_C<i>) rather than the
// array-of-streams version from earlier in this chat.
//
// WHY individual ports instead of hls::stream arrays: arrays of
// hls::stream as top-level kernel arguments have known rough edges in
// Vitis HLS's AXI4-Stream interface synthesis/bundling -- named ports are
// the safe, broadly-supported pattern for multiple independent stream
// interfaces, and it's what the validated example itself does.
//
// TRADE-OFF you're accepting with this style: the port list, the calls
// below, and the #pragma HLS INTERFACE lines are only valid for exactly
// PE_ROWS=1, PE_COLS=32. If PE_ROWS/PE_COLS change (as they did across
// the 256/512/1024 runs earlier in this chat), this file has to be
// regenerated -- there's no parametric way to express "N named ports" in
// C++ the way an array could. I generated the boilerplate lines with a
// small script rather than hand-typing 65 of them; regenerate the same
// way if the geometry changes again.
//
// CORRECTIONS vs. the previous (array-based) version of this file:
//   1. B and C ports are ap_axiu<64, 0, 0, 0> (64-bit / 4 samples per beat), matching
//      graph.h's actual plio_64_bits declarations for inB and outC (the
//      array-based version wrongly used a uniform 32-bit/2-sample packing
//      for all three ports).
//   2. No matSz_A/B/C scalar arguments -- removed on request. All loop
//      bounds come from the compile-time constants in hls_gemm_config_1024.h.
//   3. m_axi memory-side pointers now WIDEN to match each PLIO's own axis
//      beat width -- matA is now ap_uint<128>* (128-bit A PLIO), matC ap_uint<64>*, matB ap_uint<512>* (see read_B)
//      -- instead of narrow data_t* (int16_t*) pointers doing one 16-bit
//      DDR access per sample. This is a burst-efficiency change only:
//      the m_axi width and the axis/PLIO width are independent choices
//      with no requirement to match each other, but here they line up
//      with what each port function already consumes per beat (2
//      elements for A, 4 for B/C), so widening the memory pointer to
//      exactly that granularity means the compiler can move a whole beat
//      per DDR access with NO per-sample pack/unpack left in the loop
//      bodies at all -- pack2/pack4/unpack2/unpack4 in hls_gemm_config_1024.h
//      are consequently unused in this file now (kept there in case you
//      want per-sample access elsewhere). This relies on the target
//      being little-endian (true for the VE2302's Arm core): two/four
//      consecutive int16 elements in memory, reinterpreted as one
//      32-bit/64-bit word, land with element 0 in the low bits and the
//      last element in the high bits -- exactly pack2/pack4's own
//      convention -- so host.cpp's buffers need NO layout change, only
//      the kernel's own pointer type differs.
//   4. C is BACK to a single shared matC port (REVERTED, per chat): a
//      fully-parallel 32-independent-matC-pointer version was tried
//      (each tile its own m_axi bundle, same treatment as B below), and
//      it genuinely fixed the "tile 31 can't start writing until tiles
//      0-30 finish" serialization problem -- but on real hardware, the
//      combined 65 independent m_axi masters (1 A + 32 B + 32 C) were too
//      much interconnect logic to legalize/place within a single SLR
//      (VPL 30-4536 / 47-2719 placer failures). Reverted specifically to
//      give back C's 31 extra masters, since B's parallelism mattered
//      more (it fixed actual column starvation, not just write latency)
//      -- keeping B parallel, C shared, as the best available trade-off
//      between correctness-enabling concurrency and real place-and-route
//      capacity. write_C_all() is back, draining all 32 tiles through the
//      one shared matC port in sequence -- same rationale as the
//      original shared-matC design: 32 separate top-level calls would
//      mean 32 processes contending for one interface.
//   5. SUPERSEDED (Oct 2026, see read_B/distribute_B): B is now read through one
//      512-bit bundle (gmem_b) in long row-major bursts and distributed to the
//      32 columns on-chip; matB1..matB31 remain only to keep the register map.
//      Previous design, kept for reference:
//      B: each of the 32 columns has its OWN dedicated matB0..matB31
//      pointer, each on its own distinct m_axi bundle (gmem_b0..gmem_b31).
//      Because each column owns a genuinely independent AXI master -- not
//      a shared resource -- there is no contention to avoid, so
//      stream_B_col() is called directly, once per column, straight in
//      the DATAFLOW region. This lets the NoC/interconnect actually
//      service many concurrent DDR reads instead of serializing them
//      through one master's issue rate, and removes the need for the
//      earlier beat-level interleaving trick entirely -- each column's
//      process runs as genuine, independent hardware concurrency, so a
//      simple per-column sequential fill (stream_B_col) is sufficient;
//      it doesn't need to interleave with the OTHER columns' processes
//      itself, because they're already running concurrently at the
//      process level.
//      Host-side note (B only now, C is back to a single pointer): the
//      32 matB0..matB31 pointers do NOT need to be physically separate
//      buffers -- passing the SAME underlying B array's address for all
//      32 kernel arguments is fine and simplest, since each column's own
//      index math already selects only its own slice; giving each its
//      own m_axi bundle is what lets the interconnect parallelize the
//      resulting reads, independent of whether the underlying data is
//      one buffer or many.
//
//   Total DATAFLOW processes: 34 (1 A read, 32 independent B-column reads
//   -- each stream_B_col() called directly, each its own process and its
//   own m_axi bundle -- and 1 C-write process, write_C_all(), draining
//   all 32 tiles through the single shared matC/gmem_c bundle in
//   sequence). 34 independent m_axi bundles total (1 A + 32 B), C
//   sharing just one (gmem_c) across all 32 tiles.
//
// UNVERIFIED, same as before: PLIO packing byte/sample order, TLAST
// framing convention (see hls_gemm_config_1024.h), and no real Vitis
// HLS/aiecompiler run against this file -- only a stub-header syntax
// check (see chat).

#include "hls_gemm_config_1024.h"

namespace {

// --- A: one physical PE row --------------------------------------------
// Streams the full BLOCK_M x GLOBAL_K row-major strip for each row-block,
// once per block. No K-chunking, no retiling -- matA_buf's on-chip tiling
// descriptor consumes this exactly as-is. matA is word-addressed (one
// ap_uint<128> == 8 int16 samples == exactly one ap_axiu<128, 0, 0, 0> beat, to match
// the 128-bit A PLIO), so each
// loop iteration moves one full beat with no packing step.
void stream_A_port(
    const ap_uint<128> *matA,
    hls::stream<ap_axiu<128, 0, 0, 0>> &port,
    unsigned pr
) {
    static_assert(GLOBAL_K % 8 == 0, "A rows must be whole 128-bit words");
    constexpr unsigned WORDS_PER_ROW = GLOBAL_K / 8;   // 128-bit words (8 int16)
    // The (row-block, row, word) order is linear in matA, so one flat loop gives the
    // same addresses and TLAST. The former 3-deep nest put its counter chain
    // (compare, select, add) on the critical path at 300 MHz.
    constexpr unsigned A_WORDS = BLOCKS_PER_PE_ROW * BLOCK_M * WORDS_PER_ROW;
    const unsigned base = pr * A_WORDS;

    for (unsigned i = 0; i < A_WORDS; ++i) {
#pragma HLS PIPELINE II=1
        ap_axiu<128, 0, 0, 0> beat;
        beat.data = matA[base + i];
        beat.keep = -1;   // all bytes valid: Vitis 2024.2 leaves keep and strb undefined
        beat.strb = -1;   // if they are not set, and the AIE array then gets no data
        beat.last = (i == A_WORDS - 1) ? 1 : 0;
        port.write(beat);
    }
}

// --- B: all 32 PE columns ----------------------------------------------
// Streams the full GLOBAL_K x BLOCK_N tile-contiguous slice for EVERY
// column -- REDELIVERED
// once per row-block of A (BLOCKS_PER_PE_ROW times total), because B is
// NOT cached on-chip in this build (no matB_buf memory-tile -- confirmed:
// this hardware still feeds B straight from PLIO to the kernel's window
// each time, same as the pre-memory-tile design). Without an on-chip
// cache, every row-block of A the AIE tile processes needs its own fresh
// delivery of this column's B data from DRAM -- there is no way around
// that redelivery without adding the on-chip caching back.
//
// One read_B + distribute_B pair inside dma_hls()'s DATAFLOW region feeds all 32
// columns (see below; file header point 5 describes the earlier per-column ports).
// Per-column beat order within one redelivery (k_t outer, n_t inner, kk
// then w fastest) is unchanged from the single-delivery version, matching
// the kernel's own window-read order.
// Number of dummy beats appended after the last real B beat of each column.
// Hardware finding (TE0950, Oct 2026): the final 16 bytes (two 64-bit beats) of the
// LAST B window of every column never reached the tile's data memory, so the last B
// fill never completed (B-full token never released, every core hung one invocation
// short). Pushing extra beats behind the real data flushes them through. The extra
// beats are absorbed by the B S2MM channel's next BD (the chain wraps to its first
// buffer after the last window), so they do not block this process. Zero payload;
// TLAST moves to the final pad beat.
constexpr unsigned B_TAIL_PAD_BEATS = 4;

// B is read through ONE 512-bit m_axi port in long bursts instead of 32 single-beat
// ports. One B row (GLOBAL_N int16) holds exactly one BLOCK_N segment for every
// column (GLOBAL_N == PE_COLS * BLOCK_N), and B is row-major, so each redelivery
// is a single sequential read of the whole matrix: every 64-byte DDR access is
// fully used (a 16-byte single-beat read wasted most of one).
//   read_B       streams the 512-bit beats, GLOBAL_K * B_ROW_BEATS per redelivery.
//   distribute_B collects NATIVE_K rows (one k_t group) into a per-column LUTRAM
//                buffer, double-buffered, and emits each column's segments in the
//                kernel's window order (n_t, then kk, then w) on all 32 ports at once
//                while the next group is loaded.
static_assert(NATIVE_N == 8, "B tiles are 128 bits (NATIVE_N == 8 int16)");
static_assert(BLOCKS_PER_PE_COL == 1 && AIE_COLS == PE_COLS, "one B column block per port");
static_assert(32 % BLOCK_N == 0, "a 512-bit beat must hold whole column segments");

typedef ap_uint<16 * BLOCK_N> bseg_t;                               // one row of one column
typedef ap_axiu<64, 0, 0, 0> bbeat_t;
constexpr unsigned B_ROW_BEATS     = GLOBAL_N / 32;                  // 512-bit beats per B row
constexpr unsigned B_COLS_PER_BEAT = 32 / BLOCK_N;
constexpr unsigned B_GROUP_BEATS   = NATIVE_K * B_ROW_BEATS;         // beats per k_t group
constexpr unsigned B_EMIT_BEATS    = N_TILES_TOTAL * NATIVE_K * 2;   // 64-bit beats per column per group
constexpr unsigned B_GROUPS        = BLOCKS_PER_PE_ROW * K_TILES_TOTAL;
static_assert(B_EMIT_BEATS <= B_GROUP_BEATS, "emission must fit in one group load");

void read_B(const ap_uint<512> *matB, hls::stream<ap_uint<512> > &beats) {
    constexpr unsigned BEATS = GLOBAL_K * B_ROW_BEATS;
    for (unsigned redeliver = 0; redeliver < BLOCKS_PER_PE_ROW; ++redeliver) {
        for (unsigned i = 0; i < BEATS; ++i) {
#pragma HLS PIPELINE II=1
            beats.write(matB[i]);
        }
    }
}

#define B_PORT_PARAM(p) hls::stream<bbeat_t> &port##p,
#define B_PORT_WRITE(p) port##p.write(out[p]);
#define B_PORTS(X) \
    X(0) X(1) X(2) X(3) X(4) X(5) X(6) X(7) X(8) X(9) X(10) X(11) X(12) X(13) X(14) X(15) \
    X(16) X(17) X(18) X(19) X(20) X(21) X(22) X(23) X(24) X(25) X(26) X(27) X(28) X(29) X(30) X(31)

void distribute_B(hls::stream<ap_uint<512> > &beats, B_PORTS(B_PORT_PARAM) int /*unused*/) {
    // buf[pc][half * NATIVE_K + kk]: row kk of column pc's segment, two group halves.
    bseg_t buf[PE_COLS][2 * NATIVE_K];
#pragma HLS ARRAY_PARTITION variable=buf type=complete dim=1
#pragma HLS BIND_STORAGE variable=buf type=ram_s2p impl=lutram

    // Iteration g loads group g (if any) and emits group g - 1 (if any).
    for (unsigned g = 0; g <= B_GROUPS; ++g) {
        const unsigned load_half = g & 1;
        const unsigned emit_half = load_half ^ 1;
        for (unsigned i = 0; i < B_GROUP_BEATS; ++i) {
#pragma HLS PIPELINE II=1
#pragma HLS DEPENDENCE variable=buf type=inter false
            if (g < B_GROUPS) {
                ap_uint<512> v = beats.read();
                const unsigned kk = i / B_ROW_BEATS;
                const unsigned col0 = (i % B_ROW_BEATS) * B_COLS_PER_BEAT;
                for (unsigned c = 0; c < B_COLS_PER_BEAT; ++c) {
#pragma HLS UNROLL
                    buf[col0 + c][load_half * NATIVE_K + kk] =
                        v.range(16 * BLOCK_N * (c + 1) - 1, 16 * BLOCK_N * c);
                }
            }
            if (g > 0 && i < B_EMIT_BEATS) {
                const unsigned n_t = i / (NATIVE_K * 2);
                const unsigned kk  = (i / 2) % NATIVE_K;
                const unsigned w   = i % 2;
                bbeat_t out[PE_COLS];
                for (unsigned pc = 0; pc < PE_COLS; ++pc) {
#pragma HLS UNROLL
                    bseg_t seg = buf[pc][emit_half * NATIVE_K + kk];
                    out[pc].data = seg.range(128 * n_t + 64 * w + 63, 128 * n_t + 64 * w);
                    out[pc].keep = -1;
                    out[pc].strb = -1;
                    out[pc].last = 0;
                }
                B_PORTS(B_PORT_WRITE)
            }
        }
    }

    // Tail padding (see B_TAIL_PAD_BEATS above); TLAST on the very last beat.
    for (unsigned pad = 0; pad < B_TAIL_PAD_BEATS; ++pad) {
#pragma HLS PIPELINE II=1
        bbeat_t out[PE_COLS];
        for (unsigned pc = 0; pc < PE_COLS; ++pc) {
#pragma HLS UNROLL
            out[pc].data = 0;
            out[pc].keep = -1;
            out[pc].strb = -1;
            out[pc].last = (pad == B_TAIL_PAD_BEATS - 1) ? 1 : 0;
        }
        B_PORTS(B_PORT_WRITE)
    }
}

// --- Output: DART C or softmax, selected by `mode` ------------------------------
// The AIE graph (integ_1024) collects the 32 DART C windows of each 64-row block
// in a memory tile and sends two row-major 128-bit streams to the PL:
//   strmInp_from_C : C (int16, low 16 bits of the int32 sum), straight from the memory tile
//   strmInp_from_S : row softmax of C (bfloat16 bits), from the softmax kernel
// Both streams always carry the whole GLOBAL_M x GLOBAL_N matrix, in the same row-major
// order as matC in DDR. mode selects which one is written to matC:
//   mode == 0 : DART C        mode != 0 : softmax
// The other stream is still read and discarded; if it were left unread it would
// back-pressure the AIE (the c_all memory tile releases a block only after both of
// its readers are done) and the graph would stall.
constexpr unsigned OUT_WORDS = GLOBAL_M * GLOBAL_N / 8;   // 128-bit words (8 x 16 bit)

typedef ap_axiu<128, 0, 0, 0> obeat_t;

// Reads every beat of one AIE output stream; forwards it to the writer only if this
// stream is the one selected by mode (is_smax: this is the softmax stream).
void read_out(hls::stream<obeat_t> &port, hls::stream<ap_uint<128> > &fifo,
              unsigned mode, bool is_smax) {
    const bool keep = ((mode != 0) == is_smax);
    for (unsigned i = 0; i < OUT_WORDS; ++i) {
#pragma HLS PIPELINE II=1
        const ap_uint<128> d = port.read().data;
        if (keep) {
            fifo.write(d);
        }
    }
}

// One flat loop so HLS infers long bursts on gmem_c.
void write_out(ap_uint<128> *matC, hls::stream<ap_uint<128> > &cfifo,
               hls::stream<ap_uint<128> > &sfifo, unsigned mode) {
    const bool smax = (mode != 0);
    for (unsigned i = 0; i < OUT_WORDS; ++i) {
#pragma HLS PIPELINE II=1
        matC[i] = smax ? sfifo.read() : cfifo.read();
    }
}

} // namespace

extern "C" void dma_hls(
    const ap_uint<128> *matA,
    const ap_uint<512> *matB0,
    const ap_uint<512> *matB1,
    const ap_uint<512> *matB2,
    const ap_uint<512> *matB3,
    const ap_uint<512> *matB4,
    const ap_uint<512> *matB5,
    const ap_uint<512> *matB6,
    const ap_uint<512> *matB7,
    const ap_uint<512> *matB8,
    const ap_uint<512> *matB9,
    const ap_uint<512> *matB10,
    const ap_uint<512> *matB11,
    const ap_uint<512> *matB12,
    const ap_uint<512> *matB13,
    const ap_uint<512> *matB14,
    const ap_uint<512> *matB15,
    const ap_uint<512> *matB16,
    const ap_uint<512> *matB17,
    const ap_uint<512> *matB18,
    const ap_uint<512> *matB19,
    const ap_uint<512> *matB20,
    const ap_uint<512> *matB21,
    const ap_uint<512> *matB22,
    const ap_uint<512> *matB23,
    const ap_uint<512> *matB24,
    const ap_uint<512> *matB25,
    const ap_uint<512> *matB26,
    const ap_uint<512> *matB27,
    const ap_uint<512> *matB28,
    const ap_uint<512> *matB29,
    const ap_uint<512> *matB30,
    const ap_uint<512> *matB31,
    ap_uint<128> *matC,
    unsigned mode,


    hls::stream<ap_axiu<128, 0, 0, 0>> &strmOut_to_A0,

    hls::stream<ap_axiu<64, 0, 0, 0>> &strmOut_to_B0,
    hls::stream<ap_axiu<64, 0, 0, 0>> &strmOut_to_B1,
    hls::stream<ap_axiu<64, 0, 0, 0>> &strmOut_to_B2,
    hls::stream<ap_axiu<64, 0, 0, 0>> &strmOut_to_B3,
    hls::stream<ap_axiu<64, 0, 0, 0>> &strmOut_to_B4,
    hls::stream<ap_axiu<64, 0, 0, 0>> &strmOut_to_B5,
    hls::stream<ap_axiu<64, 0, 0, 0>> &strmOut_to_B6,
    hls::stream<ap_axiu<64, 0, 0, 0>> &strmOut_to_B7,
    hls::stream<ap_axiu<64, 0, 0, 0>> &strmOut_to_B8,
    hls::stream<ap_axiu<64, 0, 0, 0>> &strmOut_to_B9,
    hls::stream<ap_axiu<64, 0, 0, 0>> &strmOut_to_B10,
    hls::stream<ap_axiu<64, 0, 0, 0>> &strmOut_to_B11,
    hls::stream<ap_axiu<64, 0, 0, 0>> &strmOut_to_B12,
    hls::stream<ap_axiu<64, 0, 0, 0>> &strmOut_to_B13,
    hls::stream<ap_axiu<64, 0, 0, 0>> &strmOut_to_B14,
    hls::stream<ap_axiu<64, 0, 0, 0>> &strmOut_to_B15,
    hls::stream<ap_axiu<64, 0, 0, 0>> &strmOut_to_B16,
    hls::stream<ap_axiu<64, 0, 0, 0>> &strmOut_to_B17,
    hls::stream<ap_axiu<64, 0, 0, 0>> &strmOut_to_B18,
    hls::stream<ap_axiu<64, 0, 0, 0>> &strmOut_to_B19,
    hls::stream<ap_axiu<64, 0, 0, 0>> &strmOut_to_B20,
    hls::stream<ap_axiu<64, 0, 0, 0>> &strmOut_to_B21,
    hls::stream<ap_axiu<64, 0, 0, 0>> &strmOut_to_B22,
    hls::stream<ap_axiu<64, 0, 0, 0>> &strmOut_to_B23,
    hls::stream<ap_axiu<64, 0, 0, 0>> &strmOut_to_B24,
    hls::stream<ap_axiu<64, 0, 0, 0>> &strmOut_to_B25,
    hls::stream<ap_axiu<64, 0, 0, 0>> &strmOut_to_B26,
    hls::stream<ap_axiu<64, 0, 0, 0>> &strmOut_to_B27,
    hls::stream<ap_axiu<64, 0, 0, 0>> &strmOut_to_B28,
    hls::stream<ap_axiu<64, 0, 0, 0>> &strmOut_to_B29,
    hls::stream<ap_axiu<64, 0, 0, 0>> &strmOut_to_B30,
    hls::stream<ap_axiu<64, 0, 0, 0>> &strmOut_to_B31,

    hls::stream<ap_axiu<128, 0, 0, 0>> &strmInp_from_C,
    hls::stream<ap_axiu<128, 0, 0, 0>> &strmInp_from_S
) {
#pragma HLS INTERFACE m_axi     port=matA offset=slave bundle=gmem_a depth=(GLOBAL_M*GLOBAL_K)/8
// B ports: matB0 is the only B pointer read (long bursts, see read_B). matB1..31
// stay as arguments on the same bundle so the control register map and the host
// code are unchanged; the host passes the same B address to all 32.
#pragma HLS INTERFACE m_axi     port=matB0 offset=slave bundle=gmem_b depth=(GLOBAL_K*GLOBAL_N)/32 max_read_burst_length=64 num_read_outstanding=8
#pragma HLS INTERFACE m_axi     port=matB1 offset=slave bundle=gmem_b depth=(GLOBAL_K*GLOBAL_N)/32
#pragma HLS INTERFACE m_axi     port=matB2 offset=slave bundle=gmem_b depth=(GLOBAL_K*GLOBAL_N)/32
#pragma HLS INTERFACE m_axi     port=matB3 offset=slave bundle=gmem_b depth=(GLOBAL_K*GLOBAL_N)/32
#pragma HLS INTERFACE m_axi     port=matB4 offset=slave bundle=gmem_b depth=(GLOBAL_K*GLOBAL_N)/32
#pragma HLS INTERFACE m_axi     port=matB5 offset=slave bundle=gmem_b depth=(GLOBAL_K*GLOBAL_N)/32
#pragma HLS INTERFACE m_axi     port=matB6 offset=slave bundle=gmem_b depth=(GLOBAL_K*GLOBAL_N)/32
#pragma HLS INTERFACE m_axi     port=matB7 offset=slave bundle=gmem_b depth=(GLOBAL_K*GLOBAL_N)/32
#pragma HLS INTERFACE m_axi     port=matB8 offset=slave bundle=gmem_b depth=(GLOBAL_K*GLOBAL_N)/32
#pragma HLS INTERFACE m_axi     port=matB9 offset=slave bundle=gmem_b depth=(GLOBAL_K*GLOBAL_N)/32
#pragma HLS INTERFACE m_axi     port=matB10 offset=slave bundle=gmem_b depth=(GLOBAL_K*GLOBAL_N)/32
#pragma HLS INTERFACE m_axi     port=matB11 offset=slave bundle=gmem_b depth=(GLOBAL_K*GLOBAL_N)/32
#pragma HLS INTERFACE m_axi     port=matB12 offset=slave bundle=gmem_b depth=(GLOBAL_K*GLOBAL_N)/32
#pragma HLS INTERFACE m_axi     port=matB13 offset=slave bundle=gmem_b depth=(GLOBAL_K*GLOBAL_N)/32
#pragma HLS INTERFACE m_axi     port=matB14 offset=slave bundle=gmem_b depth=(GLOBAL_K*GLOBAL_N)/32
#pragma HLS INTERFACE m_axi     port=matB15 offset=slave bundle=gmem_b depth=(GLOBAL_K*GLOBAL_N)/32
#pragma HLS INTERFACE m_axi     port=matB16 offset=slave bundle=gmem_b depth=(GLOBAL_K*GLOBAL_N)/32
#pragma HLS INTERFACE m_axi     port=matB17 offset=slave bundle=gmem_b depth=(GLOBAL_K*GLOBAL_N)/32
#pragma HLS INTERFACE m_axi     port=matB18 offset=slave bundle=gmem_b depth=(GLOBAL_K*GLOBAL_N)/32
#pragma HLS INTERFACE m_axi     port=matB19 offset=slave bundle=gmem_b depth=(GLOBAL_K*GLOBAL_N)/32
#pragma HLS INTERFACE m_axi     port=matB20 offset=slave bundle=gmem_b depth=(GLOBAL_K*GLOBAL_N)/32
#pragma HLS INTERFACE m_axi     port=matB21 offset=slave bundle=gmem_b depth=(GLOBAL_K*GLOBAL_N)/32
#pragma HLS INTERFACE m_axi     port=matB22 offset=slave bundle=gmem_b depth=(GLOBAL_K*GLOBAL_N)/32
#pragma HLS INTERFACE m_axi     port=matB23 offset=slave bundle=gmem_b depth=(GLOBAL_K*GLOBAL_N)/32
#pragma HLS INTERFACE m_axi     port=matB24 offset=slave bundle=gmem_b depth=(GLOBAL_K*GLOBAL_N)/32
#pragma HLS INTERFACE m_axi     port=matB25 offset=slave bundle=gmem_b depth=(GLOBAL_K*GLOBAL_N)/32
#pragma HLS INTERFACE m_axi     port=matB26 offset=slave bundle=gmem_b depth=(GLOBAL_K*GLOBAL_N)/32
#pragma HLS INTERFACE m_axi     port=matB27 offset=slave bundle=gmem_b depth=(GLOBAL_K*GLOBAL_N)/32
#pragma HLS INTERFACE m_axi     port=matB28 offset=slave bundle=gmem_b depth=(GLOBAL_K*GLOBAL_N)/32
#pragma HLS INTERFACE m_axi     port=matB29 offset=slave bundle=gmem_b depth=(GLOBAL_K*GLOBAL_N)/32
#pragma HLS INTERFACE m_axi     port=matB30 offset=slave bundle=gmem_b depth=(GLOBAL_K*GLOBAL_N)/32
#pragma HLS INTERFACE m_axi     port=matB31 offset=slave bundle=gmem_b depth=(GLOBAL_K*GLOBAL_N)/32
#pragma HLS INTERFACE m_axi     port=matC offset=slave bundle=gmem_c depth=(GLOBAL_M*GLOBAL_N)/8 max_write_burst_length=256

#pragma HLS INTERFACE s_axilite port=matA bundle=control
#pragma HLS INTERFACE s_axilite port=matB0 bundle=control
#pragma HLS INTERFACE s_axilite port=matB1 bundle=control
#pragma HLS INTERFACE s_axilite port=matB2 bundle=control
#pragma HLS INTERFACE s_axilite port=matB3 bundle=control
#pragma HLS INTERFACE s_axilite port=matB4 bundle=control
#pragma HLS INTERFACE s_axilite port=matB5 bundle=control
#pragma HLS INTERFACE s_axilite port=matB6 bundle=control
#pragma HLS INTERFACE s_axilite port=matB7 bundle=control
#pragma HLS INTERFACE s_axilite port=matB8 bundle=control
#pragma HLS INTERFACE s_axilite port=matB9 bundle=control
#pragma HLS INTERFACE s_axilite port=matB10 bundle=control
#pragma HLS INTERFACE s_axilite port=matB11 bundle=control
#pragma HLS INTERFACE s_axilite port=matB12 bundle=control
#pragma HLS INTERFACE s_axilite port=matB13 bundle=control
#pragma HLS INTERFACE s_axilite port=matB14 bundle=control
#pragma HLS INTERFACE s_axilite port=matB15 bundle=control
#pragma HLS INTERFACE s_axilite port=matB16 bundle=control
#pragma HLS INTERFACE s_axilite port=matB17 bundle=control
#pragma HLS INTERFACE s_axilite port=matB18 bundle=control
#pragma HLS INTERFACE s_axilite port=matB19 bundle=control
#pragma HLS INTERFACE s_axilite port=matB20 bundle=control
#pragma HLS INTERFACE s_axilite port=matB21 bundle=control
#pragma HLS INTERFACE s_axilite port=matB22 bundle=control
#pragma HLS INTERFACE s_axilite port=matB23 bundle=control
#pragma HLS INTERFACE s_axilite port=matB24 bundle=control
#pragma HLS INTERFACE s_axilite port=matB25 bundle=control
#pragma HLS INTERFACE s_axilite port=matB26 bundle=control
#pragma HLS INTERFACE s_axilite port=matB27 bundle=control
#pragma HLS INTERFACE s_axilite port=matB28 bundle=control
#pragma HLS INTERFACE s_axilite port=matB29 bundle=control
#pragma HLS INTERFACE s_axilite port=matB30 bundle=control
#pragma HLS INTERFACE s_axilite port=matB31 bundle=control
#pragma HLS INTERFACE s_axilite port=matC bundle=control
#pragma HLS INTERFACE s_axilite port=mode bundle=control

#pragma HLS INTERFACE axis      port=strmOut_to_A0

#pragma HLS INTERFACE axis      port=strmOut_to_B0
#pragma HLS INTERFACE axis      port=strmOut_to_B1
#pragma HLS INTERFACE axis      port=strmOut_to_B2
#pragma HLS INTERFACE axis      port=strmOut_to_B3
#pragma HLS INTERFACE axis      port=strmOut_to_B4
#pragma HLS INTERFACE axis      port=strmOut_to_B5
#pragma HLS INTERFACE axis      port=strmOut_to_B6
#pragma HLS INTERFACE axis      port=strmOut_to_B7
#pragma HLS INTERFACE axis      port=strmOut_to_B8
#pragma HLS INTERFACE axis      port=strmOut_to_B9
#pragma HLS INTERFACE axis      port=strmOut_to_B10
#pragma HLS INTERFACE axis      port=strmOut_to_B11
#pragma HLS INTERFACE axis      port=strmOut_to_B12
#pragma HLS INTERFACE axis      port=strmOut_to_B13
#pragma HLS INTERFACE axis      port=strmOut_to_B14
#pragma HLS INTERFACE axis      port=strmOut_to_B15
#pragma HLS INTERFACE axis      port=strmOut_to_B16
#pragma HLS INTERFACE axis      port=strmOut_to_B17
#pragma HLS INTERFACE axis      port=strmOut_to_B18
#pragma HLS INTERFACE axis      port=strmOut_to_B19
#pragma HLS INTERFACE axis      port=strmOut_to_B20
#pragma HLS INTERFACE axis      port=strmOut_to_B21
#pragma HLS INTERFACE axis      port=strmOut_to_B22
#pragma HLS INTERFACE axis      port=strmOut_to_B23
#pragma HLS INTERFACE axis      port=strmOut_to_B24
#pragma HLS INTERFACE axis      port=strmOut_to_B25
#pragma HLS INTERFACE axis      port=strmOut_to_B26
#pragma HLS INTERFACE axis      port=strmOut_to_B27
#pragma HLS INTERFACE axis      port=strmOut_to_B28
#pragma HLS INTERFACE axis      port=strmOut_to_B29
#pragma HLS INTERFACE axis      port=strmOut_to_B30
#pragma HLS INTERFACE axis      port=strmOut_to_B31

#pragma HLS INTERFACE axis      port=strmInp_from_C
#pragma HLS INTERFACE axis      port=strmInp_from_S

#pragma HLS INTERFACE s_axilite port=return  bundle=control

#pragma HLS DATAFLOW
    // 6 processes in this DATAFLOW region: one A read, one bursting B read plus one
    // B distributor (see read_B), two output-stream readers and one DDR writer
    // (see read_out()).
    stream_A_port(matA, strmOut_to_A0, 0);

    // B: one bursting reader and one distributor feeding all 32 columns.
    hls::stream<ap_uint<512> > b_beats("b_beats");
#pragma HLS STREAM variable=b_beats depth=64
    read_B(matB0, b_beats);
    distribute_B(b_beats,
                 strmOut_to_B0,
                 strmOut_to_B1,
                 strmOut_to_B2,
                 strmOut_to_B3,
                 strmOut_to_B4,
                 strmOut_to_B5,
                 strmOut_to_B6,
                 strmOut_to_B7,
                 strmOut_to_B8,
                 strmOut_to_B9,
                 strmOut_to_B10,
                 strmOut_to_B11,
                 strmOut_to_B12,
                 strmOut_to_B13,
                 strmOut_to_B14,
                 strmOut_to_B15,
                 strmOut_to_B16,
                 strmOut_to_B17,
                 strmOut_to_B18,
                 strmOut_to_B19,
                 strmOut_to_B20,
                 strmOut_to_B21,
                 strmOut_to_B22,
                 strmOut_to_B23,
                 strmOut_to_B24,
                 strmOut_to_B25,
                 strmOut_to_B26,
                 strmOut_to_B27,
                 strmOut_to_B28,
                 strmOut_to_B29,
                 strmOut_to_B30,
                 strmOut_to_B31,
                 0);

    // Output: DART C (mode == 0) or softmax (mode != 0) to matC; the other stream
    // is drained. See the comment above read_out().
    hls::stream<ap_uint<128> > cfifo("cfifo"), sfifo("sfifo");
#pragma HLS STREAM variable=cfifo depth=64
#pragma HLS STREAM variable=sfifo depth=64
    read_out(strmInp_from_C, cfifo, mode, false);
    read_out(strmInp_from_S, sfifo, mode, true);
    write_out(matC, cfifo, sfifo, mode);
}
