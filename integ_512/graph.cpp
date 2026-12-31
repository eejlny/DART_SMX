// Copyright (c) 2026 Jose Nunez-Yanez
// SPDX-License-Identifier: Apache-2.0
// Top-level AIE compile unit: instantiates the graph and provides the
// x86sim/AIE-simulator entry point.
//
// IMPORTANT: this file -- not matmult.cc, and not graph.h directly -- is
// what you point the AI Engine compiler at (v++ -c --mode aie ... graph.cpp,
// or the equivalent in your AI Engine Component project's "Top File" /
// source settings). input_window<T>/output_window<T> only become complete
// types once they are actually wired into a connect<window<N>>(...) call
// inside a compiled graph -- the window size is injected by the graph
// compiler. Compiling a kernel .cc file (matmult.cc) on its own, without
// going through this graph, leaves input_window<T> as an incomplete type
// and produces errors like:
//   error: implicit instantiation of undefined template 'input_window<short>'
// even after fixing the int16/int32 type-alias issue, because the two
// problems are unrelated: one is about which type alias to use, the other
// is about which file you actually compile.

#include "graph.h"

MatMultGraph mm_graph;

#if defined(__AIESIM__) || defined(__X86SIM__)
int main(void) {
    mm_graph.init();
    mm_graph.run(1);
    mm_graph.end();
    return 0;
}
#endif
