# Copyright (c) 2026 Jose Nunez-Yanez
# SPDX-License-Identifier: Apache-2.0
# Row softmax for DART output on TE0950 (VE2302)
#   make all ROW_N=256 ROWS_PER_CALL=4     gen + compile + aiesim + check + timing

PLATFORM      ?= ../../DART/platform/base_pfm_ve2302/base_pfm_ve2302.xpfm
ROW_N         ?= 256
ROWS_PER_CALL ?= 4
NROWS         ?= 128

# One --aie.Xpreproc per define: v++ 2024.2 splits a quoted list at the spaces.
DEFS := -DROW_N=$(ROW_N) -DROWS_PER_CALL=$(ROWS_PER_CALL) -DNROWS=$(NROWS)

.PHONY: all gen aiecom aiesim check clean

all: gen aiecom aiesim check

gen:
	mkdir -p data && python3 softmax_ref.py gen $(ROW_N) $(NROWS)

aiecom:
	v++ -c --mode aie --target=hw --platform=$(PLATFORM) --config=aie.cfg \
	    $(addprefix --aie.Xpreproc=,$(DEFS)) \
	    src/app.cpp > aiecom.log 2>&1 || (grep -iE 'error' aiecom.log | head -20; false)

aiesim:
	aiesimulator --pkg-dir=./Work --input-dir=./ --output-dir=./aiesimulator_output --profile > aiesim.log 2>&1
	grep -E 'Total Simulation time' aiesim.log

check:
	python3 softmax_ref.py check $(ROW_N) $(NROWS) aiesimulator_output/data/out_aie.txt
	python3 timing.py $(ROW_N) $(ROWS_PER_CALL)

clean:
	rm -rf Work libadf.a aiesimulator_output *.log .Xil pl_sample_counts* *.json *.csv *.db .AIE_SIM_CMD_LINE_OPTIONS ISS_RPC_SERVER_PORT
