# Copyright (c) 2026 Jose Nunez-Yanez
# SPDX-License-Identifier: Apache-2.0
# DART 1024 + softmax bare-metal host (A72 core 0), Vitis 2024.2 toolchain, same flags
# and libraries as the kopt_256_300 host, built against the integ_1024 AIE build
# (graph headers and the generated aie_control.cpp).
BSP   ?= /mnt/tmp/workspace_2026_rc/aie_a2z_pfm_ve2302_1024/export/aie_a2z_pfm_ve2302_1024/sw/standalone_psv_cortexa72_0
GNU   ?= /tools/Xilinx/Vitis/2024.2/gnu/aarch64/lin/aarch64-none/bin
AIET  ?= /tools/Xilinx/Vitis/2024.2/aietools
AIE   ?= ../../integ_1024
CTRL  ?= $(AIE)/build/Work/ps/c_rts/aie_control.cpp
CXX    = $(GNU)/aarch64-none-elf-g++
CC     = $(GNU)/aarch64-none-elf-gcc
FLAGS  = -O2 -DSDT -DARMA72_EL3 -specs=$(BSP)/Xilinx.spec -I$(BSP)/include
CXXFLAGS = $(FLAGS) -I$(AIET)/include -I$(AIE) -U__clang__
LDFLAGS  = -Wl,-T,lscript.ld -L$(BSP)/lib -L$(AIET)/lib/aarchnone64.o \
           -Wl,--start-group,-lxilstandalone,-lxiltimer,-lxil,-lgcc,-lc,-lm,-lstdc++,-ladf_api,--end-group

build/dart_app_component.elf: build/main.o build/aie_control.o build/gemm_a72.o lscript.ld
	$(CXX) $(FLAGS) -o $@ build/main.o build/aie_control.o build/gemm_a72.o $(LDFLAGS)

build/main.o: main.cpp $(AIE)/graph.h $(AIE)/graph.cpp $(AIE)/kernels.h $(AIE)/config.h | build
	$(CXX) $(CXXFLAGS) -c $< -o $@

build/aie_control.o: $(CTRL) | build
	$(CXX) $(CXXFLAGS) -c $< -o $@

build/gemm_a72.o: gemm_a72.S | build
	$(CC) $(FLAGS) -c $< -o $@

build:
	mkdir -p build
