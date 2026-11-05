# DART 512 Linux host (PetaLinux on the TE0950, A72), Vitis 2024.2 toolchain to match
# the 2024.2 libadf_api.a. Same sources as ../app (main.cpp ported to Linux, the
# generated aie_control.cpp, gemm_a72.S), linked statically so it does not depend on
# the board's 2024.1 libraries. The AIE driver is built here from the Vitis sources with
# the Linux (/dev/aie0) backend: aienginev2 v3.6, the same version as the bare-metal BSP
# (v3.5 from 2024.2 lacks XAie_GetTileTypefromLoc etc. that this libadf_api calls).
VITIS ?= /tools/Xilinx/Vitis/2024.2
GNU   ?= $(VITIS)/gnu/aarch64/lin/aarch64-linux/bin
AIET  ?= $(VITIS)/aietools
XAIE  ?= /tools/Xilinx/2025.2/Vitis/data/embeddedsw/XilinxProcessorIPLib/drivers/aienginev2_v3_6/src
AIE   ?= ../aie
APP   ?= ../app
CTRL  ?= $(AIE)/build/Work/ps/c_rts/aie_control.cpp
CXX    = $(GNU)/aarch64-linux-gnu-g++
CC     = $(GNU)/aarch64-linux-gnu-gcc
AR     = $(GNU)/aarch64-linux-gnu-ar

XAIE_SRCS := $(shell find $(XAIE) -name '*.c')
XAIE_OBJS := $(patsubst $(XAIE)/%.c,build/xaiengine/%.o,$(XAIE_SRCS))
XAIE_INC  := $(addprefix -I,$(shell find $(XAIE) -type d))

FLAGS    = -O2
# Applications see the driver in its installed layout (xaiengine.h + xaiengine/*.h),
# staged in build/include; the driver sources use their own tree.
CXXFLAGS = $(FLAGS) -D__AIELINUX__ -Ibuild/include -I$(AIET)/include -I$(AIE) -I$(APP)
SHIMFLAGS = $(FLAGS) -D__AIELINUX__ -Ibuild/include
CFLAGS   = $(FLAGS) -D__AIELINUX__ -std=c11 -D_POSIX_C_SOURCE=200809 -D_DEFAULT_SOURCE $(XAIE_INC)
LDFLAGS  = -static -Wl,--wrap=XAie_CfgInitialize -L$(AIET)/lib/aarch64.o \
           -Wl,--start-group,-ladf_api,build/libxaiengine.a,--end-group -lpthread

# Copy build/dart_linux.elf and build/aie_work/ to the board side by side.
all: build/dart_linux.elf aie_work

build/dart_linux.elf: build/main.o build/aie_control.o build/gemm_a72.o build/aie_linux_shim.o build/libxaiengine.a
	$(CXX) $(FLAGS) -o $@ build/main.o build/aie_control.o build/gemm_a72.o build/aie_linux_shim.o $(LDFLAGS)

# Core ELFs loaded by mm_graph.init() on every run (<work>/aie/<c>_<r>/Release/<c>_<r>).
WORK := $(AIE)/build/Work
aie_work: | build
	rm -rf build/aie_work
	cd $(WORK) && for e in aie/*/Release/*; do \
	  case $$e in */Release/[0-9]*_[0-9]*) [ "$${e##*/}" = "$$(basename $$(dirname $$(dirname $$e)))" ] && \
	    mkdir -p $(CURDIR)/build/aie_work/$$(dirname $$e) && cp $$e $(CURDIR)/build/aie_work/$$e;; esac; done
	@echo "staged $$(find build/aie_work -type f | wc -l) core ELFs in build/aie_work"

build/main.o: main.cpp $(AIE)/graph.h $(AIE)/graph.cpp $(AIE)/kernels.h $(APP)/gemm_a72.h build/include/xaiengine.h
	$(CXX) $(CXXFLAGS) -c $< -o $@

# __PS_INIT_AIE__: init() loads the core ELFs and applies the full graph configuration
# (without it, init() relies on the configuration BOOT.BIN loaded, good for one run only).
build/aie_control.o: $(CTRL) build/include/xaiengine.h
	$(CXX) $(CXXFLAGS) -D__PS_INIT_AIE__ -c $< -o $@

build/gemm_a72.o: $(APP)/gemm_a72.S | build
	$(CC) $(FLAGS) -c $< -o $@

build/aie_linux_shim.o: aie_linux_shim.c build/include/xaiengine.h
	$(CC) $(SHIMFLAGS) -c $< -o $@

build/include/xaiengine.h: | build
	mkdir -p build/include/xaiengine
	find $(XAIE) -mindepth 2 -name '*.h' -exec cp {} build/include/xaiengine/ \;
	cp $(XAIE)/xaiengine.h $@

build/libxaiengine.a: $(XAIE_OBJS)
	$(AR) rcs $@ $^

build/xaiengine/%.o: $(XAIE)/%.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

# The Linux backend copies ELF sections into Device-mapped AIE memory with memcpy(),
# which faults (SIGBUS) on aarch64: give that one file a Device-safe copy.
build/xaiengine/io_backend/ext/xaie_linux.o: $(XAIE)/io_backend/ext/xaie_linux.c aie_dev_memcpy.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -include $(CURDIR)/aie_dev_memcpy.h -c $< -o $@

build:
	mkdir -p build

clean:
	rm -rf build

.PHONY: all aie_work clean
