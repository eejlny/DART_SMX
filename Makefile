# Copyright (c) 2026 Jose Nunez-Yanez
# SPDX-License-Identifier: Apache-2.0
# DART_SMX: build and test. Run "make" for the list of targets.
SIZE  ?= 256
RUNS  ?= 10
BOARD ?=
DEST  ?= softmax$(SIZE)

ifeq ($(filter $(SIZE),256 512 1024),)
$(error SIZE must be 256, 512 or 1024 (got '$(SIZE)'))
endif

SHELL := /bin/bash
A     := $(if $(filter 256,$(SIZE)),integ_256_v3,integ_$(SIZE))
H     := hw_$(SIZE)
ROWS  := $(if $(filter 256,$(SIZE)),rows,rows_$(SIZE))
RPC   := $(if $(filter 1024,$(SIZE)),4,8)
S     := scripts
ADF   := $(A)/build/libadf.a
XO    := $(A)/pl/w/dma_hls.xo
XSA   := $(H)/link/dart.xsa
APP   := $(H)/app_linux/build/softmax_linux.elf
BOOT  := $(H)/package_linux/BOOT.BIN

.PHONY: help platform check-env csim softmax aie aiesim hls link app boot all deploy run baremetal clean
.DELETE_ON_ERROR:

help:
	@echo "usage: make <target> [SIZE=256|512|1024]     (now: SIZE=$(SIZE))"
	@echo
	@echo "  platform    get the TE0950 platform and boot files (from DART)"
	@echo "  check-env   check the tools and paths of settings.sh"
	@echo "Tests without a board:"
	@echo "  csim        C simulation of the PL data mover"
	@echo "  aiesim      compile the AIE graph, simulate it, check C and softmax(C)"
	@echo "  softmax     the same for the softmax kernel alone (one tile)"
	@echo "Test on the board (PetaLinux):"
	@echo "  all         build BOOT.BIN and the Linux test program"
	@echo "  deploy      copy the test program to the board     BOARD=root@<ip>"
	@echo "  run         run it there RUNS times (now: $(RUNS))      BOARD=root@<ip>"
	@echo "Single steps:  aie  hls  link  app  boot"
	@echo "Other:         baremetal (SD image without Linux)  clean"

platform:
	@$(S)/platform.sh

check-env:
	@$(S)/check_env.sh

csim:
	@$(S)/hls.sh $(SIZE) csim

softmax:
	@$(S)/softmax.sh $(ROWS) $(SIZE) $(RPC)

aie: $(ADF)
$(ADF): $(addprefix $(A)/,graph.cpp graph.h kernels.h config.h matmult.cc softmax_rows.cpp softmax_rows.h aiecompiler.cfg)
	@$(S)/aie.sh $(SIZE)

aiesim: $(ADF)
	@$(S)/aiesim.sh $(SIZE)

hls: $(XO)
$(XO): $(A)/pl/dma_hls.cpp $(wildcard $(A)/pl/*.h) $(A)/pl/hls_config.cfg
	@$(S)/hls.sh $(SIZE) build

link: $(XSA)
$(XSA): $(ADF) $(XO) $(H)/link/link.cfg
	@$(S)/link.sh $(SIZE)

app: $(ADF)
	@. $(S)/common.sh && $(MAKE) -C $(H)/app_linux VITIS="$$VITIS_AIE" \
	  XAIE="$$VITIS_HW/data/embeddedsw/XilinxProcessorIPLib/drivers/aienginev2_v3_6/src"

boot: $(BOOT)
$(BOOT): $(XSA) $(S)/boot_linux.bif
	@$(S)/boot.sh $(SIZE) linux

all: boot app
	@echo
	@echo "Boot image:   $(BOOT)"
	@echo "Test program: $(APP) and $(dir $(APP))aie_work/"
	@echo "Next: copy BOOT.BIN to the SD card, boot the board, then make deploy and make run (see README)"

deploy:
	@[ -n "$(BOARD)" ] || { echo "usage: make deploy SIZE=$(SIZE) BOARD=root@<ip>"; exit 1; }
	@[ -f $(APP) ] || { echo "$(APP) not built: run make all SIZE=$(SIZE) first"; exit 1; }
	ssh $(BOARD) "rm -rf $(DEST)/aie_work && mkdir -p $(DEST)"
	scp -r $(APP) $(dir $(APP))aie_work $(S)/run_board.sh $(BOARD):$(DEST)/

run:
	@[ -n "$(BOARD)" ] || { echo "usage: make run SIZE=$(SIZE) BOARD=root@<ip>"; exit 1; }
	ssh $(BOARD) "sh $(DEST)/run_board.sh $(RUNS)"

baremetal: $(XSA)
	@. $(S)/common.sh && { [ -n "$$BSP" ] || die "set BSP in settings.sh"; } && $(MAKE) -C $(H)/app BSP="$$BSP" \
	  GNU="$$VITIS_AIE/gnu/aarch64/lin/aarch64-none/bin" AIET="$$VITIS_AIE/aietools"
	@$(S)/boot.sh $(SIZE) baremetal

clean:
	rm -rf $(A)/{build,data,aiesim_out,aiesim.log} $(A)/pl/{w,build} $(H)/{app,app_linux}/build
	rm -rf $(H)/{package_linux,package_baremetal,timing_fix}
	find $(H)/link -mindepth 1 ! -name link.cfg -delete
	$(MAKE) -C $(ROWS) clean
