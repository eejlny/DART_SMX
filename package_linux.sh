#!/bin/bash
# PetaLinux package of DART + softmax for one size, after hw_<n>/build_hw.sh (adapted from
# /mnt/tmp/claude_code/sgrace_versal_dart/hw/package_linux.sh, the DART Linux flow):
#   1. Linux host: hw_<n>/app_linux/build/ (softmax_linux.elf + aie_work/)
#   2. v++ --package (PL + AIE configuration, defer_aie_run, no image) of the existing
#      hw_<n>/link/dart.xsa + AIE libadf.a for system.pdi and the AIE CDOs (no new link),
#      then bootgen with the board's Linux boot chain (ATF, U-Boot, system.dtb with the
#      32 MB no-map buffer region at 0x7a000000, from DART's cmt_<n>_300/linux_boot)
#      -> hw_<n>/package_linux/BOOT.BIN
# On the board: replace BOOT.BIN on the SD card's boot partition and reboot, copy
# hw_<n>/app_linux/build/{softmax_linux.elf,aie_work} over, run softmax_linux.elf as root.
# usage: package_linux.sh <256|512|1024>
set -o pipefail
N=$1
D=$(cd "$(dirname "$0")" && pwd)
case $N in 256) AIE=$D/integ_256_v3;; 512|1024) AIE=$D/integ_$N;; *) echo "usage: $0 <256|512|1024>"; exit 1;; esac
H=$D/hw_$N
PFM=/mnt/tmp/workspace_2026_rc/base_pfm_ve2302/export/base_pfm_ve2302/base_pfm_ve2302.xpfm
XSA=$H/link/dart.xsa
ADF=$AIE/build/libadf.a
LB=/mnt/tmp/dart/hls_2025_2/cmt_${N}_300/linux_boot
P=$H/package_linux
log() { echo "[$(date +%T)] $*"; }

[ -f $XSA ] || { log "no $XSA (run hw_$N/build_hw.sh)"; exit 1; }
[ -f $ADF ] || { log "no $ADF"; exit 1; }
for f in bl31.elf u-boot.elf system.dtb; do [ -f $LB/$f ] || { log "missing $LB/$f"; exit 1; }; done

( cd $H/app_linux && make > make.log 2>&1 ) || { log "HOST BUILD FAILED (see hw_$N/app_linux/make.log)"; exit 1; }
log "Linux host built: $H/app_linux/build/softmax_linux.elf + aie_work"

source /tools/Xilinx/2025.2/Vitis/settings64.sh > /dev/null
mkdir -p $P && cd $P && rm -rf package package.build BOOT.BIN
log "v++ package (PL + AIE) started"
v++ -p -t hw --platform $PFM --save-temps --temp_dir package.build --package.out_dir package \
    --package.boot_mode=sd --package.defer_aie_run --package.no_image \
    $XSA $ADF -o dart.xclbin > package.log 2>&1 || true
PDI=$P/package.build/package/system.pdi
RST=$P/package.build/package/libadf/sw/aie.cdo.device.partition.reset.bin
CDO=$P/package/aie.merged.cdo.bin
for f in $PDI $RST $CDO; do [ -f $f ] || { log "PACKAGE FAILED: no $f (see hw_$N/package_linux/package.log)"; exit 1; }; done

cat > boot_linux.bif <<BIF
/* DART + softmax $N hardware (PL + AIE, defer_aie_run) + the board's Linux boot chain
   (ATF / U-Boot / system.dtb with a 32 MB no-map region at 0x7a000000, from cmt_${N}_300). */
all:
{
    image
    {
        { type=bootimage, file=$PDI }
    }
    image
    {
        name=aie_dev_part, id=0x18800000
        { type=cdo, file=$RST }
    }
    image
    {
        name=aie_image, id=0x18800000
        { type=cdo, file=$CDO }
    }
    image
    {
        name=default_subsys, id=0x1c000000
        { type=raw, load=0x00001000, file=$LB/system.dtb }
        { core=a72-0, exception_level=el-3, trustzone, file=$LB/bl31.elf }
        { core=a72-0, exception_level=el-2, file=$LB/u-boot.elf }
    }
}
BIF
bootgen -arch versal -image boot_linux.bif -o BOOT.BIN -w on > bootgen.log 2>&1 ||
  { log "BOOTGEN FAILED (see hw_$N/package_linux/bootgen.log)"; exit 1; }
log "PACKAGE_LINUX_OK: $P/BOOT.BIN, host in $H/app_linux/build"
