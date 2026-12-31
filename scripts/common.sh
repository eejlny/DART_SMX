#!/bin/bash
# Copyright (c) 2026 Jose Nunez-Yanez
# SPDX-License-Identifier: Apache-2.0
# Sourced by the other scripts: loads settings.sh and defines the helpers.
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
if [ -f "$ROOT/settings.sh" ]; then
  # shellcheck disable=SC1091
  . "$ROOT/settings.sh"
fi
: "${VITIS_AIE:=/tools/Xilinx/Vitis/2024.2}"
: "${VITIS_HW:=$VITIS_AIE}"          # HLS, link, package
: "${VIVADO_HW:=/tools/Xilinx/Vivado/2024.2}"
: "${DART_DIR:=$ROOT/../DART}"      # DART checkout: TE0950 platform and Linux boot files
: "${PLATFORM:=$DART_DIR/platform/base_pfm_ve2302/base_pfm_ve2302.xpfm}"   # from "make platform"

log() { echo "[$(date +%T)] $*"; }
die() { echo "ERROR: $*" >&2; exit 1; }

# run_with <tool dir> <log file> <command...>: run a command with that tool's
# environment. A subshell keeps the environments of different tools apart.
run_with() {
  local tool=$1 logfile=$2; shift 2
  [ -f "$tool/settings64.sh" ] || die "$tool/settings64.sh not found: check settings.sh"
  # shellcheck disable=SC1091
  if ! ( set +eu; . "$tool/settings64.sh" && "$@" ) > "$logfile" 2>&1; then
    grep -E 'ERROR|error:' "$logfile" | head -20 >&2
    echo "Command failed, full log: $logfile" >&2
    return 1
  fi
}

need_platform() {
  [ -f "$PLATFORM" ] || die "platform not found: $PLATFORM (run 'make platform', or set PLATFORM in settings.sh)"
}

# aie_dir <size>: AIE graph and PL data mover.   hw_dir <size>: link, host programs, boot image.
aie_dir() {
  case "$1" in
    256) echo "$ROOT/integ_256_v3" ;;
    512|1024) echo "$ROOT/integ_$1" ;;
    *) die "SIZE must be 256, 512 or 1024 (got '$1')" ;;
  esac
}
hw_dir() {
  case "$1" in
    256|512|1024) echo "$ROOT/hw_$1" ;;
    *) die "SIZE must be 256, 512 or 1024 (got '$1')" ;;
  esac
}
