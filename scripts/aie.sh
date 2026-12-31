#!/bin/bash
# Copyright (c) 2026 Jose Nunez-Yanez
# SPDX-License-Identifier: Apache-2.0
# AIE graph compilation (Vitis 2024.2). usage: aie.sh <size>
set -euo pipefail
. "$(dirname "$0")/common.sh"
D=$(aie_dir "$1"); need_platform
log "AIE compile, N=$1"
rm -rf "$D/build"; mkdir -p "$D/build"; cd "$D/build"
sed "s#@AIE_DIR@#$D#" ../aiecompiler.cfg > aiecompiler.cfg
run_with "$VITIS_AIE" "$PWD/aie.log" v++ -c --mode aie --target hw --config "$PWD/aiecompiler.cfg" \
  --platform "$PLATFORM" --work_dir "$PWD/Work" "$D/graph.cpp"
[ -f libadf.a ] || die "no libadf.a produced, see $PWD/aie.log"
log "AIE done: $PWD/libadf.a"
