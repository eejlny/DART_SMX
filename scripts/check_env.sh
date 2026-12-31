#!/bin/bash
# Copyright (c) 2026 Jose Nunez-Yanez
# SPDX-License-Identifier: Apache-2.0
# Reports which tools and paths are found, and which make targets each one is for.
. "$(dirname "$0")/common.sh"
missing=0
check() { # <description> <path> <targets>
  if [ -e "$2" ]; then echo "  ok       $1"
  else echo "  MISSING  $1 (${2:-not set})  needed by: $3"; missing=1; fi
}
[ -f "$ROOT/settings.sh" ] && echo "Settings: $ROOT/settings.sh" ||
  echo "Settings: no settings.sh, using environment variables and defaults"
if python3 -c 'import numpy' 2>/dev/null; then echo "  ok       python3 with numpy"
else echo "  MISSING  python3 with numpy  needed by: aiesim"; missing=1; fi
check "Vitis (AIE)"           "$VITIS_AIE/settings64.sh" "aie, aiesim, app"
check "AIE tools"             "$VITIS_AIE/aietools" "aie, aiesim, app"
check "Arm Linux compiler"    "$VITIS_AIE/gnu/aarch64/lin/aarch64-linux/bin/aarch64-linux-gnu-g++" "app"
check "Vitis (HLS, link)"     "$VITIS_HW/settings64.sh" "csim, hls, link, boot"
check "AIE driver sources"    "$VITIS_HW/data/embeddedsw/XilinxProcessorIPLib/drivers/aienginev2_v3_6/src" "app"
check "Vivado"                "$VIVADO_HW/settings64.sh" "link, if timing fails"
check "DART checkout"         "$DART_DIR/cmt_256_300/linux_boot" "boot"
check "TE0950 platform"       "$PLATFORM" "aie, aiesim, link, boot"
[ $missing = 0 ] && echo "Everything found." || { echo "Edit settings.sh to fix the missing entries."; exit 1; }
