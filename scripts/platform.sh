#!/bin/bash
# Copyright (c) 2026 Jose Nunez-Yanez
# SPDX-License-Identifier: Apache-2.0
# Gets the TE0950 platform and the Linux boot files, both kept in the DART repository:
# clones DART to DART_DIR if it is not there, then unpacks its platform. usage: platform.sh
set -euo pipefail
. "$(dirname "$0")/common.sh"
if [ ! -d "$DART_DIR" ]; then
  log "cloning DART to $DART_DIR"
  git clone --depth 1 https://github.com/eejlny/DART "$DART_DIR"
fi
[ -x "$DART_DIR/scripts/platform.sh" ] || die "$DART_DIR is not a DART checkout: check DART_DIR in settings.sh"
"$DART_DIR/scripts/platform.sh"
