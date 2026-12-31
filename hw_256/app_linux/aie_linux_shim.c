// Copyright (c) 2026 Jose Nunez-Yanez
// SPDX-License-Identifier: Apache-2.0
/*
 * aie_linux_shim.c : requests the AIE partition with XAIE_PART_NOT_RST_ON_RELEASE.
 *
 * Linked with -Wl,--wrap=XAie_CfgInitialize, so every XAie_CfgInitialize() call (the
 * one in the generated aie_control.cpp static constructor and any inside libadf_api)
 * lands here first. By default the Linux AIE driver resets the partition when the
 * program closes it, which would wipe the configuration (ELFs, switches, DMAs) loaded
 * by BOOT.BIN and make a second run impossible without a reboot.
 */
#include <xaiengine.h>

#define XAIE_PART_NOT_RST_ON_RELEASE 0x00000001U   /* xlnx-ai-engine.h */

AieRC __real_XAie_CfgInitialize(XAie_DevInst *InstPtr, XAie_Config *ConfigPtr);

AieRC __wrap_XAie_CfgInitialize(XAie_DevInst *InstPtr, XAie_Config *ConfigPtr)
{
	ConfigPtr->PartProp.CntrFlag |= XAIE_PART_NOT_RST_ON_RELEASE;
	return __real_XAie_CfgInitialize(InstPtr, ConfigPtr);
}
