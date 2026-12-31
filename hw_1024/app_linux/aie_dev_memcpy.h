// Copyright (c) 2026 Jose Nunez-Yanez
// SPDX-License-Identifier: Apache-2.0
/*
 * aie_dev_memcpy.h : Device-memory-safe memcpy for the AIE driver's Linux backend.
 *
 * Force-included (-include) when compiling io_backend/ext/xaie_linux.c only.
 * _XAie_CopyDataToMem() there copies ELF sections into the mmap'd AIE program/data
 * memory with memcpy(). The kernel maps that memory as Device memory, and glibc's
 * aarch64 memcpy uses unaligned/overlapping wide stores, which fault on Device memory
 * (SIGBUS in XAie_LoadElf). The driver only copies whole 32-bit words to 32-bit
 * aligned destinations, so a word loop of volatile stores is enough; anything else
 * falls back to bytes.
 */
#ifndef AIE_DEV_MEMCPY_H
#define AIE_DEV_MEMCPY_H

#include <stddef.h>
#include <stdint.h>
#include <string.h>

static inline void *aie_dev_memcpy(void *dst, const void *src, size_t n)
{
	if ((((uintptr_t)dst | n) & 3u) == 0) {
		volatile uint32_t *d = (volatile uint32_t *)dst;
		const unsigned char *s = (const unsigned char *)src;
		for (size_t i = 0; i < n / 4u; ++i) {
			uint32_t w;
			__builtin_memcpy(&w, s + 4u * i, 4);   /* src may be unaligned */
			d[i] = w;
		}
	} else {
		volatile unsigned char *d = (volatile unsigned char *)dst;
		const unsigned char *s = (const unsigned char *)src;
		for (size_t i = 0; i < n; ++i) d[i] = s[i];
	}
	return dst;
}

#define memcpy(d, s, n) aie_dev_memcpy((d), (s), (n))

#endif
