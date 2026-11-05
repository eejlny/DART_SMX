/*
 * dart_status.c : read-only snapshot of the DART hardware state (needs root).
 *
 * Prints the dma_hls control register and, for the 32 AIE-ML cores of the graph
 * (columns 1..16, rows 2..3), Core_Control, Core_Status (decoded) and the PC.
 * Nothing is written. Used to see what state a run leaves behind.
 */
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <errno.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>

#define DMA_HLS_PHYS   0xA4000000ull
#define AIE_PHYS       0x20000000000ull
#define AIE_COL_SHIFT  25
#define AIE_ROW_SHIFT  20

#define CORE_PC        0x00031100u
#define CORE_CONTROL   0x00032000u
#define CORE_STATUS    0x00032004u

static uint32_t rd(int fd, uint64_t phys)
{
	uint64_t page = phys & ~0xFFFull;
	volatile uint32_t *p = mmap(NULL, 0x1000, PROT_READ, MAP_SHARED, fd, (off_t)page);
	if (p == MAP_FAILED) {
		printf("mmap 0x%llx failed: %s\n", (unsigned long long)page, strerror(errno));
		return 0xDEADBEEF;
	}
	uint32_t v = p[(phys - page) / 4];
	munmap((void *)p, 0x1000);
	return v;
}

static void decode(uint32_t s, char *out)
{
	static const struct { int bit; const char *name; } f[] = {
		{0, "EN"}, {1, "RST"}, {20, "DONE"}, {19, "ERRHALT"}, {16, "DBGHALT"},
		{6, "LOCK_S"}, {7, "LOCK_W"}, {8, "LOCK_N"}, {9, "LOCK_E"},
		{2, "MEM_S"}, {3, "MEM_W"}, {4, "MEM_N"}, {5, "MEM_E"},
		{10, "SS0"}, {12, "MS0"}, {14, "CASC_S"}, {15, "CASC_M"}, {21, "BUS"},
	};
	out[0] = 0;
	for (unsigned i = 0; i < sizeof(f) / sizeof(f[0]); ++i)
		if (s & (1u << f[i].bit)) { strcat(out, f[i].name); strcat(out, " "); }
}

int main(void)
{
	int fd = open("/dev/mem", O_RDONLY | O_SYNC);
	if (fd < 0) {
		printf("open /dev/mem failed: %s (run as root)\n", strerror(errno));
		return 1;
	}
	uint32_t c = rd(fd, DMA_HLS_PHYS);
	printf("dma_hls ctrl = 0x%08x (start=%u done=%u idle=%u ready=%u)\n",
	       c, c & 1, (c >> 1) & 1, (c >> 2) & 1, (c >> 3) & 1);

	for (unsigned col = 1; col <= 16; ++col)
		for (unsigned row = 2; row <= 3; ++row) {
			uint64_t t = AIE_PHYS + ((uint64_t)col << AIE_COL_SHIFT) + ((uint64_t)row << AIE_ROW_SHIFT);
			uint32_t ctl = rd(fd, t + CORE_CONTROL), st = rd(fd, t + CORE_STATUS), pc = rd(fd, t + CORE_PC);
			char d[160];
			decode(st, d);
			printf("core(%2u,%u) ctrl=0x%x status=0x%06x pc=0x%05x  %s\n", col, row, ctl, st, pc, d);
		}
	close(fd);
	return 0;
}
