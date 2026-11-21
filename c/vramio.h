/* SPDX-License-Identifier: GPL-2.0 WITH Linux-syscall-note */
/**
 * @file vramio.h
 * @brief ioctl interface of /dev/vramio: file reads that land in VRAM without passing through system RAM.
 */
#ifndef VRAMIO_H
#define VRAMIO_H

#include <linux/ioctl.h>
#include <linux/types.h>

/** One read; offsets and length are multiples of the file system's direct-I/O alignment (4096 always works). */
struct vramio_read {
	__s32 file_fd;   /**< opened with O_DIRECT */
	__u32 reserved;  /**< 0 */
	__u64 file_off;  /**< where in the file */
	__u64 buf_off;   /**< where in the attached buffer */
	__u64 len;       /**< bytes wanted */
	__u64 done;      /**< out: bytes read, short at the end of the file */
};

/** What the attached buffer turned out to be. */
struct vramio_info {
	__u64 size;      /**< bytes of the buffer */
	__u64 first;     /**< physical address of its first byte (inside the GPU's BAR) */
	__u32 chunks;    /**< contiguous runs it is made of */
	__u32 reserved;  /**< 0 */
};

/** Attach a dma-buf exported from VRAM (Vulkan: VK_EXT_external_memory_dma_buf); one per open file. */
#define VRAMIO_ATTACH _IOW('V', 1, __s32)
#define VRAMIO_READ   _IOWR('V', 2, struct vramio_read)
#define VRAMIO_INFO   _IOR('V', 3, struct vramio_info)

#endif
