// SPDX-License-Identifier: GPL-2.0
/**
 * @file vramio.c
 * @brief /dev/vramio: O_DIRECT file reads whose destination is a pinned VRAM buffer (NVMe -> GPU, PCIe
 *        peer to peer), so the bytes never cross system RAM.
 * @details amdgpu already pins a dma-buf in VRAM and hands out its bus addresses to a peer-to-peer importer;
 *          the block layer only takes pages. This module registers those BAR pages (pci_p2pdma) and reads into them.
 */
#include <linux/bvec.h>
#include <linux/dma-buf.h>
#include <linux/dma-resv.h>
#include <linux/file.h>
#include <linux/fs.h>
#include <linux/iommu.h>
#include <linux/memremap.h>
#include <linux/miscdevice.h>
#include <linux/mm.h>
#include <linux/module.h>
#include <linux/mutex.h>
#include <linux/pci.h>
#include <linux/pci-p2pdma.h>
#include <linux/rwsem.h>
#include <linux/scatterlist.h>
#include <linux/slab.h>
#include <linux/uaccess.h>
#include <linux/uio.h>

#include "vramio.h"

/** A bvec stays inside one 2 MiB run: the unit the BAR's pages are registered in. */
#define VRAMIO_BVEC_MAX (2UL << 20)
/** One ioctl's bvec array stays a small allocation; callers split larger reads. */
#define VRAMIO_READ_MAX (1ULL << 30)

/** One physically contiguous run of the attached buffer. */
struct vramio_chunk {
	phys_addr_t phys; /**< in the GPU's BAR */
	u64 off;          /**< in the buffer */
	u64 len;
};

/** Per open file: the one buffer attached to it. */
struct vramio_file {
	struct rw_semaphore lock; /**< reads share it, attach takes it alone */
	struct dma_buf *dmabuf;
	struct dma_buf_attachment *attach;
	struct sg_table *sgt;
	struct vramio_chunk *chunks;
	unsigned int n_chunks;
	u64 size;
	bool pinned;
	bool ready;
};

/** Module state. */
typedef struct {
	struct mutex lock;    /**< serialises page registration */
	struct pci_dev *gpu;  /**< the amdgpu device whose BAR holds VRAM */
	struct pci_dev *peer; /**< an NVMe controller: who amdgpu is asked to map for */
	bool registered;
} vramio_stat_t;

static vramio_stat_t vramio_stat;

/* The buffer is pinned for as long as it is attached, so the exporter has nothing to announce. */
static void vramio_invalidate(struct dma_buf_attachment *attach)
{
}

static const struct dma_buf_attach_ops vramio_attach_ops = {
	.allow_peer2peer = true,
	.invalidate_mappings = vramio_invalidate,
};

/* Under a translating IOMMU the exporter's address is the peer's IOVA; pages are found by physical address. */
static phys_addr_t vramio_phys(dma_addr_t dma)
{
	struct iommu_domain *domain = iommu_get_domain_for_dev(&vramio_stat.peer->dev);

	return domain ? iommu_iova_to_phys(domain, dma) : (phys_addr_t)dma;
}

static int vramio_bar_of(phys_addr_t phys, u64 len)
{
	int bar = -1;
	int i;

	for (i = 0; i < PCI_STD_NUM_BARS && bar < 0; i++) {
		if ((pci_resource_flags(vramio_stat.gpu, i) & IORESOURCE_MEM) &&
		    phys >= pci_resource_start(vramio_stat.gpu, i) &&
		    phys + len - 1 <= pci_resource_end(vramio_stat.gpu, i))
			bar = i;
	}
	return bar;
}

/* A page is there once any earlier attach (of this or a previous load of the module) registered its run. */
static bool vramio_has_pages(phys_addr_t phys)
{
	unsigned long pfn = PHYS_PFN(phys);

	return pfn_valid(pfn) && is_pci_p2pdma_page(pfn_to_page(pfn));
}

/*
 * Pages for [phys, phys + len), rounded out to what memremap_pages() takes. They belong to the GPU's device
 * and stay until amdgpu unbinds: p2pdma has no call that takes a range back.
 */
static int vramio_pages_add(phys_addr_t phys, u64 len)
{
	unsigned long align = memremap_compat_align();
	phys_addr_t start = ALIGN_DOWN(phys, align);
	phys_addr_t end = ALIGN(phys + len, align);
	phys_addr_t run = 0, at;
	u64 run_len = 0;
	int err = 0;

	mutex_lock(&vramio_stat.lock);
	for (at = start; at < end && !err; at += align) {
		bool have = vramio_has_pages(at);

		if (!have && !run_len)
			run = at;
		if (!have)
			run_len += align;
		if (run_len && (have || at + align >= end)) {
			int bar = vramio_bar_of(run, run_len);

			err = bar < 0 ? -ERANGE :
				pci_p2pdma_add_resource(vramio_stat.gpu, bar, run_len,
							run - pci_resource_start(vramio_stat.gpu, bar));
			run_len = 0;
		}
	}
	mutex_unlock(&vramio_stat.lock);
	return err;
}

static void vramio_detach(struct vramio_file *vf)
{
	vf->ready = false;
	if (vf->attach) {
		dma_resv_lock(vf->dmabuf->resv, NULL);
		if (vf->sgt)
			dma_buf_unmap_attachment(vf->attach, vf->sgt, DMA_FROM_DEVICE);
		if (vf->pinned)
			dma_buf_unpin(vf->attach);
		dma_resv_unlock(vf->dmabuf->resv);
		dma_buf_detach(vf->dmabuf, vf->attach);
	}
	if (vf->dmabuf)
		dma_buf_put(vf->dmabuf);
	kvfree(vf->chunks);
	vf->chunks = NULL;
	vf->sgt = NULL;
	vf->attach = NULL;
	vf->dmabuf = NULL;
	vf->pinned = false;
	vf->n_chunks = 0;
	vf->size = 0;
}

/* The exporter's runs as physical ranges of the BAR, each with pages behind it. */
static int vramio_chunks_fill(struct vramio_file *vf)
{
	struct scatterlist *sg;
	u64 off = 0;
	int err = 0;
	int i;

	vf->chunks = kvcalloc(vf->sgt->nents, sizeof(*vf->chunks), GFP_KERNEL);
	if (!vf->chunks)
		err = -ENOMEM;
	for_each_sgtable_dma_sg(vf->sgt, sg, i) {
		if (!err) {
			struct vramio_chunk *c = &vf->chunks[vf->n_chunks];

			c->phys = vramio_phys(sg_dma_address(sg));
			c->len = sg_dma_len(sg);
			c->off = off;
			off += c->len;
			/* System RAM here means amdgpu placed the buffer in GTT: nothing peer to peer about it. */
			if (vramio_bar_of(c->phys, c->len) < 0)
				err = -EXDEV;
			else
				err = vramio_pages_add(c->phys, c->len);
			vf->n_chunks++;
		}
	}
	vf->size = off;
	return err;
}

static int vramio_attach(struct vramio_file *vf, int fd)
{
	int err = 0;

	down_write(&vf->lock);
	if (vf->dmabuf)
		err = -EBUSY;
	if (!err) {
		vf->dmabuf = dma_buf_get(fd);
		if (IS_ERR(vf->dmabuf)) {
			err = PTR_ERR(vf->dmabuf);
			vf->dmabuf = NULL;
		}
	}
	if (!err) {
		vf->attach = dma_buf_dynamic_attach(vf->dmabuf, &vramio_stat.peer->dev, &vramio_attach_ops, vf);
		if (IS_ERR(vf->attach)) {
			err = PTR_ERR(vf->attach);
			vf->attach = NULL;
		}
	}
	/* Without it amdgpu pins in GTT, which is system RAM. */
	if (!err && !vf->attach->peer2peer)
		err = -EXDEV;
	if (!err) {
		dma_resv_lock(vf->dmabuf->resv, NULL);
		err = dma_buf_pin(vf->attach);
		vf->pinned = !err;
		if (!err) {
			vf->sgt = dma_buf_map_attachment(vf->attach, DMA_FROM_DEVICE);
			if (IS_ERR(vf->sgt)) {
				err = PTR_ERR(vf->sgt);
				vf->sgt = NULL;
			}
		}
		dma_resv_unlock(vf->dmabuf->resv);
	}
	if (!err)
		err = vramio_chunks_fill(vf);
	if (err)
		vramio_detach(vf);
	else
		vf->ready = true;
	up_write(&vf->lock);
	return err;
}

/* bvecs over [off, off + len) of the buffer; returns how many, 0 when the range is not all there. */
static unsigned int vramio_bvecs(struct vramio_file *vf, u64 off, u64 len, struct bio_vec *bv, unsigned int max)
{
	unsigned int n = 0;
	unsigned int i;

	for (i = 0; i < vf->n_chunks && len && n < max; i++) {
		struct vramio_chunk *c = &vf->chunks[i];

		while (len && n < max && off >= c->off && off < c->off + c->len) {
			phys_addr_t phys = c->phys + (off - c->off);
			u64 piece = min3(len, c->off + c->len - off,
					 (u64)(VRAMIO_BVEC_MAX - (phys & (VRAMIO_BVEC_MAX - 1))));

			bvec_set_page(&bv[n++], pfn_to_page(PHYS_PFN(phys)), piece, offset_in_page(phys));
			off += piece;
			len -= piece;
		}
	}
	return len ? 0 : n;
}

static int vramio_read(struct vramio_file *vf, struct vramio_read *rd)
{
	struct bio_vec *bv = NULL;
	struct file *file = NULL;
	unsigned int max = 0, n = 0;
	int err = 0;

	rd->done = 0;
	down_read(&vf->lock);
	if (!vf->ready)
		err = -ENOTCONN;
	else if (!rd->len || rd->len > VRAMIO_READ_MAX || rd->buf_off > vf->size || rd->len > vf->size - rd->buf_off)
		err = -EINVAL;
	if (!err) {
		max = rd->len / VRAMIO_BVEC_MAX + vf->n_chunks + 2;
		bv = kvmalloc_array(max, sizeof(*bv), GFP_KERNEL);
		if (!bv)
			err = -ENOMEM;
	}
	if (!err) {
		n = vramio_bvecs(vf, rd->buf_off, rd->len, bv, max);
		if (!n)
			err = -EFAULT;
	}
	if (!err) {
		file = fget(rd->file_fd);
		if (!file)
			err = -EBADF;
		/* A buffered read would memcpy into the BAR through the page cache: the path this exists to avoid. */
		else if (!(file->f_flags & O_DIRECT) || !(file->f_mode & FMODE_READ))
			err = -EINVAL;
	}
	if (!err) {
		struct iov_iter iter;
		struct kiocb kiocb;
		ssize_t got;

		init_sync_kiocb(&kiocb, file);
		kiocb.ki_pos = rd->file_off;
		iov_iter_bvec(&iter, ITER_DEST, bv, n, rd->len);
		got = vfs_iocb_iter_read(file, &kiocb, &iter);
		if (got < 0)
			err = got;
		else
			rd->done = got;
	}
	if (file)
		fput(file);
	kvfree(bv);
	up_read(&vf->lock);
	return err;
}

static long vramio_ioctl(struct file *filp, unsigned int cmd, unsigned long arg)
{
	struct vramio_file *vf = filp->private_data;
	void __user *up = (void __user *)arg;
	long err = 0;

	switch (cmd) {
	case VRAMIO_ATTACH: {
		__s32 fd;

		if (copy_from_user(&fd, up, sizeof(fd)))
			err = -EFAULT;
		else
			err = vramio_attach(vf, fd);
		break;
	}
	case VRAMIO_READ: {
		struct vramio_read rd;

		if (copy_from_user(&rd, up, sizeof(rd)))
			err = -EFAULT;
		else
			err = vramio_read(vf, &rd);
		if (!err && copy_to_user(up, &rd, sizeof(rd)))
			err = -EFAULT;
		break;
	}
	case VRAMIO_INFO: {
		struct vramio_info info = {};

		down_read(&vf->lock);
		if (!vf->ready)
			err = -ENOTCONN;
		info.size = vf->size;
		info.chunks = vf->n_chunks;
		info.first = vf->n_chunks ? vf->chunks[0].phys : 0;
		up_read(&vf->lock);
		if (!err && copy_to_user(up, &info, sizeof(info)))
			err = -EFAULT;
		break;
	}
	default:
		err = -ENOTTY;
		break;
	}
	return err;
}

static int vramio_open(struct inode *inode, struct file *filp)
{
	struct vramio_file *vf = kzalloc(sizeof(*vf), GFP_KERNEL);

	if (vf) {
		init_rwsem(&vf->lock);
		filp->private_data = vf;
	}
	return vf ? 0 : -ENOMEM;
}

static int vramio_release(struct inode *inode, struct file *filp)
{
	struct vramio_file *vf = filp->private_data;

	vramio_detach(vf);
	kfree(vf);
	return 0;
}

static const struct file_operations vramio_fops = {
	.owner = THIS_MODULE,
	.open = vramio_open,
	.release = vramio_release,
	.unlocked_ioctl = vramio_ioctl,
	.compat_ioctl = compat_ptr_ioctl,
};

static struct miscdevice vramio_misc = {
	.minor = MISC_DYNAMIC_MINOR,
	.name = "vramio",
	.fops = &vramio_fops,
	/* Reads need a readable file and a dma-buf the caller already holds; the node itself guards nothing. */
	.mode = 0666,
};

/* The first device of a class, by its bound driver when one is named; the caller owns the reference. */
static struct pci_dev *vramio_find(unsigned int class, const char *driver)
{
	struct pci_dev *found = NULL;
	struct pci_dev *dev = NULL;

	do {
		dev = pci_get_class(class, dev);
		if (dev && !found && (!driver || (dev->driver && !strcmp(dev->driver->name, driver))))
			found = pci_dev_get(dev);
	} while (dev);
	return found;
}

static void vramio_put(void)
{
	pci_dev_put(vramio_stat.gpu);
	pci_dev_put(vramio_stat.peer);
	vramio_stat.gpu = NULL;
	vramio_stat.peer = NULL;
}

static int __init vramio_init(void)
{
	int err = 0;

	memset(&vramio_stat, 0, sizeof(vramio_stat));
	mutex_init(&vramio_stat.lock);
	vramio_stat.gpu = vramio_find(PCI_CLASS_DISPLAY_VGA << 8, "amdgpu");
	vramio_stat.peer = vramio_find(PCI_CLASS_STORAGE_EXPRESS, "nvme");
	if (!vramio_stat.gpu || !vramio_stat.peer)
		err = -ENODEV;
	if (!err)
		err = misc_register(&vramio_misc);
	vramio_stat.registered = !err;
	if (err)
		vramio_put();
	else
		pr_info("vramio: %s reads into %s\n", pci_name(vramio_stat.peer), pci_name(vramio_stat.gpu));
	return err;
}

static void __exit vramio_exit(void)
{
	if (vramio_stat.registered)
		misc_deregister(&vramio_misc);
	vramio_put();
}

module_init(vramio_init);
module_exit(vramio_exit);

MODULE_LICENSE("GPL");
MODULE_DESCRIPTION("O_DIRECT file reads into pinned VRAM (NVMe to GPU, PCIe peer to peer)");
MODULE_IMPORT_NS("DMA_BUF");
