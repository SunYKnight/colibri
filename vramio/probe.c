/**
 * @file probe.c
 * @brief Does an NVMe read land in VRAM through /dev/vramio, are the bytes right, and how fast is it?
 * @details ./probe [--dry] [--mib N] FILE...   Each FILE: N MiB from 1 GiB in, first with pread(O_DIRECT) into
 *          RAM (the reference and the baseline), then into a VRAM buffer with 1 and 4 threads, compared through
 *          the buffer's CPU mapping. --dry stops after the dma-buf export (no module needed).
 */
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#include <vulkan/vulkan.h>

#include "vramio.h"

#define MIB (1024ull * 1024ull)
#define ALIGN_IO 4096ull
#define PIECE (32ull * MIB)
#define FILE_SKIP (1024ull * MIB)
#define THREADS 4

typedef struct {
    VkInstance instance;
    VkPhysicalDevice phys;
    VkDevice device;
    VkBuffer buffer;
    VkDeviceMemory memory;
    uint8_t *map;
    int dmabuf;
    char name[VK_MAX_PHYSICAL_DEVICE_NAME_SIZE];
} gpu_t;

typedef struct {
    int dev;
    int file;
    uint64_t file_off;
    uint64_t buf_off;
    uint64_t len;
    int err;
    double took_s; /* this reader's own time: the drives finish at different moments */
} job_t;

static void die(const char *what, long code)
{
    fprintf(stderr, "probe: %s failed (%ld%s%s)\n", what, code, errno ? ", " : "", errno ? strerror(errno) : "");
    exit(1);
}

static double now_s(void)
{
    struct timespec ts;

    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

/* The buffer as the engine would make a tier block: device local, exportable as a dma-buf, CPU visible. */
static void gpu_open(gpu_t *g, uint64_t size)
{
    const char *exts[] = { "VK_KHR_external_memory_fd", "VK_EXT_external_memory_dma_buf" };
    VkApplicationInfo app = { .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO, .apiVersion = VK_API_VERSION_1_1 };
    VkInstanceCreateInfo ici = { .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &app };
    VkPhysicalDevice devs[8];
    uint32_t n_devs = 8, n_fam = 0, fam = UINT32_MAX, type = UINT32_MAX;
    VkQueueFamilyProperties fams[16];
    VkPhysicalDeviceMemoryProperties mp;
    VkMemoryRequirements req;
    float prio = 1.0f;
    VkResult r;

    memset(g, 0, sizeof(*g));
    r = vkCreateInstance(&ici, NULL, &g->instance);
    if (r != VK_SUCCESS)
        die("vkCreateInstance", r);
    r = vkEnumeratePhysicalDevices(g->instance, &n_devs, devs);
    if (r != VK_SUCCESS && r != VK_INCOMPLETE)
        die("vkEnumeratePhysicalDevices", r);
    for (uint32_t i = 0; i < n_devs; i++) {
        VkPhysicalDeviceProperties p;

        vkGetPhysicalDeviceProperties(devs[i], &p);
        if (g->phys == VK_NULL_HANDLE && p.vendorID == 0x1002 && p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) {
            g->phys = devs[i];
            memcpy(g->name, p.deviceName, sizeof(g->name));
        }
    }
    if (g->phys == VK_NULL_HANDLE)
        die("finding a discrete AMD GPU", 0);
    n_fam = 16;
    vkGetPhysicalDeviceQueueFamilyProperties(g->phys, &n_fam, fams);
    for (uint32_t i = 0; i < n_fam; i++) {
        if (fam == UINT32_MAX && (fams[i].queueFlags & VK_QUEUE_COMPUTE_BIT))
            fam = i;
    }
    VkDeviceQueueCreateInfo qci = { .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, .queueFamilyIndex = fam,
                                    .queueCount = 1, .pQueuePriorities = &prio };
    VkDeviceCreateInfo dci = { .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, .queueCreateInfoCount = 1,
                               .pQueueCreateInfos = &qci, .enabledExtensionCount = 2,
                               .ppEnabledExtensionNames = exts };
    r = vkCreateDevice(g->phys, &dci, NULL, &g->device);
    if (r != VK_SUCCESS)
        die("vkCreateDevice", r);

    VkExternalMemoryBufferCreateInfo ebi = { .sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO,
                                             .handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT };
    VkBufferCreateInfo bci = { .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .pNext = &ebi, .size = size,
                               .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                               .sharingMode = VK_SHARING_MODE_EXCLUSIVE };
    r = vkCreateBuffer(g->device, &bci, NULL, &g->buffer);
    if (r != VK_SUCCESS)
        die("vkCreateBuffer", r);
    vkGetBufferMemoryRequirements(g->device, g->buffer, &req);
    vkGetPhysicalDeviceMemoryProperties(g->phys, &mp);
    for (uint32_t i = 0; i < mp.memoryTypeCount; i++) {
        VkMemoryPropertyFlags want = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT;

        if (type == UINT32_MAX && (req.memoryTypeBits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & want) == want)
            type = i;
    }
    if (type == UINT32_MAX)
        die("finding CPU-visible VRAM (Resizable BAR off?)", 0);
    VkMemoryDedicatedAllocateInfo ded = { .sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO,
                                          .buffer = g->buffer };
    VkExportMemoryAllocateInfo exp = { .sType = VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO, .pNext = &ded,
                                       .handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT };
    VkMemoryAllocateInfo mai = { .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .pNext = &exp,
                                 .allocationSize = req.size, .memoryTypeIndex = type };
    r = vkAllocateMemory(g->device, &mai, NULL, &g->memory);
    if (r != VK_SUCCESS)
        die("vkAllocateMemory", r);
    r = vkBindBufferMemory(g->device, g->buffer, g->memory, 0);
    if (r != VK_SUCCESS)
        die("vkBindBufferMemory", r);
    void *map = NULL;
    r = vkMapMemory(g->device, g->memory, 0, VK_WHOLE_SIZE, 0, &map);
    if (r != VK_SUCCESS)
        die("vkMapMemory", r);
    g->map = map;
    VkMemoryGetFdInfoKHR gfi = { .sType = VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR, .memory = g->memory,
                                 .handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT };
    PFN_vkGetMemoryFdKHR get_fd = (PFN_vkGetMemoryFdKHR)vkGetDeviceProcAddr(g->device, "vkGetMemoryFdKHR");
    if (!get_fd)
        die("vkGetMemoryFdKHR lookup", 0);
    r = get_fd(g->device, &gfi, &g->dmabuf);
    if (r != VK_SUCCESS)
        die("vkGetMemoryFdKHR", r);
}

/* [buf_off, buf_off + len) from the file into VRAM, in pieces the module takes. */
static void *job_run(void *arg)
{
    job_t *j = arg;
    uint64_t done = 0;
    double t0 = now_s();

    while (done < j->len && !j->err) {
        struct vramio_read rd = { .file_fd = j->file, .file_off = j->file_off + done, .buf_off = j->buf_off + done,
                                  .len = j->len - done < PIECE ? j->len - done : PIECE };

        if (ioctl(j->dev, VRAMIO_READ, &rd) != 0)
            j->err = errno;
        else if (rd.done == 0)
            j->err = ENODATA;
        done += rd.done;
    }
    j->took_s = now_s() - t0;
    return NULL;
}

/* Seconds for the whole range with `threads` readers; < 0 with errno set when a read failed. */
static double vram_read(int dev, int file, uint64_t len, int threads)
{
    pthread_t tid[THREADS];
    job_t jobs[THREADS];
    uint64_t share = len / (uint64_t)threads / ALIGN_IO * ALIGN_IO;
    double t0 = now_s(), took;
    int err = 0;

    for (int i = 0; i < threads; i++) {
        jobs[i] = (job_t){ .dev = dev, .file = file, .file_off = FILE_SKIP + (uint64_t)i * share,
                           .buf_off = (uint64_t)i * share,
                           .len = i == threads - 1 ? len - (uint64_t)i * share : share };
        if (pthread_create(&tid[i], NULL, job_run, &jobs[i]) != 0)
            die("pthread_create", errno);
    }
    for (int i = 0; i < threads; i++) {
        pthread_join(tid[i], NULL);
        if (jobs[i].err)
            err = jobs[i].err;
    }
    took = now_s() - t0;
    errno = err;
    return err ? -1.0 : took;
}

static void probe_file(const gpu_t *g, int dev, const char *path, uint64_t len, uint8_t *ref)
{
    int file = open(path, O_RDONLY | O_DIRECT);
    struct stat st;
    double t0, ram_s, one_s, many_s;
    uint64_t got = 0, bad = 0;

    printf("\n%s\n", path);
    if (file < 0 || fstat(file, &st) != 0 || (uint64_t)st.st_size < FILE_SKIP + len) {
        printf("  skipped: %s\n", file < 0 ? strerror(errno) : "shorter than 1 GiB + the test length");
    } else {
        t0 = now_s();
        while (got < len) {
            ssize_t n = pread(file, ref + got, len - got < PIECE ? len - got : PIECE, (off_t)(FILE_SKIP + got));

            if (n <= 0)
                die("pread", n);
            got += (uint64_t)n;
        }
        ram_s = now_s() - t0;
        printf("  SSD -> RAM  (pread O_DIRECT, 1 thread): %7.2f GB/s\n", (double)len / ram_s / 1e9);

        /* A pattern the file cannot hold everywhere: a read that never arrived shows as a mismatch. */
        memset(g->map, 0xA5, len);
        one_s = vram_read(dev, file, len, 1);
        if (one_s < 0) {
            printf("  SSD -> VRAM: FAILED, %s\n", strerror(errno));
        } else {
            t0 = now_s();
            for (uint64_t i = 0; i < len; i += ALIGN_IO)
                bad += memcmp(g->map + i, ref + i, ALIGN_IO) != 0;
            printf("  SSD -> VRAM (vramio, 1 thread):         %7.2f GB/s\n", (double)len / one_s / 1e9);
            printf("  bytes in VRAM against the file: %s (%llu of %llu pages differ; read back in %.1f s)\n",
                   bad ? "MISMATCH" : "IDENTICAL", (unsigned long long)bad,
                   (unsigned long long)(len / ALIGN_IO), now_s() - t0);
            many_s = vram_read(dev, file, len, THREADS);
            if (many_s < 0)
                printf("  SSD -> VRAM (%d threads): FAILED, %s\n", THREADS, strerror(errno));
            else
                printf("  SSD -> VRAM (vramio, %d threads):        %7.2f GB/s\n", THREADS, (double)len / many_s / 1e9);
        }
    }
    if (file >= 0)
        close(file);
}

/* Every file at once, one reader each, into its own part of the buffer: what the drives give together. */
static void probe_together(int dev, char **paths, int n, uint64_t len)
{
    pthread_t tid[16];
    job_t jobs[16];
    double t0, took;
    int err = 0;

    for (int i = 0; i < n; i++) {
        jobs[i] = (job_t){ .dev = dev, .file = open(paths[i], O_RDONLY | O_DIRECT), .file_off = FILE_SKIP,
                           .buf_off = (uint64_t)i * len, .len = len };
        if (jobs[i].file < 0)
            die("open", errno);
    }
    t0 = now_s();
    for (int i = 0; i < n; i++) {
        if (pthread_create(&tid[i], NULL, job_run, &jobs[i]) != 0)
            die("pthread_create", errno);
    }
    for (int i = 0; i < n; i++) {
        pthread_join(tid[i], NULL);
        if (jobs[i].err)
            err = jobs[i].err;
        close(jobs[i].file);
    }
    took = now_s() - t0;
    if (err) {
        printf("\nall %d files at once: FAILED, %s\n", n, strerror(err));
    } else {
        double sum = 0.0;

        for (int i = 0; i < n; i++)
            sum += (double)len / jobs[i].took_s / 1e9;
        printf("\nall %d files at once, one reader each, SSD -> VRAM: %7.2f GB/s as the sum of the readers' own "
               "rates (%.2f GB/s until the slowest was done)\n", n, sum, (double)len * (double)n / took / 1e9);
    }
}

int main(int argc, char **argv)
{
    uint64_t len = 128 * MIB;
    int dry = 0, first = 1, dev = -1;
    struct vramio_info info;
    uint8_t *ref = NULL;
    gpu_t g;

    while (first < argc && argv[first][0] == '-') {
        if (!strcmp(argv[first], "--dry"))
            dry = 1;
        else if (!strcmp(argv[first], "--mib") && first + 1 < argc)
            len = strtoull(argv[++first], NULL, 10) * MIB;
        else
            die("reading the options (--dry, --mib N)", 0);
        first++;
    }
    /* One part of the buffer per file, so the files can also be read all at once. */
    gpu_open(&g, len * (uint64_t)(argc - first > 1 ? argc - first : 1));
    printf("%s: %llu MiB of VRAM exported as dma-buf fd %d, CPU mapping at %p\n", g.name,
           (unsigned long long)(len / MIB), g.dmabuf, (void *)g.map);
    if (!dry) {
        dev = open("/dev/vramio", O_RDWR);
        if (dev < 0)
            die("opening /dev/vramio (sudo insmod vramio.ko)", dev);
        if (ioctl(dev, VRAMIO_ATTACH, &g.dmabuf) != 0)
            die("VRAMIO_ATTACH", -1);
        if (ioctl(dev, VRAMIO_INFO, &info) != 0)
            die("VRAMIO_INFO", -1);
        printf("pinned in VRAM: %llu MiB in %u run(s), first byte at bus address 0x%llx\n",
               (unsigned long long)(info.size / MIB), info.chunks, (unsigned long long)info.first);
        if (posix_memalign((void **)&ref, ALIGN_IO, len) != 0)
            die("posix_memalign", errno);
        for (int i = first; i < argc; i++)
            probe_file(&g, dev, argv[i], len, ref);
        if (argc - first > 1 && argc - first <= 16)
            probe_together(dev, argv + first, argc - first, len);
        close(dev);
        free(ref);
    }
    return 0;
}
