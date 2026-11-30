# vramio.ko against the running kernel (kernel-default-devel) and the probe beside it.
#   make            both
#   make clean
obj-m := vramio.o
KDIR ?= /lib/modules/$(shell uname -r)/build
PWD := $(shell pwd)

all: module probe

module:
	$(MAKE) -C $(KDIR) M=$(PWD) modules

# The loader has no dev symlink on this box (openSUSE ships libvulkan.so.1 only).
probe: probe.c vramio.h
	$(CC) -O2 -Wall -Wextra -o $@ probe.c -l:libvulkan.so.1 -lpthread

clean:
	$(MAKE) -C $(KDIR) M=$(PWD) clean
	rm -f probe

.PHONY: all module clean
