#ifndef KITSUNE_TEST_SUITE_KITSUNE_UTILS_H
#define KITSUNE_TEST_SUITE_KITSUNE_UTILS_H

#include <string.h>

#include <kitsune.h>

#define MOBILE __attribute__((kitsune_mobile))
#define MOBILE_1I int *MOBILE
#define MOBILE_1F float *MOBILE
#define MOBILE_1G double *MOBILE
#define MOBILE_2F float *MOBILE *MOBILE

__attribute__((malloc, noinline)) static void *kalloc(unsigned long n) {
  return (void *)kitsune_mobile_alloc(n);
}

__attribute__((malloc, noinline)) static void *kmalloc(unsigned long n) {
  return (void *)kitsune_mobile_alloc(n);
}

__attribute__((malloc, noinline)) static void *kcalloc(unsigned long n,
                                                       unsigned long elemSize) {
  void *ptr = kmalloc(n * elemSize);
  memset(ptr, 0, n * elemSize);
  return ptr;
}

__attribute__((malloc, noinline)) static void *MOBILE kallocM(unsigned long n) {
  return kitsune_mobile_alloc(n);
}

__attribute__((malloc, noinline)) static void *MOBILE
kmallocM(unsigned long n) {
  return kitsune_mobile_alloc(n);
}

__attribute__((malloc, noinline)) static void *MOBILE
kcallocM(unsigned long n, unsigned long elemSize) {
  void *MOBILE ptr = kitsune_mobile_alloc(n * elemSize);
  memset((void *)ptr, 0, n * elemSize);
  return ptr;
}

__attribute__((noinline)) static void kfree(void *ptr) {
  kitsune_mobile_free(__kitsune_mobile_cast_unsafe(ptr));
}

#endif // KITSUNE_TEST_SUITE_KITSUNE_UTILS_H
