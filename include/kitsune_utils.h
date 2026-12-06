//===- kitsune_utils.h - Kitsune-specific convenience utilities -*- C++ -*-===//
//
// Kitsune-specific convenience utilities - for instance casting away the mobile
// attribute for cases where it is not strictly required.
//
//===----------------------------------------------------------------------===//

#ifndef KITSUNE_TEST_SUITE_KITSUNE_UTILS_H
#define KITSUNE_TEST_SUITE_KITSUNE_UTILS_H

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <kitsune.h>

#define MOBILE __attribute__((kitsune_mobile))
#define MOBILE_1I int *MOBILE
#define MOBILE_1F float *MOBILE
#define MOBILE_1G double *MOBILE
#define MOBILE_2F float *MOBILE *MOBILE

__attribute__((malloc, noinline)) static void *kalloc(unsigned long n) {
#ifdef __kitsune__
  return (void *)kitsune_mobile_alloc(n);
#else
  return malloc(n);
#endif // ! __kitsune__
}

__attribute__((malloc, noinline)) static void *kmalloc(unsigned long n) {
#ifdef __kitsune__
  return (void *)kitsune_mobile_alloc(n);
#else
  return malloc(n);
#endif // ! __kitsune__
}

__attribute__((malloc, noinline)) static void *kcalloc(unsigned long n,
                                                       unsigned long elemSize) {
  void *ptr = kmalloc(n * elemSize);
  memset(ptr, 0, n * elemSize);
  return ptr;
}

__attribute__((noinline)) static void kfree(void *ptr) {
#ifdef __kitsune__
  kitsune_mobile_free(__kitsune_mobile_cast_unsafe(ptr));
#else
  free(ptr);
#endif // ! __kitsune__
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

__attribute__((noinline)) static void kfreeM(void *MOBILE ptr) {
  kitsune_mobile_free(ptr);
}

#ifdef __cplusplus
#define DEFINE_PRINT(TYPE, SUFFIX, FMT)                                        \
  __attribute__((noinline)) static void print1##SUFFIX(int n,                  \
                                                       const TYPE *arr) {      \
    for (int i = 0; i < n; ++i)                                                \
      printf(FMT, arr[i]);                                                     \
  }                                                                            \
                                                                               \
  __attribute__((noinline)) static void print2##SUFFIX(int m, int n,           \
                                                       const TYPE *arr_p) {    \
    const auto arr = (const TYPE(*)[n])arr_p;                                  \
    for (int i = 0; i < m; ++i)                                                \
      for (int j = 0; j < n; ++j)                                              \
        printf(FMT, arr[i][j]);                                                \
  }                                                                            \
                                                                               \
  __attribute__((noinline)) static void print3##SUFFIX(int m, int n, int p,    \
                                                       const TYPE *arr_p) {    \
    const auto arr = (const TYPE(*)[n][p])arr_p;                               \
    for (int i = 0; i < m; ++i)                                                \
      for (int j = 0; j < n; ++j)                                              \
        for (int k = 0; k < p; ++k)                                            \
          printf(FMT, arr[i][j][k]);                                           \
  }
#else
#define DEFINE_PRINT(TYPE, SUFFIX, FMT)                                        \
  __attribute__((noinline)) static void print1##SUFFIX(int n,                  \
                                                       const TYPE *arr) {      \
    for (int i = 0; i < n; ++i)                                                \
      printf(FMT, arr[i]);                                                     \
  }                                                                            \
                                                                               \
  __attribute__((noinline)) static void print2##SUFFIX(int m, int n,           \
                                                       const TYPE *arr_p) {    \
    const TYPE(*arr)[n] = (const TYPE(*)[n])arr_p;                             \
    for (int i = 0; i < m; ++i)                                                \
      for (int j = 0; j < n; ++j)                                              \
        printf(FMT, arr[i][j]);                                                \
  }                                                                            \
                                                                               \
  __attribute__((noinline)) static void print3##SUFFIX(int m, int n, int p,    \
                                                       const TYPE *arr_p) {    \
    const TYPE(*arr)[n][p] = (const TYPE(*)[n][p])arr_p;                       \
    for (int i = 0; i < m; ++i)                                                \
      for (int j = 0; j < n; ++j)                                              \
        for (int k = 0; k < p; ++k)                                            \
          printf(FMT, arr[i][j][k]);                                           \
  }
#endif // ! __cplusplus

DEFINE_PRINT(float, f, "%0.7f\n")
DEFINE_PRINT(double, g, "%0.7f\n")
DEFINE_PRINT(int32_t, i, "%d\n")
DEFINE_PRINT(int64_t, l, "%ld\n")

#endif // KITSUNE_TEST_SUITE_KITSUNE_UTILS_H
