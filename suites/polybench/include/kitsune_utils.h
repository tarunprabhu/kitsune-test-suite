//===- kitsune_utils.h - Header with utilities for polybench ------*- C -*-===//
//
// Header with utilities for the polybench suite.
//
//===----------------------------------------------------------------------===//

#ifndef KITSUNE_TEST_SUITE_SUITES_POLYBENCH_KITSUNE_UTILS_H
#define KITSUNE_TEST_SUITE_SUITES_POLYBENCH_KITSUNE_UTILS_H

#include <stdio.h>
#include <stdlib.h>

#include <kitsune.h>

[[gnu::noinline, gnu::malloc]]
static void *kalloc(long n) {
#ifdef __kitsune__
  return (void *)kitsune_mobile_alloc(n);
#else
  return malloc(n);
#endif
}

[[gnu::noinline]]
static void kfree(void *buf) {
#ifdef __kitsune__
  kitsune_mobile_free(__kitsune_mobile_cast_unsafe(buf));
#else
  return free(buf);
#endif
}

#define FMT "%0.7f\n"

[[gnu::noinline]]
static void print1(int n, float *arr) {
  for (int i = 0; i < n; ++i)
    printf(FMT, arr[i]);
}

[[gnu::noinline]]
static void print2(int m, int n, float *arr_p) {
  float (*arr)[n] = (float (*)[n])arr_p;
  for (int i = 0; i < m; ++i)
    for (int j = 0; j < n; ++j)
      printf(FMT, arr[i][j]);
}

[[gnu::noinline]]
static void print3(int m, int n, int p, float *arr_p) {
  float (*arr)[n][p] = (float (*)[n][p])arr_p;
  for (int i = 0; i < m; ++i)
    for (int j = 0; j < n; ++j)
      for (int k = 0; k < p; ++k)
        printf(FMT, arr[i][j][k]);
}

#endif // KITSUNE_TEST_SUITE_SUITES_POLYBENCH_KITSUNE_UTILS_H
