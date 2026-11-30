// Simple reduction test with loop nest of depth 3 (operator: MAX)

#include <limits.h>
#include <math.h>
#include <stdio.h>

#include "reduce_utils.h"

[[clang::noinline]]
static int check(int r, int expected, int label) {
  if (r != expected) {
    printf("ERROR in test %d. Expected %d. Got %d\n", label, expected, r);
    return label;
  }
  return 0;
}

[[clang::noinline]]
static int test(int *buf, long m, long n, long p, int expected, int label) {
  int r = INT_MIN;
  int (*arr)[n][p] = (int (*)[n][p])buf;

  // clang-format off
  forall (long i = 0; i < m; ++i) {
    forall (long j = 0; j < n; ++j) {
      forall (long k = 0; k < p; ++k) {
        __kitsune_reduce(&r, KIT_MAX, arr[i][j][k]);
      }
    }
  }
  // clang-format on

  return check(r, expected, label);
}

[[clang::noinline]]
static int testFirst(int *buf, long m, long n, long p) {
  int expect = m * n * p + 3;
  int (*arr)[n][p] = (int (*)[n][p])buf;
  INIT3(arr, m, n, p);
  arr[0][0][0] = expect;
  return test((int *)arr, m, n, p, expect, 1);
}

[[clang::noinline]]
static int testLast(int *buf, long m, long n, long p) {
  int expect = m * n * p + 5;
  int (*arr)[n][p] = (int (*)[n][p])buf;
  INIT3(arr, m, n, p);
  arr[m - 1][n - 1][p - 1] = expect;
  return test((int *)arr, m, n, p, expect, 2);
}

[[clang::noinline]]
static int testMin(int *buf, long m, long n, long p) {
  int expect = INT_MIN + 1;
  int (*arr)[n][p] = (int (*)[n][p])buf;
  INIT3V(arr, m, n, p, INT_MIN);
  arr[m / 2][n / 2][p / 2] = expect;
  return test((int *)arr, m, n, p, expect, 3);
}

[[clang::noinline]]
static int testMax(int *buf, long m, long n, long p) {
  int expect = INT_MAX;
  int (*arr)[n][p] = (int (*)[n][p])buf;
  INIT3V(arr, m, n, p, INT_MAX - 1);
  arr[m / 2][n / 2][p / 2] = expect;
  return test((int *)arr, m, n, p, expect, 4);
}

[[clang::noinline]]
static int test000(int *buf, long m, long n, long p) {
  int (*arr)[n][p] = (int (*)[n][p])buf;
  arr[0][0][0] = 97;
  return test((int *)arr, 0, 0, 0, INT_MIN, 5);
}

[[clang::noinline]]
static int test001(int *buf, long m, long n, long p) {
  int (*arr)[n][p] = (int (*)[n][p])buf;
  arr[0][0][0] = 97;
  return test((int *)arr, 0, 0, 1, INT_MIN, 6);
}

[[clang::noinline]]
static int test010(int *buf, long m, long n, long p) {
  int (*arr)[n][p] = (int (*)[n][p])buf;
  arr[0][0][0] = 97;
  return test((int *)arr, 0, 1, 0, INT_MIN, 7);
}

[[clang::noinline]]
static int test011(int *buf, long m, long n, long p) {
  int (*arr)[n][p] = (int (*)[n][p])buf;
  arr[0][0][0] = 97;
  return test((int *)arr, 0, 1, 1, INT_MIN, 8);
}

[[clang::noinline]]
static int test100(int *buf, long m, long n, long p) {
  int (*arr)[n][p] = (int (*)[n][p])buf;
  arr[0][0][0] = 97;
  return test((int *)arr, 1, 0, 0, INT_MIN, 9);
}

[[clang::noinline]]
static int test101(int *buf, long m, long n, long p) {
  int (*arr)[n][p] = (int (*)[n][p])buf;
  arr[0][0][0] = 97;
  return test((int *)arr, 1, 0, 1, INT_MIN, 10);
}

[[clang::noinline]]
static int test110(int *buf, long m, long n, long p) {
  int (*arr)[n][p] = (int (*)[n][p])buf;
  arr[0][0][0] = 97;
  return test((int *)arr, 1, 1, 0, INT_MIN, 11);
}

[[clang::noinline]]
static int test111(int *buf, long m, long n, long p) {
  int (*arr)[n][p] = (int (*)[n][p])buf;
  arr[0][0][0] = 97;
  return test((int *)arr, 1, 1, 1, 97, 12);
}

int main(int argc, char *argv[]) {
  long m = 9;
  long n = 10;
  long p = 11;
  if (argc > 1)
    m = atol(argv[1]);
  if (argc > 2)
    n = atol(argv[2]);
  if (argc > 3)
    p = atol(argv[3]);

  int *arr = (int *)kalloc3(m, n, p, sizeof(int));

  int err = 0;
  err += testFirst(arr, m, n, p);
  err += testLast(arr, m, n, p);
  err += testMin(arr, m, n, p);
  err += testMax(arr, m, n, p);
  if (argc == 1) {
    err += test000(arr, m, n, p);
    err += test001(arr, m, n, p);
    err += test010(arr, m, n, p);
    err += test011(arr, m, n, p);
    err += test100(arr, m, n, p);
    err += test101(arr, m, n, p);
    err += test110(arr, m, n, p);
    err += test111(arr, m, n, p);
  }

  kfree(arr);

  if (!err)
    printf("PASS\n");
  return err ? 1 : 0;
}
