// Simple reduction test with loop nest of depth 2 (operator: MAX)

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
static int test(int *buf, long m, long n, int expected, int label) {
  int r = INT_MIN;
  int (*arr)[n] = (int (*)[n])buf;

  // clang-format off
  forall (long i = 0; i < m; ++i) {
    forall (long j = 0; j < n; ++j) {
      __kitsune_reduce(&r, KIT_MAX, arr[i][j]);
    }
  }
  // clang-format on

  return check(r, expected, label);
}

[[clang::noinline]]
static int testFirst(int *buf, long m, long n) {
  int expect = m * n + 3;
  int (*arr)[n] = (int (*)[n])buf;
  INIT2(arr, m, n);
  arr[0][0] = expect;
  return test((int *)arr, m, n, expect, 1);
}

[[clang::noinline]]
static int testLast(int *buf, long m, long n) {
  int expect = m * n + 5;
  int (*arr)[n] = (int (*)[n])buf;
  INIT2(arr, m, n);
  arr[m - 1][n - 1] = expect;
  return test((int *)arr, m, n, expect, 2);
}

[[clang::noinline]]
static int testMin(int *buf, long m, long n) {
  int expect = INT_MIN + 1;
  int (*arr)[n] = (int (*)[n])buf;
  INIT2V(arr, m, n, INT_MIN);
  arr[m / 2][n / 2] = expect;
  return test((int *)arr, m, n, expect, 3);
}

[[clang::noinline]]
static int testMax(int *buf, long m, long n) {
  int expect = INT_MAX;
  int (*arr)[n] = (int (*)[n])buf;
  INIT2V(arr, m, n, INT_MAX - 1);
  arr[m / 2][n / 2] = expect;
  return test((int *)arr, m, n, expect, 4);
}

[[clang::noinline]]
static int test00(int *buf, long m, long n) {
  int (*arr)[n] = (int (*)[n])buf;
  arr[0][0] = 97;
  return test((int *)arr, 0, 0, INT_MIN, 5);
}

[[clang::noinline]]
static int test01(int *buf, long m, long n) {
  int (*arr)[n] = (int (*)[n])buf;
  arr[0][0] = 97;
  return test((int *)arr, 0, 1, INT_MIN, 6);
}

[[clang::noinline]]
static int test10(int *buf, long m, long n) {
  int (*arr)[n] = (int (*)[n])buf;
  arr[0][0] = 97;
  return test((int *)arr, 1, 0, INT_MIN, 7);
}

[[clang::noinline]]
static int test11(int *buf, long m, long n) {
  int (*arr)[n] = (int (*)[n])buf;
  arr[0][0] = 97;
  return test((int *)arr, 1, 1, 97, 8);
}

int main(int argc, char *argv[]) {
  long m = 31;
  long n = 33;
  if (argc > 1)
    m = atol(argv[1]);
  if (argc > 2)
    n = atol(argv[2]);

  int *arr = (int *)kalloc2(m, n, sizeof(int));

  int err = 0;
  err += testFirst(arr, m, n);
  err += testLast(arr, m, n);
  err += testMin(arr, m, n);
  err += testMax(arr, m, n);
  if (argc == 1) {
    err += test00(arr, m, n);
    err += test01(arr, m, n);
    err += test10(arr, m, n);
    err += test11(arr, m, n);
  }

  kfree(arr);

  if (!err)
    printf("PASS\n");
  return err ? 1 : 0;
}
