// Simple reduction test with loop nest of depth 1 (operator: MAX)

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
static int test(int *arr, long n, int expected, int label) {
  int r = INT_MIN;

  // clang-format off
  forall (long i = 0; i < n; ++i) {
    __kitsune_reduce(&r, KIT_MAX, arr[i]);
  }
  // clang-format on

  return check(r, expected, label);
}

[[clang::noinline]]
static int testFirst(int *arr, long n) {
  int expect = n + 3;
  INIT1(arr, n);
  arr[0] = expect;
  return test((int *)arr, n, expect, 1);
}

[[clang::noinline]]
static int testLast(int *arr, long n) {
  int expect = n + 5;
  INIT1(arr, n);
  arr[n - 1] = expect;
  return test((int *)arr, n, expect, 2);
}

[[clang::noinline]]
static int testMin(int *arr, long n) {
  int expect = INT_MIN + 1;
  INIT1V(arr, n, INT_MIN);
  arr[n / 2] = expect;
  return test((int *)arr, n, expect, 3);
}

[[clang::noinline]]
static int testMax(int *arr, long n) {
  int expect = INT_MAX;
  INIT1V(arr, n, INT_MAX - 1);
  arr[n / 2] = expect;
  return test((int *)arr, n, expect, 4);
}

[[clang::noinline]]
static int test0(int *arr) {
  arr[0] = 211;
  return test(arr, 0, INT_MIN, 5);
}

[[clang::noinline]]
static int test1(int *arr) {
  arr[0] = 211;
  return test(arr, 1, 211, 6);
}

int main(int argc, char *argv[]) {
  long n = 1025;
  if (argc > 1)
    n = atol(argv[1]);

  int *arr = (int *)kalloc1(n, sizeof(int));

  int err = 0;
  err += testFirst(arr, n);
  err += testLast(arr, n);
  err += testMin(arr, n);
  err += testMax(arr, n);
  if (argc == 1) {
    err += test0(arr);
    err += test1(arr);
  }

  kfree(arr);

  if (!err)
    printf("PASS\n");
  return err ? 1 : 0;
}
