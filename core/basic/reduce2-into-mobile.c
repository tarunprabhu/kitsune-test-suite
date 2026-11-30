// Reduce into mobile buffer.

#include <limits.h>
#include <math.h>
#include <stdio.h>

#include "reduce_utils.h"

[[clang::noinline]]
static int check(int r, int expected) {
  if (r != expected) {
    printf("ERROR. Expected %d. Got %d\n", expected, r);
    return 1;
  }
  return 0;
}

[[clang::noinline]]
static int *alloc(long m, long n) {
  int *buf = (int *)kalloc2(m, n, sizeof(int));
  int (*arr)[n] = (int (*)[n])buf;
  INIT2V(arr, m, n, INT_MAX - 1);
  arr[m / 2][n / 2] = INT_MAX;
  return buf;
}

[[clang::noinline]]
static int test(int *buf, long m, long n, int expected) {
  int *[[kitsune::mobile]] r =
      (int *[[kitsune::mobile]])kitsune_mobile_alloc(sizeof(int));
  *r = INT_MIN;
  int (*arr)[n] = (int (*)[n])buf;

  // clang-format off
  forall (long i = 0; i < m; ++i)
    forall (long j = 0; j < n; ++j)
      __kitsune_reduce((int *)r, KIT_MAX, arr[i][j]);
  // clang-format on

  int err = check(*r, expected);
  kitsune_mobile_free(r);
  return err;
}

int main(int argc, char *argv[]) {
  long m = 31;
  long n = 33;
  if (argc > 1)
    m = atol(argv[1]);
  if (argc > 2)
    n = atol(argv[2]);

  int *arr = alloc(m, n);
  int err = test((int *)arr, m, n, INT_MAX);
  kfree(arr);

  if (!err)
    printf("PASS\n");
  return err ? 1 : 0;
}
