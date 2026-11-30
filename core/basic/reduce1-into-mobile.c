// Reduce into a mobile buffer.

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
static int *alloc(long n) {
  int *arr = (int *)kalloc1(n, sizeof(int));
  INIT1V(arr, n, INT_MAX - 1);
  arr[n / 2] = INT_MAX;
  return arr;
}

[[clang::noinline]]
static int test(int *arr, long n, int expected) {
  int *[[kitsune::mobile]] r =
      (int *[[kitsune::mobile]])kitsune_mobile_alloc(sizeof(int));
  *r = INT_MIN;

  // clang-format off
  forall (long i = 0; i < n; ++i) {
    __kitsune_reduce((int *)r, KIT_MAX, arr[i]);
  }
  // clang-format on

  int err = check(*r, expected);
  kitsune_mobile_free(r);
  return err;
}

int main(int argc, char *argv[]) {
  long n = 1025;
  if (argc > 1)
    n = atol(argv[1]);

  int *arr = alloc(n);
  int err = test((int *)arr, n, INT_MAX);
  kfree(arr);

  if (!err)
    printf("PASS\n");
  return err ? 1 : 0;
}
