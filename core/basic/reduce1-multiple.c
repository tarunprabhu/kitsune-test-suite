// Multiple reductions in a loop nest of depth 1.

#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#include "reduce_utils.h"

static const double epsilon = 1e-14;

[[clang::noinline]]
static int check(double r, const double *arr, long n) {
  double min = DBL_MAX;
  double max = DBL_MIN;
  for (long i = 0; i < n; ++i) {
    min = fmin(min, arr[i]);
    max = fmax(max, arr[i]);
  }
  return fabs(r - min * max) > epsilon;
}

[[clang::noinline]]
static double *alloc(long n) {
  double *arr = kalloc1(n, sizeof(double));
  srand(7);
  for (long i = 0; i < n; ++i)
    arr[i] = ((double)rand()) / ((double)RAND_MAX);
  return arr;
}

[[clang::noinline]]
static double test(const double *arr, long n) {
  double min = 10;
  double max = -10;

  // clang-format off
  forall (long i = 0; i < n; ++i) {
    __kitsune_reduce(&min, KIT_MIN, arr[i]);
    __kitsune_reduce(&max, KIT_MAX, arr[i]);
  }
  // clang-format on

  return min * max;
}

int main(int argc, char *argv[]) {
  long n = 1025;
  if (argc > 1)
    n = atol(argv[1]);

  double *buf = alloc(n);
  double result = test(buf, n);
  int err = check(result, buf, n);
  kfree(buf);

  if (!err)
    printf("PASS\n");
  else
    printf("FAIL\n");
  return err ? 1 : 0;
}
