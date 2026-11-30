// Multiple reductions in a loop nest of depth 2.

#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#include "reduce_utils.h"

static const double epsilon = 1e-14;

[[clang::noinline]]
static int check(double r, const double *buf, long m, long n) {
  const double (*arr)[n] = (const double (*)[n])buf;
  double min = DBL_MAX;
  double max = DBL_MIN;
  for (long i = 0; i < m; ++i) {
    for (long j = 0; j < n; ++j) {
      min = fmin(min, arr[i][j]);
      max = fmax(max, arr[i][j]);
    }
  }
  return fabs(r - min * max) > epsilon;
}

[[clang::noinline]]
static double *alloc(long m, long n) {
  double *buf = kalloc2(m, n, sizeof(double));
  double (*arr)[n] = (double (*)[n])buf;
  srand(7);
  for (long i = 0; i < m; ++i)
    for (long j = 0; j < n; ++j)
      arr[i][j] = ((double)rand()) / ((double)RAND_MAX);
  return buf;
}

[[clang::noinline]]
static double test(const double *buf, long m, long n) {
  const double (*arr)[n] = (const double (*)[n])buf;
  double min = 10;
  double max = -10;

  // clang-format off
  forall (long i = 0; i < m; ++i) {
    forall (long j = 0; j < n; ++j) {
      __kitsune_reduce(&min, KIT_MIN, arr[i][j]);
      __kitsune_reduce(&max, KIT_MAX, arr[i][j]);
    }
  }
  // clang-format on

  return min * max;
}

int main(int argc, char *argv[]) {
  uint64_t m = 33;
  uint64_t n = 31;
  if (argc > 1)
    m = atol(argv[1]);
  if (argc > 2)
    n = atol(argv[2]);

  double *buf = alloc(m, n);
  double result = test(buf, m, n);
  int err = check(result, buf, m, n);
  kfree(buf);

  if (!err)
    printf("PASS\n");
  else
    printf("FAIL\n");
  return err ? 1 : 0;
}
