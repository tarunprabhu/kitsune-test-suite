// Multiple reductions in a loop nest of depth 2.

#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#include "reduce_utils.h"

static const double epsilon = 1e-14;

[[clang::noinline]]
static int check(double r, const double *buf, long m, long n, long p) {
  const double (*arr)[n][p] = (const double (*)[n][p])buf;
  double min = DBL_MAX;
  double max = DBL_MIN;
  for (long i = 0; i < m; ++i) {
    for (long j = 0; j < n; ++j) {
      for (long k = 0; k < n; ++k) {
        min = fmin(min, arr[i][j][k]);
        max = fmax(max, arr[i][j][k]);
      }
    }
  }
  return fabs(r - min * max) > epsilon;
}

[[clang::noinline]]
static double *alloc(long m, long n, long p) {
  double *buf = kalloc3(m, n, p, sizeof(double));
  double (*arr)[n][p] = (double (*)[n][p])buf;
  srand(7);
  for (long i = 0; i < m; ++i)
    for (long j = 0; j < n; ++j)
      for (long k = 0; k < p; ++k)
        arr[i][j][k] = ((double)rand()) / ((double)RAND_MAX);
  return buf;
}

[[clang::noinline]]
static double test(const double *buf, long m, long n, long p) {
  const double (*arr)[n][p] = (const double (*)[n][p])buf;
  double min = 10;
  double max = -10;

  // clang-format off
  forall (long i = 0; i < m; ++i) {
    forall (long j = 0; j < n; ++j) {
      forall (long k = 0; k < p; ++k) {
        __kitsune_reduce(&min, KIT_MIN, arr[i][j][k]);
        __kitsune_reduce(&max, KIT_MAX, arr[i][j][k]);
      }
    }
  }
  // clang-format on

  return min * max;
}

int main(int argc, char *argv[]) {
  uint64_t m = 9;
  uint64_t n = 10;
  uint64_t p = 11;
  if (argc > 1)
    m = atol(argv[1]);
  if (argc > 2)
    n = atol(argv[2]);
  if (argc > 3)
    p = atol(argv[3]);

  double *buf = alloc(m, n, p);
  double result = test(buf, m, n, p);
  int err = check(result, buf, m, n, p);
  kfree(buf);

  if (!err)
    printf("PASS\n");
  else
    printf("FAIL\n");
  return err ? 1 : 0;
}
