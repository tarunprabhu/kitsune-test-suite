// Simple reduction test of floating point values with loop nest of depth 3
// (operator: -)

#include <stdio.h>

#include "reduce_utils.h"

[[clang::noinline]]
static int check(double v, double *buf, long m, long n, long p) {
  double (*a)[n][p] = (double (*)[n][p])buf;
  double sum = 0.0;
  for (long i = 0; i < m; ++i)
    for (long j = 0; j < n; ++j)
      for (long k = 0; k < p; ++k)
        sum -= a[i][j][k];
  return v != sum;
}

[[clang::noinline]]
static int test(double *buf, long m, long n, long p) {
  double r = 0;
  double (*a)[n][p] = (double (*)[n][p])buf;

  // clang-format off
  forall (long i = 0; i < m; ++i) {
    forall (long j = 0; j < n; ++j) {
      forall (long k = 0; k < p; ++k) {
        __kitsune_reduce(&r, KIT_SUB, a[i][j][k]);
      }
    }
  }
  // clang-format on

  return check(r, buf, m, n, p);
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

  double *buf = kalloc3(m, n, p, sizeof(double));
  double (*a)[n][p] = (double (*)[n][p])buf;
  INIT3(a, m, n, p);
  int err = test(buf, m, n, p);
  kfree(buf);

  if (!err)
    printf("PASS\n");
  return err ? 1 : 0;
}
