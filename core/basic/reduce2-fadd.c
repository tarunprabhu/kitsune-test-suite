// Simple reduction test of floating point values with loop nest of depth 2
// (operator: +)

#include <stdio.h>

#include "reduce_utils.h"

[[clang::noinline]]
static int check(double v, double *buf, long m, long n) {
  double (*a)[n] = (double (*)[n])buf;
  double sum = 0.0;
  for (long i = 0; i < m; ++i)
    for (long j = 0; j < n; ++j)
      sum += a[i][j];
  return v != sum;
}

[[clang::noinline]]
static int test(double *buf, long m, long n) {
  double r = 0;
  double (*a)[n] = (double (*)[n])buf;

  // clang-format off
  forall (long i = 0; i < m; ++i) {
    forall (long j = 0; j < n; ++j) {
      __kitsune_reduce(&r, KIT_ADD, a[i][j]);
    }
  }
  // clang-format on

  return check(r, buf, m, n);
}

int main(int argc, char *argv[]) {
  long m = 31;
  long n = 33;
  if (argc > 1)
    m = atol(argv[1]);
  if (argc > 2)
    n = atol(argv[2]);

  double *buf = kalloc2(m, n, sizeof(double));
  double (*a)[n] = (double (*)[n])buf;
  INIT2(a, m, n);
  int err = test(buf, m, n);
  kfree(buf);

  if (!err)
    printf("PASS\n");
  return err ? 1 : 0;
}
