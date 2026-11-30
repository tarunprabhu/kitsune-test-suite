// Simple reduction test of floating point values with loop nest of depth 2
// (operator: maximum)

#include <float.h>
#include <math.h>
#include <stdio.h>

#include "reduce_utils.h"

[[clang::noinline]]
float *alloc(long m, long n) {
  float *buf = kalloc2(m, n, sizeof(float));
  float (*a)[n] = (float (*)[n])buf;
  INIT2(a, m, n);
  a[m / 2][n / 2] = NAN;
  return buf;
}

[[clang::noinline]]
static int test(float *buf, long m, long n) {
  float r = FLT_MIN;
  float (*a)[n] = (float (*)[n])buf;

  // clang-format off
  forall (long i = 0; i < m; ++i) {
    forall (long j = 0; j < n; ++j) {
      __kitsune_reduce(&r, KIT_MAXIMUM, a[i][j]);
    }
  }
  // clang-format on

  return !isnan(r);
}

int main(int argc, char *argv[]) {
  long m = 31;
  long n = 33;
  if (argc > 1)
    m = atol(argv[1]);
  if (argc > 2)
    n = atol(argv[2]);

  float *buf = alloc(m, n);
  int err = test(buf, m, n);
  kfree(buf);

  printf("%s\n", err ? "FAIL" : "PASS");
  return err ? 1 : 0;
}
