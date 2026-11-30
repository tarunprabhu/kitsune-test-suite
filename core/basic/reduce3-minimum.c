// Simple reduction test of floating point values with loop nest of depth 3
// (operator: minimum)

#include <float.h>
#include <math.h>
#include <stdio.h>

#include "reduce_utils.h"

[[clang::noinline]]
float *alloc(long m, long n, long p) {
  float *buf = kalloc3(m, n, p, sizeof(float));
  float (*a)[n][p] = (float (*)[n][p])buf;
  INIT3(a, m, n, p);
  a[m / 2][n / 2][p / 2] = NAN;
  return buf;
}

[[clang::noinline]]
static int test(float *buf, long m, long n, long p) {
  float r = FLT_MAX;
  float (*a)[n][p] = (float (*)[n][p])buf;

  // clang-format off
  forall (long i = 0; i < m; ++i) {
    forall (long j = 0; j < n; ++j) {
      forall (long k = 0; k < p; ++k) {
        __kitsune_reduce(&r, KIT_MINIMUM, a[i][j][k]);
      }
    }
  }
  // clang-format on

  return !isnan(r);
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

  float *buf = alloc(m, n, p);
  int err = test(buf, m, n, p);
  kfree(buf);

  printf("%s\n", err ? "FAIL" : "PASS");
  return err ? 1 : 0;
}
