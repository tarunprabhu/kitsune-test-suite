// Simple reduction test of floating point values with loop nest of depth 1
// (operator: maximum)

#include <float.h>
#include <math.h>
#include <stdio.h>

#include "reduce_utils.h"

[[clang::noinline]]
float *alloc(long n) {
  float *a = kalloc1(n, sizeof(float));
  INIT1(a, n);
  a[n / 2] = NAN;
  return a;
}

[[clang::noinline]]
static int test(float *a, long n) {
  float r = FLT_MIN;

  // clang-format off
  forall (long i = 0; i < n; ++i) {
    __kitsune_reduce(&r, KIT_MAXIMUM, a[i]);
  }
  // clang-format on

  return !isnan(r);
}

int main(int argc, char *argv[]) {
  long n = 1025;
  if (argc > 1)
    n = atol(argv[1]);

  float *buf = alloc(n);
  int err = test(buf, n);
  kfree(buf);

  printf("%s\n", err ? "FAIL" : "PASS");
  return err ? 1 : 0;
}
