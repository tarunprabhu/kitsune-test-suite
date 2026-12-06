// Simple reduction test of floating point values with loop of depth 1
// (operator: -)

#include <stdio.h>

#include "reduce_utils.h"

[[clang::noinline]]
static int check(double v, double *a, long n) {
  double sum = 0.0;
  for (long i = 0; i < n; ++i)
    sum -= a[i];
  return v != sum;
}

[[clang::noinline]]
static int test(double *a, long n) {
  double r = 0.0;

  // clang-format off
  forall (long i = 0; i < n; ++i) {
    __kitsune_reduce(&r, KIT_SUB, a[i]);
  }
  // clang-format on

  return check(r, a, n);
}

int main(int argc, char *argv[]) {
  long n = 1025;
  if (argc > 1)
    n = atol(argv[1]);

  double *a = kalloc1(n, sizeof(double));
  INIT1(a, n);
  int err = test(a, n);
  kfree(a);

  if (!err)
    printf("PASS\n");
  return err ? 1 : 0;
}
