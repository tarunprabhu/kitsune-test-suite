// Simple reduction test with loop nest of depth 2 (operator: -)

#include <stdio.h>

#include <kitsune.h>

[[clang::noinline]]
static int check(long v, long m, long n, int label) {
  long p = m * n;
  if (v != - p * (p + 1) / 2) {
    printf("ERROR in test %d\n", label);
    return label;
  }
  return 0;
}

[[clang::noinline]]
static int test(long m, long n, int label) {
  long r = 0;

  // clang-format off
  forall (long i = 0; i < m; ++i) {
    forall (long j = 0; j < n; ++j) {
      long v = i * n + j;
      __kitsune_reduce(&r, KIT_SUB, v + 1);
    }
  }
  // clang-format on

  return check(r, m, n, label);
}

int main(int argc, char *argv[]) {
  long m = 31;
  long n = 33;
  if (argc > 1)
    m = atol(argv[1]);
  if (argc > 2)
    n = atol(argv[2]);

  int err = 0;
  err += test(m, n, 1);
  if (argc == 1) {
    err += test(0, 0, 2);
    err += test(0, 1, 3);
    err += test(1, 0, 4);
    err += test(1, 1, 5);
    err += test(2, 1, 6);
    err += test(1, 2, 7);
    err += test(2, 2, 8);
    err += test(31, 1, 9);
    err += test(1, 33, 10);
    err += test(31, 2, 11);
    err += test(2, 33, 12);
  }

  if (!err)
    printf("PASS\n");
  return err ? 1 : 0;
}
