// Simple reduction test with loop nest of depth 3 (operator: -)

#include <stdio.h>

#include <kitsune.h>

[[clang::noinline]]
static int check(long v, long m, long n, long p, int label) {
  long t = m * n * p;
  if (v != - t * (t + 1) / 2) {
    printf("ERROR in test %d\n", label);
    return label;
  }
  return 0;
}

[[clang::noinline]]
static int test(long m, long n, long p, int label) {
  long r = 0;

  // clang-format off
  forall (long i = 0; i < m; ++i) {
    forall (long j = 0; j < n; ++j) {
      forall (long k = 0; k < p; ++k) {
        long v = i * n * p + j * p + k;
        __kitsune_reduce(&r, KIT_SUB, v + 1);
      }
    }
  }
  // clang-format on

  return check(r, m, n, p, label);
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

  int err = 0;
  err += test(m, n, p, 1);
  if (argc == 1) {
    err += test(0, 0, 0, 2);
    err += test(0, 0, 1, 3);
    err += test(0, 1, 0, 4);
    err += test(0, 1, 1, 5);
    err += test(1, 0, 0, 6);
    err += test(1, 0, 1, 7);
    err += test(1, 1, 0, 8);
    err += test(1, 1, 1, 9);
    err += test(9, 1, 1, 10);
    err += test(1, 11, 1, 11);
    err += test(1, 1, 9, 12);
    err += test(9, 1, 10, 13);
    err += test(1, 10, 9, 14);
    err += test(11, 11, 1, 15);
  }

  if (!err)
    printf("PASS\n");
  return err ? 1 : 0;
}
