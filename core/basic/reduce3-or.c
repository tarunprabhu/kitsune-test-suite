// Simple reduction test with loop nest of depth 3 (operator: |)

#include <stdio.h>

#include <kitsune.h>

[[clang::noinline]]
static int check(uint64_t v, uint64_t m, uint64_t n, uint64_t p, int label) {
  uint64_t expected = 0;
  for (uint64_t t = m * n * p; t; t >>= 1)
    expected = (expected << 1) | 1;

  if (v != expected) {
    printf("ERROR in test %d\n", label);
    return label;
  }
  return 0;
}

[[clang::noinline]]
static int test(uint64_t m, uint64_t n, uint64_t p, int label) {
  uint64_t r = 0;

  // clang-format off
  forall (uint64_t i = 0; i < m; ++i) {
    forall (uint64_t j = 0; j < n; ++j) {
      forall (uint64_t k = 0; k < p; ++k) {
        uint64_t v = i * n * p + j * p + k;
        __kitsune_reduce(&r, KIT_OR, v + 1);
      }
    }
  }
  // clang-format on

  return check(r, m, n, p, label);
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
    err += test(1, 1, 10, 12);
    err += test(9, 1, 10, 13);
    err += test(1, 10, 9, 14);
    err += test(11, 11, 1, 15);
  }

  if (!err)
    printf("PASS\n");
  return err ? 1 : 0;
}
