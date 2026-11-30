// Simple reduction test with loop nest of depth 2 (operator: |)

#include <limits.h>
#include <stdio.h>

#include <kitsune.h>

[[clang::noinline]]
static int check(uint64_t v, uint64_t m, uint64_t n, int label) {
  uint64_t expected = 0;
  for (uint64_t t = m * n; t; t >>= 1)
    expected = (expected << 1) | 1;

  if (v != expected) {
    printf("ERROR in test %d\n", label);
    return label;
  }
  return 0;
}

[[clang::noinline]]
static int test(uint64_t m, uint64_t n, int label) {
  uint64_t r = 0;

  // clang-format off
  forall (uint64_t i = 0; i < m; ++i) {
    forall (uint64_t j = 0; j < n; ++j) {
      uint64_t v = i * n + j;
      __kitsune_reduce(&r, KIT_OR, v + 1);
    }
  }
  // clang-format on

  return check(r, m, n, label);
}

int main(int argc, char *argv[]) {
  uint64_t m = 33;
  uint64_t n = 31;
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
