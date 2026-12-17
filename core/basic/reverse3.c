// Test that a forall loop nest of depth 2 with induction variables that count
// down works as expected.

#include "kitsune_utils.h"

__attribute__((noinline)) static int *setup(int n) {
  int *buf = (int *)kalloc(n * n * n * sizeof(int));
  for (int i = 0; i < n * n * n; ++i)
    buf[i] = i + 1;
  return buf;
}

__attribute__((noinline)) static void teardown(int *buf) { kfree(buf); }

static int check(const int *buf, int n, long v) {
  const int (*a)[n][n] = (const int (*)[n][n])buf;
  long r = 0;
  for (int i = n; i > 0; --i)
    for (int j = n - 1; j > 1; --j)
      for (int k = n - 2; k > 2; --k)
        r += a[i - 1][j - 1][k - 1];
  if (r != v) {
    printf("FAIL: Expected %ld. Got %ld\n", r, v);
    return 1;
  }
  return 0;
}

static long test(int *buf, int n) {
  const int (*a)[n][n] = (const int (*)[n][n])buf;
  long r = 0;

  // clang-format off
  forall (int i = n; i > 0; --i)
    forall (int j = n - 1; j > 1; --j)
      forall (int k = n - 2; k > 2; --k)
        __kitsune_reduce(&r, KIT_ADD, (long)a[i - 1][j - 1][k - 1]);
  // clang-format on

  return r;
}

int main(int argc, char *argv[]) {
  int n = 11;
  if (argc > 1)
    n = atoi(argv[1]);

  int *buf = setup(n);
  long v = test(buf, n);
  int err = check(buf, n, v);
  teardown(buf);

  return err;
}
