// Test that a forall loop with an induction variable that counts down works as
// expected.

#include "kitsune_utils.h"

__attribute__((noinline)) static int *setup(int n) {
  int *buf = (int *)kalloc(n * sizeof(int));
  for (int i = 0; i < n; ++i)
    buf[i] = n - i;
  return buf;
}

__attribute__((noinline)) static void teardown(int *buf) { kfree(buf); }

static int check(int *buf, int n) {
  for (int i = 0; i < n; ++i) {
    if (buf[i] != i + 1) {
      printf("ERROR: Mismatch at %d. Expected %d. Got %d\n", i, i + 1, buf[i]);
      return 1;
    }
  }
  return 0;
}

static void test(int *buf, int n) {
  forall(int i = n; i > n / 2; --i) {
    int t = buf[i - 1];
    buf[i - 1] = buf[n - i];
    buf[n - i] = t;
  }
}

int main(int argc, char *argv[]) {
  int n = 1025;
  if (argc > 1)
    n = atoi(argv[1]);

  int *buf = setup(n);
  test(buf, n);
  int err = check(buf, n);
  teardown(buf);

  return err;
}
