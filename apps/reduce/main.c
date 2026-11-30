// Multi-file reduction test. Each file containing a call to the
// __kitsune_reduce intrinsic will generate a reducer function. This checks that
// these duplicate functions are handled correctly.

#include <stdio.h>
#include <stdlib.h>

#include <kitsune.h>

long add1(long n);
long r2(long n);

[[clang::noinline]]
long r1(long n) {
  long r = 0;

  // clang-format off
  forall (long i = 0; i < n; ++i) {
    __kitsune_reduce(&r, KIT_ADD, add1(i));
  }
  // clang-format on

  return r;
}

int main(int argc, char *argv[]) {
  long n = 1025;
  if (argc > 1)
    n = atol(argv[1]);

  long sum = 0;
  sum += r1(n);
  sum += r2(n);

  int err = sum != n * (n + 1);
  printf("%s\n", err ? "FAIL" : "PASS");
  return err ? 1 : 0;
}
