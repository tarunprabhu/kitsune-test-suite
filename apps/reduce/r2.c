#include <kitsune.h>

long add1(long);

long r2(long n) {
  long r = 0;

  // clang-format off
  forall (long i = 0; i < n; ++i) {
    __kitsune_reduce(&r, KIT_ADD, add1(i));
  }
  // clang-format on

  return r;
}
