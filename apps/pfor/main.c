// Multi-file vector addition benchmark. This is purely to test LTO.

#include <stdio.h>
#include <stdlib.h>

#include <kitsune.h>

int add(const int *[[kitsune::mobile]] a, const int *[[kitsune::mobile]],
        long i);

[[clang::noinline]]
static void setup(int *[[kitsune::mobile]] a, int *[[kitsune::mobile]] b,
                  int *[[kitsune::mobile]] c, long n) {
  srand(7);
  for (long i = 0; i < n; ++i) {
    a[i] = rand();
    b[i] = rand();
    c[i] = 0;
  }
}

[[clang::noinline]]
static void teardown(int *[[kitsune::mobile]] a, int *[[kitsune::mobile]] b,
                     int *[[kitsune::mobile]] c) {
  kitsune_mobile_free(a);
  kitsune_mobile_free(b);
  kitsune_mobile_free(c);
}

[[clang::noinline]]
static long check(const int *[[kitsune::mobile]] c,
                  const int *[[kitsune::mobile]] a,
                  const int *[[kitsune::mobile]] b, long n) {
  for (long i = 0; i < n; ++i)
    if (c[i] != a[i] + b[i])
      return i + 1;
  return 0;
}

[[clang::noinline]]
void vecadd(int *[[kitsune::mobile]] c, const int *[[kitsune::mobile]] a,
         const int *[[kitsune::mobile]] b, long n) {
  // clang-format off
  forall (long i = 0; i < n; ++i) {
    c[i] = add(a, b, i);
  }
  // clang-format on
}

int main(int argc, char *argv[]) {
  long n = 1025;
  if (argc > 1)
    n = atol(argv[1]);

  int *[[kitsune::mobile]] a =
      (int *[[kitsune::mobile]])kitsune_mobile_alloc(n * sizeof(int));
  int *[[kitsune::mobile]] b =
      (int *[[kitsune::mobile]])kitsune_mobile_alloc(n * sizeof(int));
  int *[[kitsune::mobile]] c =
      (int *[[kitsune::mobile]])kitsune_mobile_alloc(n * sizeof(int));

  setup(a, b, c, n);
  vecadd(c, a, b, n);
  long err = check(c, a, b, n);
  teardown(a, b, c);

  if (err)
    printf("ERROR at index %ld\n", err - 1);
  else
    printf("PASS\n");
  return err ? 1 : 0;
}
