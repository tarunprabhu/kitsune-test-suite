// This test intentionally does nothing. The point is to test that the runtime
// is initialized and finalized as expected. This test is expected to be run
// with verbose-mode enabled.

#include <kitsune.h>

#include <stdio.h>

[[clang::noinline]]
void f(int n) {
  // clang-format off
  forall (long i = 0; i < n; ++i)
    printf("Hello");
  printf("\n");
  // clang-format on
}

int main(int argc, char *argv[]) {
  long n = 10;
  if (argc > 1)
    n = atol(argv[1]);

  // We really don't want to run the forall loop, but the loop must be not be
  // DCE'ed by the compiler - otherwise the runtimes won't be linked.
  if (argc > 10392)
    f(n);

  // This is written to stderr to ensure that it appears between the verbose
  // output produced by the runtime. Depending on how the test suite captures
  // and renders the output, writes to stdout may not appear inline with writes
  // to stderr.
  fprintf(stderr, "Done\n");

  return 0;
}
