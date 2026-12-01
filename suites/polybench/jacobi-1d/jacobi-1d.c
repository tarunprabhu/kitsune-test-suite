/*
 * This is the jacobi-1d benchmark from Polybench
 */

#include "kitsune_utils.h"

[[clang::noinline]]
static void init_array(int n, float *A, float *B) {
  for (int i = 0; i < n; i++) {
    A[i] = ((float)i + 2) / n;
    B[i] = ((float)i + 3) / n;
  }
}

[[clang::noinline]]
static void kernel_jacobi_1d(int tsteps, int n, float *A, float *B) {
  for (int t = 0; t < tsteps; ++t) {
    forall(int i = 1; i < n - 1; i++)
      B[i] = 0.33333f * (A[i - 1] + A[i] + A[i + 1]);

    forall(int i = 1; i < n - 1; i++)
      A[i] = 0.33333f * (B[i - 1] + B[i] + B[i + 1]);
  }
}

int main(int argc, char **argv) {
  int n = (argc > 1) ? atol(argv[1]) : 30;
  int tsteps = (argc > 2) ? atol(argv[2]) : 20;

  float *A = (float *)kalloc(n * sizeof(float));
  float *B = (float *)kalloc(n * sizeof(float));

  init_array(n, A, B);
  kernel_jacobi_1d(tsteps, n, A, B);
  print1f(n, A);

  kfree(A);
  kfree(B);

  return 0;
}
