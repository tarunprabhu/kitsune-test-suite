/*
 * This is the seidel-2d benchmark from Polybench
 */

#include "kitsune_utils.h"

[[clang::noinline]]
static void init_array(int n, float *A_p) {
  float (*A)[n] = (float (*)[n])A_p;

  for (int i = 0; i < n; i++)
    for (int j = 0; j < n; j++)
      A[i][j] = ((float)i * (j + 2) + 2) / n;
}

[[clang::noinline]]
static void kernel_seidel_2d(int tsteps, int n, float *A_p) {
  float (*A)[n] = (float (*)[n])A_p;

  for (int t = 0; t < tsteps; ++t)
    forall (int i = 1; i <= n - 2; i++)
      forall (int j = 1; j <= n - 2; j++)
        A[i][j] = (A[i - 1][j - 1] + A[i - 1][j] + A[i - 1][j + 1] +
                   A[i][j - 1] + A[i][j] + A[i][j + 1] + A[i + 1][j - 1] +
                   A[i + 1][j] + A[i + 1][j + 1]) /
                  9.0;
}

int main(int argc, char **argv) {
  int tsteps = (argc > 1) ? atol(argv[1]) : 20;
  int n = (argc > 2) ? atol(argv[2]) : 40;

  float *A = (float *)kalloc(n * n * sizeof(float));

  init_array(n, A);
  kernel_seidel_2d(tsteps, n, A);
  print2f(n, n, A);

  kfree(A);

  return 0;
}
