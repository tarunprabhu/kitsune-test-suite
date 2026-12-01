/*
 * This is the jacobi-2d benchmark from Polybench
 */

#include "kitsune_utils.h"

[[clang::noinline]]
static void init_array(int n, float *A_p, float *B_p) {
  float (*A)[n] = (float (*)[n])A_p;
  float (*B)[n] = (float (*)[n])B_p;

  for (int i = 0; i < n; i++)
    for (int j = 0; j < n; j++) {
      A[i][j] = ((float)i * (j + 2) + 2) / n;
      B[i][j] = ((float)i * (j + 3) + 3) / n;
    }
}

[[clang::noinline]]
static void kernel_jacobi_2d(int tsteps, int n, float *A_p, float *B_p) {
  float (*A)[n] = (float (*)[n])A_p;
  float (*B)[n] = (float (*)[n])B_p;

  for (int t = 0; t < tsteps; ++t) {
    forall (int i = 1; i < n - 1; i++)
      forall (int j = 1; j < n - 1; j++)
        B[i][j] = 0.2f * (A[i][j] + A[i][j - 1] + A[i][1 + j] +
                          A[1 + i][j] + A[i - 1][j]);

    forall (int i = 1; i < n - 1; i++)
      forall (int j = 1; j < n - 1; j++)
        A[i][j] = 0.2f * (B[i][j] + B[i][j - 1] + B[i][1 + j] +
                          B[1 + i][j] + B[i - 1][j]);
  }
}

int main(int argc, char **argv) {
  int n = (argc > 1) ? atol(argv[1]) : 30;
  int tsteps = (argc > 2) ? atol(argv[2]) : 20;

  float *A = (float*)kalloc(n * n * sizeof(float));
  float *B = (float*)kalloc(n * n * sizeof(float));

  init_array(n, A, B);
  kernel_jacobi_2d(tsteps, n, A, B);
  print2f(n, n, A);

  kfree(A);
  kfree(B);

  return 0;
}
