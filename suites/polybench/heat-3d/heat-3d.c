/*
 * This is the heat-3d benchmark from Polybench
 */

#include "kitsune_utils.h"

[[clang::noinline]]
static void init_array(int n, float *A_p, float *B_p) {
  float (*A)[n][n] = (float (*)[n][n])A_p;
  float (*B)[n][n] = (float (*)[n][n])B_p;

  for (int i = 0; i < n; i++)
    for (int j = 0; j < n; j++)
      for (int k = 0; k < n; k++)
        A[i][j][k] = B[i][j][k] = (float)(i + j + (n - k)) * 10 / (n);
}

[[clang::noinline]]
static void kernel_heat_3d(int tsteps, int n, float *A_p, float *B_p) {
  float (*A)[n][n] = (float (*)[n][n])A_p;
  float (*B)[n][n] = (float (*)[n][n])B_p;

  for (int t = 1; t <= tsteps; ++t) {
    forall(int i = 1; i < n - 1; i++) {
      forall(int j = 1; j < n - 1; j++) {
        forall(int k = 1; k < n - 1; k++) {
          B[i][j][k] =
              0.125 * (A[i + 1][j][k] - 2.0 * A[i][j][k] + A[i - 1][j][k]) +
              0.125 * (A[i][j + 1][k] - 2.0 * A[i][j][k] + A[i][j - 1][k]) +
              0.125 * (A[i][j][k + 1] - 2.0 * A[i][j][k] + A[i][j][k - 1]) +
              A[i][j][k];
        }
      }
    }

    forall(int i = 1; i < n - 1; i++) {
      forall(int j = 1; j < n - 1; j++) {
        forall(int k = 1; k < n - 1; k++) {
          A[i][j][k] =
              0.125 * (B[i + 1][j][k] - 2.0 * B[i][j][k] + B[i - 1][j][k]) +
              0.125 * (B[i][j + 1][k] - 2.0 * B[i][j][k] + B[i][j - 1][k]) +
              0.125 * (B[i][j][k + 1] - 2.0 * B[i][j][k] + B[i][j][k - 1]) +
              B[i][j][k];
        }
      }
    }
  }
}

int main(int argc, char **argv) {
  int tsteps = (argc > 1) ? atol(argv[1]) : 20;
  int n = (argc > 2) ? atol(argv[2]) : 10;

  float *A = (float *)kalloc(n * n * n * sizeof(float));
  float *B = (float *)kalloc(n * n * n * sizeof(float));

  init_array(n, A, B);
  kernel_heat_3d(tsteps, n, A, B);
  print3f(n, n, n, A);

  kfree(A);

  return 0;
}
