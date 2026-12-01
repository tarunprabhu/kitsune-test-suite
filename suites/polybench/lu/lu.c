/*
 * This is the lu benchmark from Polybench
 */

#include "kitsune_utils.h"

[[clang::noinline]]
static void init_array(int n, float *A_p) {
  float (*A)[n] = (float (*)[n])A_p;

  for (int i = 0; i < n; i++) {
    for (int j = 0; j <= i; j++)
      A[i][j] = (float)(-j % n) / n + 1;
    for (int j = i + 1; j < n; j++) {
      A[i][j] = 0;
    }
    A[i][i] = 1;
  }

  /* Make the matrix positive semi-definite. */
  /* not necessary for LU, but using same code as cholesky */
  float *B_p = (float *)kalloc(n * n * sizeof(float));
  float (*B)[n] = (float (*)[n])B_p;

  for (int r = 0; r < n; ++r)
    for (int s = 0; s < n; ++s)
      B[r][s] = 0;
  for (int t = 0; t < n; ++t)
    for (int r = 0; r < n; ++r)
      for (int s = 0; s < n; ++s)
        B[r][s] += A[r][t] * A[s][t];
  for (int r = 0; r < n; ++r)
    for (int s = 0; s < n; ++s)
      A[r][s] = B[r][s];

  kfree(B_p);
}

[[clang::noinline]]
static void kernel_lu(int n, float *A_p) {
  float (*A)[n] = (float (*)[n])A_p;

  for (int i = 0; i < n; i++) {
    for (int j = 0; j < i; j++) {
      for (int k = 0; k < j; k++) {
        A[i][j] -= A[i][k] * A[k][j];
      }
      A[i][j] /= A[j][j];
    }
    forall (int j = i; j < n; j++) {
      for (int k = 0; k < i; k++) {
        A[i][j] -= A[i][k] * A[k][j];
      }
    }
  }
}

int main(int argc, char **argv) {
  int n = (argc > 1) ? atol(argv[1]) : 40;

  float *A = (float*)kalloc(n * n * sizeof(float));

  init_array(n, A);
  kernel_lu(n, A);
  print2f(n, n, A);

  kfree(A);

  return 0;
}
