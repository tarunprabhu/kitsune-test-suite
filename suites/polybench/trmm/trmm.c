/*
 * This is the trmm benchmark from Polybench
 */

#include <math.h>

#include "kitsune_utils.h"

[[clang::noinline]]
static void init_array(int m, int n, float *alpha, float *A_p, float *B_p) {
  float (*A)[m] = (float (*)[m])A_p;
  float (*B)[n] = (float (*)[n])B_p;

  *alpha = 1.5;
  for (int i = 0; i < m; i++) {
    for (int j = 0; j < i; j++) {
      A[i][j] = (float)((i + j) % m) / m;
    }
    A[i][i] = 1.0;
    for (int j = 0; j < n; j++) {
      B[i][j] = (float)((n + (i - j)) % n) / n;
    }
  }
}

[[clang::noinline]]
static void kernel_trmm(int m, int n, float alpha, float *A_p, float *B_p) {
  float (*A)[m] = (float (*)[m])A_p;
  float (*B)[n] = (float (*)[n])B_p;

  // BLAS parameters
  // SIDE   = 'L'
  // UPLO   = 'L'
  // TRANSA = 'T'
  // DIAG   = 'U'
  //  => Form  B := alpha*A**T*B.
  //  A is MxM
  //  B is MxN
  for (int i = 0; i < m; i++) {
    forall (int j = 0; j < n; j++) {
      for (int k = i + 1; k < m; k++)
        B[i][j] += A[k][i] * B[k][j];
      B[i][j] = alpha * B[i][j];
    }
  }
}

int main(int argc, char **argv) {
  int m = (argc > 1) ? atol(argv[1]) : 20;
  int n = (argc > 2) ? atol(argv[2]) : 30;

  float alpha;
  float *A = (float *)kalloc(m * m * sizeof(float));
  float *B = (float *)kalloc(m * n * sizeof(float));

  init_array(m, n, &alpha, A, B);
  kernel_trmm(m, n, alpha, A, B);
  print2f(m, n, B);

  kfree(A);
  kfree(B);

  return 0;
}
