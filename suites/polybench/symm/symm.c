/*
 * This is the symm benchmark from Polybench
 */

#include <math.h>

#include "kitsune_utils.h"

[[clang::noinline]]
static void init_array(int m, int n, float *alpha, float *beta, float *C_p,
                       float *A_p, float *B_p) {
  float (*C)[n] = (float (*)[n])C_p;
  float (*A)[m] = (float (*)[m])A_p;
  float (*B)[n] = (float (*)[n])B_p;

  *alpha = 1.5;
  *beta = 1.2;
  for (int i = 0; i < m; i++)
    for (int j = 0; j < n; j++) {
      C[i][j] = (float)((i + j) % 100) / m;
      B[i][j] = (float)((n + i - j) % 100) / m;
    }
  for (int i = 0; i < m; i++) {
    for (int j = 0; j <= i; j++)
      A[i][j] = (float)((i + j) % 100) / m;
    for (int j = i + 1; j < m; j++)
      A[i][j] = -999; // regions of arrays that should not be used
  }
}

[[clang::noinline]]
static void kernel_symm(int m, int n, float alpha, float beta, float *C_p,
                        float *A_p, float *B_p) {
  float (*C)[n] = (float (*)[n])C_p;
  float (*A)[m] = (float (*)[m])A_p;
  float (*B)[n] = (float (*)[n])B_p;

  // BLAS PARAMS
  // SIDE = 'L'
  // UPLO = 'L'
  //  =>  Form  C := alpha*A*B + beta*C
  //  A is MxM
  //  B is MxN
  //  C is MxN
  // note that due to Fortran array layout, the code below more closely
  // resembles upper triangular case in BLAS
  for (int i = 0; i < m; i++)
    forall (int j = 0; j < n; j++) {
      float temp2 = 0;
      for (int k = 0; k < i; k++) {
        C[k][j] += alpha * B[i][j] * A[i][k];
        temp2 += B[k][j] * A[i][k];
      }
      C[i][j] = beta * C[i][j] + alpha * B[i][j] * A[i][i] + alpha * temp2;
    }
}

int main(int argc, char **argv) {
  int m = (argc > 1) ? atol(argv[1]) : 20;
  int n = (argc > 2) ? atol(argv[2]) : 30;

  float alpha;
  float beta;
  float *C = (float*)kalloc(m * n * sizeof(float));
  float *A = (float*)kalloc(m * m * sizeof(float));
  float *B = (float*)kalloc(m * n * sizeof(float));

  init_array(m, n, &alpha, &beta, C, A, B);
  kernel_symm(m, n, alpha, beta, C, A, B);
  print2f(m, n, C);

  kfree(C);
  kfree(A);
  kfree(B);

  return 0;
}
