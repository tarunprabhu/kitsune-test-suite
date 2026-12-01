/*
 * This is the syrk benchmark from Polybench
 */

#include <math.h>

#include "kitsune_utils.h"

[[clang::noinline]]
static void init_array(int n, int m, float *alpha, float *beta, float *C_p,
                       float *A_p) {
  float (*C)[n] = (float(*)[n])C_p;
  float (*A)[m] = (float(*)[m])A_p;

  *alpha = 1.5;
  *beta = 1.2;
  for (int i = 0; i < n; i++)
    for (int j = 0; j < m; j++)
      A[i][j] = (float)((i * j + 1) % n) / n;
  for (int i = 0; i < n; i++)
    for (int j = 0; j < n; j++)
      C[i][j] = (float)((i * j + 2) % m) / m;
}

[[clang::noinline]]
static void kernel_syrk(int n, int m, float alpha, float beta, float *C_p,
                        float *A_p) {
  float (*C)[n] = (float (*)[n])C_p;
  float (*A)[m] = (float (*)[m])A_p;

  // BLAS PARAMS
  // TRANS = 'N'
  // UPLO  = 'L'
  //  =>  Form  C := alpha*A*A**T + beta*C.
  // A is NxM
  // C is NxN
  forall (int i = 0; i < n; i++) {
    for (int j = 0; j <= i; j++)
      C[i][j] *= beta;

    for (int k = 0; k < m; k++) {
      for (int j = 0; j <= i; j++)
        C[i][j] += alpha * A[i][k] * A[j][k];
    }
  }
}

int main(int argc, char **argv) {
  int m = (argc > 1) ? atol(argv[1]) : 20;
  int n = (argc > 2) ? atol(argv[2]) : 30;

  float alpha;
  float beta;
  float *C = (float *)kalloc(n * n * sizeof(float));
  float *A = (float *)kalloc(n * m * sizeof(float));

  init_array(n, m, &alpha, &beta, C, A);
  kernel_syrk(n, m, alpha, beta, C, A);
  print2f(n, n, C);

  kfree(C);
  kfree(A);

  return 0;
}
