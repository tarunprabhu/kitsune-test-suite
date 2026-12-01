/*
 * This is the syr2k benchmark from Polybench
 */

#include <math.h>

#include "kitsune_utils.h"

[[clang::noinline]]
static void init_array(int n, int m, float *alpha, float *beta, float *C_p,
                       float *A_p, float *B_p) {
  float (*C)[n] = (float (*)[n])C_p;
  float (*A)[m] = (float (*)[m])A_p;
  float (*B)[m] = (float (*)[m])B_p;

  *alpha = 1.5;
  *beta = 1.2;
  for (int i = 0; i < n; i++)
    for (int j = 0; j < m; j++) {
      A[i][j] = (float)((i * j + 1) % n) / n;
      B[i][j] = (float)((i * j + 2) % m) / m;
    }
  for (int i = 0; i < n; i++)
    for (int j = 0; j < n; j++) {
      C[i][j] = (float)((i * j + 3) % n) / m;
    }
}

[[clang::noinline]]
static void kernel_syr2k(int n, int m, float alpha, float beta, float *C_p,
                         float *A_p, float *B_p) {
  float (*C)[n] = (float (*)[n])C_p;
  float (*A)[m] = (float (*)[m])A_p;
  float (*B)[m] = (float (*)[m])B_p;

  // BLAS PARAMS
  // UPLO  = 'L'
  // TRANS = 'N'
  // A is NxM
  // B is NxM
  // C is NxN
  forall (int i = 0; i < n; i++) {
    for (int j = 0; j <= i; j++)
      C[i][j] *= beta;

    for (int k = 0; k < m; k++) {
      for (int j = 0; j <= i; j++) {
        C[i][j] += A[j][k] * alpha * B[i][k] + B[j][k] * alpha * A[i][k];
      }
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
  float *B = (float *)kalloc(n * m * sizeof(float));

  init_array(n, m, &alpha, &beta, C, A, B);
  kernel_syr2k(n, m, alpha, beta, C, A, B);
  print2f(n, n, C);

  kfree(C);
  kfree(A);
  kfree(B);

  return 0;
}
