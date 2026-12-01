/*
 * This is the gemm benchmark from Polybench
 */

#include <math.h>

#include "kitsune_utils.h"

[[clang::noinline]]
static void init_array(int ni, int nj, int nk, float *alpha, float *beta,
                       float *C_p, float *A_p, float *B_p) {
  float (*C)[nj] = (float (*)[nj])C_p;
  float (*A)[nk] = (float (*)[nk])A_p;
  float (*B)[nj] = (float (*)[nj])B_p;

  *alpha = 1.5;
  *beta = 1.2;
  for (int i = 0; i < ni; i++)
    for (int j = 0; j < nj; j++)
      C[i][j] = (float)((i * j + 1) % ni) / ni;
  for (int i = 0; i < ni; i++)
    for (int j = 0; j < nk; j++)
      A[i][j] = (float)(i * (j + 1) % nk) / nk;
  for (int i = 0; i < nk; i++)
    for (int j = 0; j < nj; j++)
      B[i][j] = (float)(i * (j + 2) % nj) / nj;
}

[[clang::noinline]]
static void kernel_gemm(int ni, int nj, int nk, float alpha, float beta,
                        float *C_p, float *A_p, float *B_p) {
  float (*C)[nj] = (float (*)[nj])C_p;
  float (*A)[nk] = (float (*)[nk])A_p;
  float (*B)[nj] = (float (*)[nj])B_p;

  // BLAS PARAMS
  // TRANSA = 'N'
  // TRANSB = 'N'
  //  => Form C := alpha*A*B + beta*C,
  // A is NIxNK
  // B is NKxNJ
  // C is NIxNJ
  for(int i = 0; i < ni; i++) {
    forall (int j = 0; j < nj; j++)
      C[i][j] *= beta;
    for (int k = 0; k < nk; k++) {
      forall (int j = 0; j < nj; j++)
        C[i][j] += alpha * A[i][k] * B[k][j];
    }
  }
}

int main(int argc, char **argv) {
  int ni = (argc > 1) ? atol(argv[1]) : 20;
  int nj = (argc > 2) ? atol(argv[2]) : 25;
  int nk = (argc > 3) ? atol(argv[3]) : 30;

  float alpha;
  float beta;
  float *C = kalloc(ni * nj * sizeof(float));
  float *A = kalloc(ni * nk * sizeof(float));
  float *B = kalloc(nk * nj * sizeof(float));

  init_array(ni, nj, nk, &alpha, &beta, C, A, B);
  kernel_gemm(ni, nj, nk, alpha, beta, C, A, B);
  print2f(ni, nj, C);

  kfree(C);
  kfree(A);
  kfree(B);

  return 0;
}
