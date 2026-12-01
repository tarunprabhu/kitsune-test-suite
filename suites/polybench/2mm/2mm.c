/**
 * This is the 2mm benchmark from Polybench
 */

#include "kitsune_utils.h"

[[clang::noinline]]
static void init_array(int ni, int nj, int nk, int nl, float *alpha,
                       float *beta, float *A_p, float *B_p, float *C_p,
                       float *D_p) {
  float (*A)[nk] = (float (*)[nk])A_p;
  float (*B)[nj] = (float (*)[nj])B_p;
  float (*C)[nl] = (float (*)[nl])C_p;
  float (*D)[nl] = (float (*)[nl])D_p;

  *alpha = 1.5;
  *beta = 1.2;
  for (int i = 0; i < ni; i++)
    for (int j = 0; j < nk; j++)
      A[i][j] = (float)((i * j + 1) % ni) / ni;
  for (int i = 0; i < nk; i++)
    for (int j = 0; j < nj; j++)
      B[i][j] = (float)(i * (j + 1) % nj) / nj;
  for (int i = 0; i < nj; i++)
    for (int j = 0; j < nl; j++)
      C[i][j] = (float)((i * (j + 3) + 1) % nl) / nl;
  for (int i = 0; i < ni; i++)
    for (int j = 0; j < nl; j++)
      D[i][j] = (float)(i * (j + 2) % nk) / nk;
}

[[clang::noinline]]
static void kernel_2mm(int ni, int nj, int nk, int nl, float alpha, float beta,
                       float *tmp_p, float *A_p, float *B_p, float *C_p,
                       float *D_p) {
  float (*tmp)[nj] = (float (*)[nj])tmp_p;
  float (*A)[nk] = (float (*)[nk])A_p;
  float (*B)[nj] = (float (*)[nj])B_p;
  float (*C)[nl] = (float (*)[nl])C_p;
  float (*D)[nl] = (float (*)[nl])D_p;

  /* D := alpha*A*B*C + beta*D */
  forall(int i = 0; i < ni; i++) {
    forall(int j = 0; j < nj; j++) {
      tmp[i][j] = 0.0;
      for (int k = 0; k < nk; ++k)
        tmp[i][j] += alpha * A[i][k] * B[k][j];
    }
  }

  forall(int i = 0; i < ni; i++) {
    forall(int j = 0; j < nl; j++) {
      D[i][j] *= beta;
      for (int k = 0; k < nj; ++k)
        D[i][j] += tmp[i][k] * C[k][j];
    }
  }
}

int main(int argc, char **argv) {
  int ni = (argc > 1) ? atol(argv[1]) : 16;
  int nj = (argc > 2) ? atol(argv[2]) : 18;
  int nk = (argc > 3) ? atol(argv[3]) : 22;
  int nl = (argc > 4) ? atol(argv[4]) : 24;

  float alpha;
  float beta;
  float *tmp = (float *)kalloc(ni * nj * sizeof(float));
  float *A = (float *)kalloc(ni * nk * sizeof(float));
  float *B = (float *)kalloc(nk * nl * sizeof(float));
  float *C = (float *)kalloc(nj * nl * sizeof(float));
  float *D = (float *)kalloc(ni * nl * sizeof(float));

  init_array(ni, nj, nk, nl, &alpha, &beta, A, B, C, D);
  kernel_2mm(ni, nj, nk, nl, alpha, beta, tmp, A, B, C, D);
  print2f(ni, nl, D);

  kfree(tmp);
  kfree(A);
  kfree(B);
  kfree(C);
  kfree(D);

  return 0;
}
