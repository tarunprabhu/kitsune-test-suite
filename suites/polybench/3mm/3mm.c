/**
 * This is the 3mm benchmark from Polybench
 */

#include "kitsune_utils.h"

[[clang::noinline]]
static void init_array(int ni, int nj, int nk, int nl, int nm, float *A_p,
                       float *B_p, float *C_p, float *D_p) {
  float (*A)[nk] = (float (*)[nk])A_p;
  float (*B)[nj] = (float (*)[nj])B_p;
  float (*C)[nm] = (float (*)[nm])C_p;
  float (*D)[nl] = (float (*)[nl])D_p;

  for (int i = 0; i < ni; i++)
    for (int j = 0; j < nk; j++)
      A[i][j] = (float)((i * j + 1) % ni) / (5 * ni);
  for (int i = 0; i < nk; i++)
    for (int j = 0; j < nj; j++)
      B[i][j] = (float)((i * (j + 1) + 2) % nj) / (5 * nj);
  for (int i = 0; i < nj; i++)
    for (int j = 0; j < nm; j++)
      C[i][j] = (float)(i * (j + 3) % nl) / (5 * nl);
  for (int i = 0; i < nm; i++)
    for (int j = 0; j < nl; j++)
      D[i][j] = (float)((i * (j + 2) + 2) % nk) / (5 * nk);
}

[[clang::noinline]]
static void kernel_3mm(int ni, int nj, int nk, int nl, int nm, float *E_p,
                       float *A_p, float *B_p, float *F_p, float *C_p,
                       float *D_p, float *G_p) {
  float (*E)[nj] = (float (*)[nj])E_p;
  float (*A)[nk] = (float (*)[nk])A_p;
  float (*B)[nj] = (float (*)[nj])B_p;
  float (*F)[nl] = (float (*)[nl])F_p;
  float (*C)[nm] = (float (*)[nm])C_p;
  float (*D)[nl] = (float (*)[nl])D_p;
  float (*G)[nl] = (float (*)[nl])G_p;

  /* E := A*B */
  forall(int i = 0; i < ni; i++) {
    forall(int j = 0; j < nj; j++) {
      E[i][j] = 0.0;
      for (int k = 0; k < nk; ++k)
        E[i][j] += A[i][k] * B[k][j];
    }
  }

  /* F := C*D */
  forall(int i = 0; i < nj; i++) {
    forall(int j = 0; j < nl; j++) {
      F[i][j] = 0.0;
      for (int k = 0; k < nm; ++k)
        F[i][j] += C[i][k] * D[k][j];
    }
  }

  /* G := E*F */
  forall(int i = 0; i < ni; i++) {
    forall(int j = 0; j < nl; j++) {
      G[i][j] = 0.0;
      for (int k = 0; k < nj; ++k)
        G[i][j] += E[i][k] * F[k][j];
    }
  }
}

int main(int argc, char **argv) {
  int ni = (argc > 1) ? atol(argv[1]) : 16;
  int nj = (argc > 2) ? atol(argv[2]) : 18;
  int nk = (argc > 3) ? atol(argv[3]) : 20;
  int nl = (argc > 4) ? atol(argv[4]) : 22;
  int nm = (argc > 5) ? atol(argv[5]) : 24;

  float *E = (float *)kalloc(ni * nj * sizeof(float));
  float *A = (float *)kalloc(ni * nk * sizeof(float));
  float *B = (float *)kalloc(nk * nj * sizeof(float));
  float *F = (float *)kalloc(nj * nl * sizeof(float));
  float *C = (float *)kalloc(nj * nm * sizeof(float));
  float *D = (float *)kalloc(nm * nl * sizeof(float));
  float *G = (float *)kalloc(ni * nl * sizeof(float));

  init_array(ni, nj, nk, nl, nm, A, B, C, D);
  kernel_3mm(ni, nj, nk, nl, nm, E, A, B, F, C, D, G);
  print2f(ni, nl, G);

  kfree(E);
  kfree(A);
  kfree(B);
  kfree(F);
  kfree(C);
  kfree(D);
  kfree(G);

  return 0;
}
