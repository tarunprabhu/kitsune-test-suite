/*
 * This is the doitgen benchmark from Polybench
 */

#include "kitsune_utils.h"

[[clang::noinline]]
static void init_array(int nr, int nq, int np, float *A_p, float *C4_p) {
  float (*A)[nq][np] = (float (*)[nq][np])A_p;
  float (*C4)[np] = (float (*)[np])C4_p;

  for (int i = 0; i < nr; i++)
    for (int j = 0; j < nq; j++)
      for (int k = 0; k < np; k++)
        A[i][j][k] = (float)((i * j + k) % np) / np;
  for (int i = 0; i < np; i++)
    for (int j = 0; j < np; j++)
      C4[i][j] = (float)(i * j % np) / np;
}

[[clang::noinline]]
static void kernel_doitgen(int nr, int nq, int np, float *A_p, float *C4_p,
                           float *sum) {
  float (*A)[nq][np] = (float (*)[nq][np])A_p;
  float (*C4)[np] = (float (*)[np])C4_p;

  for (int r = 0; r < nr; r++) {
    for (int q = 0; q < nq; q++) {
      forall (int p = 0; p < np; p++) {
        sum[p] = 0.0;
        for (int s = 0; s < np; s++)
          sum[p] += A[r][q][s] * C4[s][p];
      }
      forall (int p = 0; p < np; p++)
        A[r][q][p] = sum[p];
    }
  }
}

int main(int argc, char **argv) {
  int nq = (argc > 1) ? atol(argv[1]) : 8;
  int nr = (argc > 2) ? atol(argv[2]) : 10;
  int np = (argc > 3) ? atol(argv[3]) : 12;

  float *A = (float *)kalloc(nr * nq * np * sizeof(float));
  float *sum = (float *)kalloc(np * sizeof(float));
  float *C4 = (float *)kalloc(np * np * sizeof(float));

  init_array(nr, nq, np, A, C4);
  kernel_doitgen(nr, nq, np, A, C4, sum);
  print3f(nr, nq, np, A);

  kfree(A);
  kfree(sum);
  kfree(C4);

  return 0;
}
