/*
 * This is the gramschmidt benchmark from Polybench
 */

#include <math.h>

#include "kitsune_utils.h"

[[clang::noinline]]
static void init_array(int m, int n, float *A_p, float *R_p, float *Q_p) {
  float (*A)[n] = (float (*)[n])A_p;
  float (*R)[n] = (float (*)[n])R_p;
  float (*Q)[n] = (float (*)[n])Q_p;

  for (int i = 0; i < m; i++)
    for (int j = 0; j < n; j++) {
      A[i][j] = (((float)((i * j) % m) / m) * 100) + 10;
      Q[i][j] = 0.0;
    }
  for (int i = 0; i < n; i++)
    for (int j = 0; j < n; j++)
      R[i][j] = 0.0;
}

[[clang::noinline]]
static void kernel_gramschmidt(int m, int n, float *A_p, float *R_p,
                               float *Q_p) {
  float (*A)[n] = (float (*)[n])A_p;
  float (*R)[n] = (float (*)[n])R_p;
  float (*Q)[n] = (float (*)[n])Q_p;

  for (int k = 0; k < n; k++) {
    float nrm = 0.0f;

    for (int i = 0; i < m; i++)
      nrm += A[i][k] * A[i][k];
      /* __kitsune_reduce(&nrm, KIT_ADD, A[i][k] * A[i][k]); */

    R[k][k] = sqrtf(nrm);

    forall (int i = 0; i < m; i++)
      Q[i][k] = A[i][k] / R[k][k];

    for (int j = k + 1; j < n; j++) {
      R[k][j] = 0.0f;
      for (int i = 0; i < m; i++)
        R[k][j] += Q[i][k] * A[i][j];
      for (int i = 0; i < m; i++)
        A[i][j] = A[i][j] - Q[i][k] * R[k][j];
    }
  }
}

int main(int argc, char **argv) {
  int m = (argc > 1) ? atol(argv[1]) : 20;
  int n = (argc > 2) ? atol(argv[2]) : 30;

  float *A = (float *)kalloc(m * n * sizeof(float));
  float *R = (float *)kalloc(n * n * sizeof(float));
  float *Q = (float *)kalloc(m * n * sizeof(float));

  init_array(m, n, A, R, Q);
  kernel_gramschmidt(m, n, A, R, Q);
  print2f(m, n, A);

  kfree(A);
  kfree(R);
  kfree(Q);

  return 0;
}
