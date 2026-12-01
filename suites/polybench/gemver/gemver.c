/*
 * This is the gemver benchmark from Polybench
 */

#include <math.h>

#include "kitsune_utils.h"

[[clang::noinline]]
static void init_array(int n, float *alpha, float *beta, float *A_p, float *u1,
                       float *v1, float *u2, float *v2, float *w, float *x,
                       float *y, float *z) {
  float (*A)[n] = (float (*)[n])A_p;

  *alpha = 1.5;
  *beta = 1.2;

  float fn = (float)n;

  for (int i = 0; i < n; i++) {
    u1[i] = i;
    u2[i] = ((i + 1) / fn) / 2.0;
    v1[i] = ((i + 1) / fn) / 4.0;
    v2[i] = ((i + 1) / fn) / 6.0;
    y[i] = ((i + 1) / fn) / 8.0;
    z[i] = ((i + 1) / fn) / 9.0;
    x[i] = 0.0;
    w[i] = 0.0;
    for (int j = 0; j < n; j++)
      A[i][j] = (float)(i * j % n) / n;
  }
}

[[clang::noinline]]
static void kernel_gemver(int n, float alpha, float beta, float *A_p, float *u1,
                          float *v1, float *u2, float *v2, float *w, float *x,
                          float *y, float *z) {
  float (*A)[n] = (float (*)[n])A_p;

  forall (int i = 0; i < n; i++)
    forall (int j = 0; j < n; j++)
      A[i][j] = A[i][j] + u1[i] * v1[j] + u2[i] * v2[j];

  forall (int i = 0; i < n; i++)
    for (int j = 0; j < n; j++)
      x[i] = x[i] + beta * A[j][i] * y[j];

  forall (int i = 0; i < n; i++)
    x[i] = x[i] + z[i];

  forall (int i = 0; i < n; i++)
    for (int j = 0; j < n; j++)
      w[i] = w[i] + alpha * A[i][j] * x[j];
}

int main(int argc, char **argv) {
  int n = (argc > 1) ? atol(argv[1]) : 40;

  float alpha;
  float beta;
  float *A = kalloc(n * n * sizeof(float));
  float *u1 = kalloc(n * sizeof(float));
  float *v1 = kalloc(n * sizeof(float));
  float *u2 = kalloc(n * sizeof(float));
  float *v2 = kalloc(n * sizeof(float));
  float *w = kalloc(n * sizeof(float));
  float *x = kalloc(n * sizeof(float));
  float *y = kalloc(n * sizeof(float));
  float *z = kalloc(n * sizeof(float));

  init_array(n, &alpha, &beta, A, u1, v1, u2, v2, w, x, y, z);
  kernel_gemver(n, alpha, beta, A, u1, v1, u2, v2, w, x, y, z);
  print1f(n, w);

  kfree(A);
  kfree(u1);
  kfree(v1);
  kfree(u2);
  kfree(v2);
  kfree(w);
  kfree(x);
  kfree(y);
  kfree(z);

  return 0;
}
