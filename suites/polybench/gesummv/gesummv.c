/*
 * This is the gesummv benchmark from Polybench
 */

#include <math.h>

#include "kitsune_utils.h"

/* Array initialization. */
[[clang::noinline]]
static void init_array(int n, float *alpha, float *beta, float *A_p, float *B_p,
                       float *x) {
  float (*A)[n] = (float (*)[n])A_p;
  float (*B)[n] = (float (*)[n])B_p;

  *alpha = 1.5;
  *beta = 1.2;
  for (int i = 0; i < n; i++) {
    x[i] = (float)(i % n) / n;
    for (int j = 0; j < n; j++) {
      A[i][j] = (float)((i * j + 1) % n) / n;
      B[i][j] = (float)((i * j + 2) % n) / n;
    }
  }
}

[[clang::noinline]]
static void kernel_gesummv(int n, float alpha, float beta, float *A_p,
                           float *B_p, float *tmp, float *x, float *y) {
  float (*A)[n] = (float (*)[n])A_p;
  float (*B)[n] = (float (*)[n])B_p;

  forall (int i = 0; i < n; i++) {
    tmp[i] = 0.0;
    y[i] = 0.0;
    for (int j = 0; j < n; j++) {
      tmp[i] = A[i][j] * x[j] + tmp[i];
      y[i] = B[i][j] * x[j] + y[i];
    }
    y[i] = alpha * tmp[i] + beta * y[i];
  }
}

int main(int argc, char **argv) {
  int n = (argc > 1) ? atol(argv[1]) : 30;

  float alpha;
  float beta;
  float *A = (float *)kalloc(n * n * sizeof(float));
  float *B = (float *)kalloc(n * n * sizeof(float));
  float *tmp = (float *)kalloc(n * sizeof(float));
  float *x = (float *)kalloc(n * sizeof(float));
  float *y = (float *)kalloc(n * sizeof(float));

  init_array(n, &alpha, &beta, A, B, x);
  kernel_gesummv(n, alpha, beta, A, B, tmp, x, y);
  print1f(n, y);

  kfree(A);
  kfree(B);
  kfree(tmp);
  kfree(x);
  kfree(y);

  return 0;
}
