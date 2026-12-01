/**
 * This is the atax benchmark from Polybench
 */

#include "kitsune_utils.h"

[[clang::noinline]]
static void init_array(int m, int n, float *A_p, float *x) {
  float (*A)[n] = (float (*)[n])A_p;
  float fn;
  fn = (float)n;

  for (int i = 0; i < n; i++)
    x[i] = 1 + (i / fn);
  for (int i = 0; i < m; i++)
    for (int j = 0; j < n; j++)
      A[i][j] = (float)((i + j) % n) / (5 * m);
}

[[clang::noinline]]
static void kernel_atax(int m, int n, float *A_p, float *x, float *y,
                        float *tmp) {
  float (*A)[n] = (float (*)[n])A_p;

  forall(int i = 0; i < n; i++)
    y[i] = 0;

  for (int i = 0; i < m; i++) {
    tmp[i] = 0.0;

    forall(int j = 0; j < n; j++)
      __kitsune_reduce(&tmp[i], KIT_ADD, A[i][j] * x[j]);

    forall(int j = 0; j < n; j++)
      y[j] = y[j] + A[i][j] * tmp[i];
  }
}

int main(int argc, char **argv) {
  int m = (argc > 1) ? atol(argv[1]) : 38;
  int n = (argc > 2) ? atol(argv[2]) : 42;

  float *A = (float *)kalloc(m * n * sizeof(float));
  float *x = (float *)kalloc(n * sizeof(float));
  float *y = (float *)kalloc(n * sizeof(float));
  float *tmp = (float *)kalloc(m * sizeof(float));

  init_array(m, n, A, x);
  kernel_atax(m, n, A, x, y, tmp);
  print1f(n, y);

  kfree(A);
  kfree(x);
  kfree(y);
  kfree(tmp);

  return 0;
}
