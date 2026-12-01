/*
 * This is the ludcmp benchmark from Polybench
 */

#include "kitsune_utils.h"

[[clang::noinline]]
static void init_array(int n, float *A_p, float *b, float *x, float *y) {
  float (*A)[n] = (float (*)[n])A_p;
  float fn = (float)n;

  for (int i = 0; i < n; i++) {
    x[i] = 0;
    y[i] = 0;
    b[i] = (i + 1) / fn / 2.0 + 4;
  }

  for (int i = 0; i < n; i++) {
    for (int j = 0; j <= i; j++)
      A[i][j] = (float)(-j % n) / n + 1;
    for (int j = i + 1; j < n; j++) {
      A[i][j] = 0;
    }
    A[i][i] = 1;
  }

  /* Make the matrix positive semi-definite. */
  /* not necessary for LU, but using same code as cholesky */
  float *B_p = (float *)kalloc(n * n * sizeof(float));
  float (*B)[n] = (float (*)[n])B_p;

  for (int r = 0; r < n; ++r)
    for (int s = 0; s < n; ++s)
      B[r][s] = 0;
  for (int t = 0; t < n; ++t)
    for (int r = 0; r < n; ++r)
      for (int s = 0; s < n; ++s)
        B[r][s] += A[r][t] * A[s][t];
  for (int r = 0; r < n; ++r)
    for (int s = 0; s < n; ++s)
      A[r][s] = B[r][s];

  kfree(B_p);
}

[[clang::noinline]]
static void kernel_ludcmp(int n, float *A_p, float *b, float *x, float *y) {
  float (*A)[n] = (float (*)[n])A_p;

  for (int i = 0; i < n; i++) {
    for (int j = 0; j < i; j++) {
      float w = A[i][j];
      forall (int k = 0; k < j; k++) {
        __kitsune_reduce(&w, KIT_SUB, A[i][k] * A[k][j]);
        /* w -= A[i][k] * A[k][j]; */
      }
      A[i][j] = w / A[j][j];
    }
    for (int j = i; j < n; j++) {
      float w = A[i][j];
      forall (int k = 0; k < i; k++) {
        __kitsune_reduce(&w, KIT_SUB, A[i][k] * A[k][j]);
        /* w -= A[i][k] * A[k][j]; */
      }
      A[i][j] = w;
    }
  }

  for (int i = 0; i < n; i++) {
    float w = b[i];
    forall (int j = 0; j < i; j++)
      __kitsune_reduce(&w, KIT_SUB, A[i][j] * y[j]);
      /* w -= A[i][j] * y[j]; */
    y[i] = w;
  }

  for (int i = n - 1; i >= 0; i--) {
    float w = y[i];
    forall (int j = i + 1; j < n; j++)
      __kitsune_reduce(&w, KIT_SUB, A[i][j] * x[j]);
      /* w -= A[i][j] * x[j]; */
    x[i] = w / A[i][i];
  }
}

int main(int argc, char **argv) {
  int n = (argc > 1) ? atol(argv[1]) : 40;

  float *A = (float*)kalloc(n * n * sizeof(float));
  float *b = (float*)kalloc(n * sizeof(float));
  float *x = (float*)kalloc(n * sizeof(float));
  float *y = (float*)kalloc(n * sizeof(float));

  init_array(n, A, b, x, y);
  kernel_ludcmp(n, A, b, x, y);
  print1f(n, x);

  kfree(A);
  kfree(b);
  kfree(x);
  kfree(y);

  return 0;
}
