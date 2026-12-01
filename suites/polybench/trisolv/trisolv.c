/*
 * This is the trisolv benchmark from Polybench
 */

#include "kitsune_utils.h"

[[clang::noinline]]
static void init_array(int n, float *L_p, float *x, float *b) {
  float (*L)[n] = (float (*)[n])L_p;

  for (int i = 0; i < n; i++) {
    x[i] = -999;
    b[i] = i;
    for (int j = 0; j <= i; j++)
      L[i][j] = (float)(i + n - j + 1) * 2 / n;
  }
}

[[clang::noinline]]
static void kernel_trisolv(int n, float *L_p, float *x, float *b) {
  float (*L)[n] = (float (*)[n])L_p;

  for (int i = 0; i < n; i++) {
    x[i] = b[i];
    for (int j = 0; j < i; j++)
      x[i] -= L[i][j] * x[j];
    x[i] = x[i] / L[i][i];
  }
}

int main(int argc, char **argv) {
  int n = (argc > 1) ? atol(argv[1]) : 40;

  float *L = (float *)kalloc(n * n * sizeof(float));
  float *x = (float *)kalloc(n * sizeof(float));
  float *b = (float *)kalloc(n * sizeof(float));

  init_array(n, L, x, b);
  kernel_trisolv(n, L, x, b);
  print1f(n, x);

  kfree(L);
  kfree(x);
  kfree(b);

  return 0;
}
