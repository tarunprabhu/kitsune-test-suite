/*
 * This is the mvt benchmark from Polybench
 */

#include <math.h>

#include "kitsune_utils.h"

[[clang::noinline]]
static void init_array(int n, float *x1, float *x2, float *y1, float *y2,
                       float *A_p) {
  float (*A)[n] = (float (*)[n])A_p;

  for (int i = 0; i < n; i++) {
    x1[i] = (float)(i % n) / n;
    x2[i] = (float)((i + 1) % n) / n;
    y1[i] = (float)((i + 3) % n) / n;
    y2[i] = (float)((i + 4) % n) / n;
    for (int j = 0; j < n; j++)
      A[i][j] = (float)(i * j % n) / n;
  }
}

[[clang::noinline]]
static void kernel_mvt(int n, float *x1, float *x2, float *y1, float *y2,
                       float *A_p) {
  float (*A)[n] = (float (*)[n])A_p;

  // TODO: The inner for loop is a parallel reduction.
  forall (int i = 0; i < n; i++)
    for (int j = 0; j < n; j++)
      x1[i] = x1[i] + A[i][j] * y1[j];
  forall (int i = 0; i < n; i++)
    for (int j = 0; j < n; j++)
      x2[i] = x2[i] + A[j][i] * y2[j];
}

[[clang::noinline]]
static void print_array(int n, float *x1, float *x2) {
  printf("x1\n");
  print1f(n, x1);
  printf("x2\n");
  print1f(n, x2);
}

int main(int argc, char **argv) {
  int n = (argc > 1) ? atol(argv[1]) : 40;

  float *A = (float*)kalloc(n * n * sizeof(float));
  float *x1 = (float*)kalloc(n * sizeof(float));
  float *x2 = (float*)kalloc(n * sizeof(float));
  float *y1 = (float*)kalloc(n * sizeof(float));
  float *y2 = (float*)kalloc(n * sizeof(float));

  init_array(n, x1, x2, y1, y2, A);
  kernel_mvt(n, x1, x2, y1, y2, A);
  print_array(n, x1, x2);

  kfree(A);
  kfree(x1);
  kfree(x2);
  kfree(y1);
  kfree(y2);

  return 0;
}
