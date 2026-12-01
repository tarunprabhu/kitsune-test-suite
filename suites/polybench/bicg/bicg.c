/**
 * This is the bicg benchmark from Polybench
 */

#include "kitsune_utils.h"

[[clang::noinline]]
static void init_array(int m, int n, float *A_p, float *r, float *p) {
  float(*A)[m] = (float (*)[m])A_p;

  for (int i = 0; i < m; i++)
    p[i] = (float)(i % m) / m;
  for (int i = 0; i < n; i++) {
    r[i] = (float)(i % n) / n;
    for (int j = 0; j < m; j++)
      A[i][j] = (float)(i * (j + 1) % n) / n;
  }
}

[[clang::noinline]]
static void print_array(int m, int n, float *s, float *q) {
  printf("s\n");
  print1f(m, s);
  printf("q\n");
  print1f(n, q);
}

[[clang::noinline]]
static void kernel_bicg(int m, int n, float *A_p, float *s, float *q, float *p,
                        float *r) {
  float(*A)[m] = (float (*)[m])A_p;

  forall (int i = 0; i < m; i++)
    s[i] = 0;

  for (int i = 0; i < n; i++) {
    q[i] = 0.0;
    forall (int j = 0; j < m; j++) {
      s[j] = s[j] + r[i] * A[i][j];
      __kitsune_reduce(&q[i], KIT_ADD, A[i][j] * p[j]);
    }
  }
}

int main(int argc, char **argv) {
  int m = (argc > 1) ? atol(argv[1]) : 38;
  int n = (argc > 2) ? atol(argv[2]) : 42;

  float *A = (float *)kalloc(n * m * sizeof(float));
  float *s = (float *)kalloc(m * sizeof(float));
  float *q = (float *)kalloc(n * sizeof(float));
  float *p = (float *)kalloc(m * sizeof(float));
  float *r = (float *)kalloc(n * sizeof(float));

  init_array(m, n, A, r, p);
  kernel_bicg(m, n, A, s, q, p, r);
  print_array(m, n, s, q);

  kfree(A);
  kfree(s);
  kfree(q);
  kfree(p);
  kfree(r);

  return 0;
}
