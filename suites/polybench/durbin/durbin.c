/*
 * This is the durbin benchmark from Polybench
 */

#include "kitsune_utils.h"

/* Array initialization. */
[[clang::noinline]]
static void init_array(int n, float *r) {
  for (int i = 0; i < n; i++) {
    r[i] = (n + 1 - i);
  }
}

[[clang::noinline]]
static void kernel_durbin(int n, float *r, float *y) {
  float alpha;
  float beta;
  float sum;

  float *z = (float *)kalloc(n * sizeof(float));
  y[0] = -r[0];
  beta = 1.0;
  alpha = -r[0];

  for (int k = 1; k < n; k++) {
    beta = (1 - alpha * alpha) * beta;
    sum = 0.0;

    for(int i = 0; i < k; i++) {
        sum += r[k - i - 1] * y[i];
      /* __kitsune_reduce(&sum, KIT_ADD, r[k - i - 1] * y[i]); */
    }
    alpha = -(r[k] + sum) / beta;

    forall(int i = 0; i < k; i++) {
      z[i] = y[i] + alpha * y[k - i - 1];
    }

    forall(int i = 0; i < k; i++) {
      y[i] = z[i];
    }

    y[k] = alpha;
  }
  kfree(z);
}

int main(int argc, char **argv) {
  int n = (argc > 1) ? atol(argv[1]) : 40;

  float *r = (float *)kalloc(n * sizeof(float));
  float *y = (float *)kalloc(n * sizeof(float));

  init_array(n, r);
  kernel_durbin(n, r, y);
  print1f(n, y);

  kfree(r);
  kfree(y);

  return 0;
}
