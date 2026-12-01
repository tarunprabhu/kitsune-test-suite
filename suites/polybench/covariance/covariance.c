/**
 * This is the covariance benchmark from Polybench
 */

#include <math.h>

#include "kitsune_utils.h"

[[clang::noinline]]
static void init_array(int m, int n, float *float_n, float *data_p) {
  float (*data)[m] = (float (*)[m])data_p;

  *float_n = (float)n;

  for (int i = 0; i < n; i++)
    for (int j = 0; j < m; j++)
      data[i][j] = ((float)i * j) / m;
}

[[clang::noinline]]
static void kernel_covariance(int m, int n, float float_n, float *data_p,
                              float *cov_p, float *mean) {
  float (*data)[m] = (float (*)[m])data_p;
  float (*cov)[m] = (float (*)[m])cov_p;

  forall(int j = 0; j < m; j++) {
    mean[j] = 0.0;
    for (int i = 0; i < n; i++)
      mean[j] += data[i][j];
    mean[j] /= float_n;
  }

  forall(int i = 0; i < n; i++) {
    forall(int j = 0; j < m; j++) {
      data[i][j] -= mean[j];
    }
  }

  forall (int i = 0; i < m; i++) {
    for (int j = i; j < m; j++) {
      cov[i][j] = 0.0;
      for (int k = 0; k < n; k++)
        cov[i][j] += data[k][i] * data[k][j];
      cov[i][j] /= (float_n - 1.0);
      cov[j][i] = cov[i][j];
    }
  }
}

int main(int argc, char **argv) {
  int m = (argc > 1) ? atol(argv[1]) : 28;
  int n = (argc > 2) ? atol(argv[2]) : 32;

  float float_n;
  float *data = kalloc(m * n * sizeof(float));
  float *cov = kalloc(m * m * sizeof(float));
  float *mean = kalloc(m * sizeof(float));

  init_array(m, n, &float_n, data);
  kernel_covariance(m, n, float_n, data, cov, mean);
  print2f(m, m, cov);

  kfree(data);
  kfree(cov);
  kfree(mean);

  return 0;
}
