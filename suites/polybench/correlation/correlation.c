/**
 * This is the correlation benchmark from Polybench
 */

#include <math.h>

#include "kitsune_utils.h"

[[clang::noinline]]
static void init(int m, int n, float *float_n, float *data_p) {
  float (*data)[m] = (float (*)[m])data_p;

  *float_n = (float)n;

  for (int i = 0; i < n; i++)
    for (int j = 0; j < m; j++)
      data[i][j] = (float)(i * j) / m + i;
}

[[clang::noinline]]
static void kernel_correlation(int m, int n, float float_n, float *data_p,
                               float *corr_p, float *mean, float *stddev) {
  float eps = 0.1;
  float (*data)[m] = (float(*)[m]) data_p;
  float (*corr)[m] = (float(*)[m]) corr_p;

  forall(int j = 0; j < m; j++) {
    mean[j] = 0.0;
    for (int i = 0; i < n; i++)
      mean[j] += data[i][j];
    mean[j] /= float_n;
  }

  forall(int j = 0; j < m; j++) {
    stddev[j] = 0.0;
    for (int i = 0; i < n; i++)
      stddev[j] += (data[i][j] - mean[j]) * (data[i][j] - mean[j]);
    stddev[j] /= float_n;
    stddev[j] = sqrtf(stddev[j]);
    /* The following in an inelegant but usual way to handle
       near-zero std. dev. values, which below would cause a zero-
       divide. */
    stddev[j] = stddev[j] <= eps ? 1.0 : stddev[j];
  }

  /* Center and reduce the column vectors. */
  forall(int i = 0; i < n; i++) {
    forall (int j = 0; j < m; j++) {
      data[i][j] -= mean[j];
      data[i][j] /= sqrtf(float_n) * stddev[j];
    }
  }

  /* Calculate the m * m correlation matrix. */
  for(int i = 0; i < m - 1; i++) {
    corr[i][i] = 1.0;
    for (int j = i + 1; j < m; j++) {
      corr[i][j] = 0.0;
      for (int k = 0; k < n; k++)
        corr[i][j] += (data[k][i] * data[k][j]);
      corr[j][i] = corr[i][j];
    }
  }
  corr[m - 1][m - 1] = 1.0;
}

int main(int argc, char **argv) {
  int m = (argc > 1) ? atol(argv[1]) : 28;
  int n = (argc > 2) ? atol(argv[2]) : 32;

  float float_n;
  float *data = kalloc(n * m * sizeof(float));
  float *corr = kalloc(m * m * sizeof(float));
  float *mean = kalloc(m * sizeof(float));
  float *stddev = kalloc(m * sizeof(float));

  init(m, n, &float_n, data);
  kernel_correlation(m, n, float_n, data, corr, mean, stddev);
  print2f(m, m, corr);

  kfree(data);
  kfree(corr);
  kfree(mean);
  kfree(stddev);

  return 0;
}
