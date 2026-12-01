/**
 * This is the adi benchmark from Polybench
 */

#include "kitsune_utils.h"

[[clang::noinline]]
static void init_array(int n, float *u_p) {
  float (*u)[n] = (float (*)[n])u_p;

  for (int i = 0; i < n; i++)
    for (int j = 0; j < n; j++) {
      u[i][j] = (float)(i + n - j) / n;
    }
}

[[clang::noinline]]
static void kernel_adi(int tsteps, int n, float *u_p, float *v_p, float *p_p,
                       float *q_p) {
  float (*u)[n] = (float (*)[n])u_p;
  float (*v)[n] = (float (*)[n])v_p;
  float (*p)[n] = (float (*)[n])p_p;
  float (*q)[n] = (float (*)[n])q_p;

  float DX, DY, DT;
  float B1, B2;
  float mul1, mul2;
  float a, b, c, d, e, f;

  DX = 1.0f / (float)n;
  DY = 1.0f / (float)n;
  DT = 1.0f / (float)tsteps;
  B1 = 2.0f;
  B2 = 1.0f;
  mul1 = B1 * DT / (DX * DX);
  mul2 = B2 * DT / (DY * DY);

  a = -mul1 / 2.0f;
  b = 1.0f + mul1;
  c = a;
  d = -mul2 / 2.0f;
  e = 1.0f + mul2;
  f = d;

  for (int t = 1; t <= tsteps; t++) {
    // Column Sweep
    forall (int i = 1; i < n - 1; i++) {
      v[0][i] = 1.0f;
      p[i][0] = 0.0f;
      q[i][0] = v[0][i];
      for (int j = 1; j < n - 1; j++) {
        p[i][j] = -c / (a * p[i][j - 1] + b);
        q[i][j] = (-d * u[j][i - 1] + (1.0f + 2.0f * d) * u[j][i] -
                   f * u[j][i + 1] - a * q[i][j - 1]) /
                  (a * p[i][j - 1] + b);
      }

      v[n - 1][i] = 1.0f;
      for (int j = n - 2; j >= 1; j--) {
        v[j][i] = p[i][j] * v[j + 1][i] + q[i][j];
      }
    }

    // Row Sweep
    forall (int i = 1; i < n - 1; i++) {
      u[i][0] = 1.0f;
      p[i][0] = 0.0f;
      q[i][0] = u[i][0];
      for (int j = 1; j < n - 1; j++) {
        p[i][j] = -f / (d * p[i][j - 1] + e);
        q[i][j] = (-a * v[i - 1][j] + (1.0f + 2.0f * a) * v[i][j] -
                   c * v[i + 1][j] - d * q[i][j - 1]) /
                  (d * p[i][j - 1] + e);
      }
      u[i][n - 1] = 1.0f;
      for (int j = n - 2; j >= 1; j--) {
        u[i][j] = p[i][j] * u[i][j + 1] + q[i][j];
      }
    }
  }
}

int main(int argc, char **argv) {
  int n = (argc > 1) ? atol(argv[1]) : 20;
  int tsteps = (argc > 2) ? atol(argv[2]) : 20;

  float *u = (float *)kalloc(n * n * sizeof(float));
  float *v = (float *)kalloc(n * n * sizeof(float));
  float *p = (float *)kalloc(n * n * sizeof(float));
  float *q = (float *)kalloc(n * n * sizeof(float));

  init_array(n, u);
  kernel_adi(tsteps, n, u, v, p, q);
  print2f(n, n, u);

  kfree(u);
  kfree(v);
  kfree(p);
  kfree(q);

  return 0;
}
