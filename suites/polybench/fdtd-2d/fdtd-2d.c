/*
 * This is the fdtd-2d benchmark from Polybench
 */

#include "kitsune_utils.h"

[[clang::noinline]]
static void init_array(int tmax, int nx, int ny, float *ex_p, float *ey_p,
                       float *hz_p, float *_fict__) {
  float (*ex)[ny] = (float (*)[ny])ex_p;
  float (*ey)[ny] = (float (*)[ny])ey_p;
  float (*hz)[ny] = (float (*)[ny])hz_p;

  for (int i = 0; i < tmax; i++)
    _fict__[i] = (float)i;
  for (int i = 0; i < nx; i++)
    for (int j = 0; j < ny; j++) {
      ex[i][j] = ((float)i * (j + 1)) / nx;
      ey[i][j] = ((float)i * (j + 2)) / ny;
      hz[i][j] = ((float)i * (j + 3)) / nx;
    }
}

[[clang::noinline]]
static void kernel_fdtd_2d(int tmax, int nx, int ny, float *ex_p, float *ey_p,
                           float *hz_p, float *_fict__) {
  float (*ex)[ny] = (float (*)[ny])ex_p;
  float (*ey)[ny] = (float (*)[ny])ey_p;
  float (*hz)[ny] = (float (*)[ny])hz_p;

  for (int t = 0; t < tmax; t++) {
    forall (int j = 0; j < ny; j++)
      ey[0][j] = _fict__[t];

    forall (int i = 1; i < nx; i++)
      forall (int j = 0; j < ny; j++)
        ey[i][j] = ey[i][j] - 0.5 * (hz[i][j] - hz[i - 1][j]);

    forall (int i = 0; i < nx; i++)
      forall (int j = 1; j < ny; j++)
        ex[i][j] = ex[i][j] - 0.5 * (hz[i][j] - hz[i][j - 1]);

    forall (int i = 0; i < nx - 1; i++)
      forall (int j = 0; j < ny - 1; j++)
        hz[i][j] = hz[i][j] -
                   0.7 * (ex[i][j + 1] - ex[i][j] + ey[i + 1][j] - ey[i][j]);
  }
}

int main(int argc, char **argv) {
  int tmax = (argc > 1) ? atol(argv[1]) : 20;
  int nx = (argc > 2) ? atol(argv[2]) : 20;
  int ny = (argc > 3) ? atol(argv[3]) : 30;

  float *ex = (float *)kalloc(nx * ny * sizeof(float));
  float *ey = (float *)kalloc(nx * ny * sizeof(float));
  float *hz = (float *)kalloc(nx * ny * sizeof(float));
  float *_fict__ = (float *)kalloc(tmax * sizeof(float));

  init_array(tmax, nx, ny, ex, ey, hz, _fict__);
  kernel_fdtd_2d(tmax, nx, ny, ex, ey, hz, _fict__);
  print2f(nx, ny, hz);

  kfree(ex);
  kfree(ey);
  kfree(hz);
  kfree(_fict__);

  return 0;
}
