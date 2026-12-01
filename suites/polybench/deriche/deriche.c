/*
 * This is the deriche benchmark from Polybench
 */

#include <math.h>

#include "kitsune_utils.h"

[[clang::noinline]]
static void init_array(int w, int h, float *alpha, float *imgIn_p,
                       float *imgOut_p) {
  float (*imgIn)[h] = (float (*)[h])imgIn_p;
  float (*imgOut)[h] = (float (*)[h])imgOut_p;

  *alpha = 0.25; // parameter of the filter

  // input should be between 0 and 1 (grayscale image pixel)
  for (int i = 0; i < w; i++)
    for (int j = 0; j < h; j++)
      imgIn[i][j] = (float)((313 * i + 991 * j) % 65536) / 65535.0f;
}

[[clang::noinline]]
static void kernel_deriche(int w, int h, float alpha, float *imgIn_p,
                           float *imgOut_p, float *y1_p, float *y2_p) {
  float (*imgIn)[h] = (float (*)[h])imgIn_p;
  float (*imgOut)[h] = (float (*)[h])imgOut_p;
  float (*y1)[h] = (float (*)[h])y1_p;
  float (*y2)[h] = (float (*)[h])y2_p;

  float k;
  float a1, a2, a3, a4, a5, a6, a7, a8;
  float b1, b2, c1, c2;

#pragma scop
  k = (1.0f - expf(-alpha)) * (1.0f - expf(-alpha)) /
      (1.0f + 2.0f * alpha * expf(-alpha) - expf(2.0f * alpha));
  a1 = a5 = k;
  a2 = a6 = k * expf(-alpha) * (alpha - 1.0f);
  a3 = a7 = k * expf(-alpha) * (alpha + 1.0f);
  a4 = a8 = -k * expf(-2.0f * alpha);
  b1 = powf(2.0f, -alpha);
  b2 = -expf(-2.0f * alpha);
  c1 = c2 = 1;

  forall (int i = 0; i < w; i++) {
    float ym1 = 0.0;
    float ym2 = 0.0;
    float xm1 = 0.0;
    for (int j = 0; j < h; j++) {
      y1[i][j] = a1 * imgIn[i][j] + a2 * xm1 + b1 * ym1 + b2 * ym2;
      xm1 = imgIn[i][j];
      ym2 = ym1;
      ym1 = y1[i][j];
    }
  }

  forall (int i = 0; i < w; i++) {
    float yp1 = 0.0;
    float yp2 = 0.0;
    float xp1 = 0.0;
    float xp2 = 0.0;
    for (int j = h - 1; j >= 0; j--) {
      y2[i][j] = a3 * xp1 + a4 * xp2 + b1 * yp1 + b2 * yp2;
      xp2 = xp1;
      xp1 = imgIn[i][j];
      yp2 = yp1;
      yp1 = y2[i][j];
    }
  }

  forall (int i = 0; i < w; i++)
    forall (int j = 0; j < h; j++)
      imgOut[i][j] = c1 * (y1[i][j] + y2[i][j]);

  forall (int j = 0; j < h; j++) {
    float tm1 = 0.0;
    float ym1 = 0.0;
    float ym2 = 0.0;
    for (int i = 0; i < w; i++) {
      y1[i][j] = a5 * imgOut[i][j] + a6 * tm1 + b1 * ym1 + b2 * ym2;
      tm1 = imgOut[i][j];
      ym2 = ym1;
      ym1 = y1[i][j];
    }
  }

  forall (int j = 0; j < h; j++) {
    float tp1 = 0.0;
    float tp2 = 0.0;
    float yp1 = 0.0;
    float yp2 = 0.0;
    for (int i = w - 1; i >= 0; i--) {
      y2[i][j] = a7 * tp1 + a8 * tp2 + b1 * yp1 + b2 * yp2;
      tp2 = tp1;
      tp1 = imgOut[i][j];
      yp2 = yp1;
      yp1 = y2[i][j];
    }
  }

  forall (int i = 0; i < w; i++)
    forall (int j = 0; j < h; j++)
      imgOut[i][j] = c2 * (y1[i][j] + y2[i][j]);

#pragma endscop
}

int main(int argc, char **argv) {
  int w = (argc > 1) ? atol(argv[1]) : 64;
  int h = (argc > 2) ? atol(argv[2]) : 64;

  float alpha;
  float *imgIn = (float *)kalloc(w * h * sizeof(float));
  float *imgOut = (float *)kalloc(w * h * sizeof(float));
  float *y1 = (float *)kalloc(w * h * sizeof(float));
  float *y2 = (float *)kalloc(w * h * sizeof(float));

  init_array(w, h, &alpha, imgIn, imgOut);
  kernel_deriche(w, h, alpha, imgIn, imgOut, y1, y2);
  print2f(w, h, imgOut);

  kfree(imgIn);
  kfree(imgOut);
  kfree(y1);
  kfree(y2);

  return 0;
}
