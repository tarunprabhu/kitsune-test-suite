/*
 * This is the floyd-warshall benchmark from Polybench
 */

#include "kitsune_utils.h"

[[clang::noinline]]
static void init_array(int n, float *path_p) {
  float (*path)[n] = (float (*)[n])path_p;

  for (int i = 0; i < n; i++) {
    for (int j = 0; j < n; j++) {
      path[i][j] = i * j % 7 + 1;
      if ((i + j) % 13 == 0 || (i + j) % 7 == 0 || (i + j) % 11 == 0)
        path[i][j] = 999;
    }
  }
}

[[clang::noinline]]
static void kernel_floyd_warshall(int n, float *path_p) {
  float (*path)[n] = (float (*)[n])path_p;

  for (int k = 0; k < n; k++) {
    forall (int i = 0; i < n; i++)
      forall (int j = 0; j < n; j++)
        path[i][j] = path[i][j] < path[i][k] + path[k][j]
                         ? path[i][j]
                         : path[i][k] + path[k][j];
  }
}

int main(int argc, char **argv) {
  int n = (argc > 1) ? atol(argv[1]) : 60;

  float *path = (float *)kalloc(n * n * sizeof(float));

  init_array(n, path);
  kernel_floyd_warshall(n, path);
  print2f(n, n, path);

  kfree(path);

  return 0;
}
