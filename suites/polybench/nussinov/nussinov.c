/*
 * This is the nussinov benchmark from Polybench
 */

#include <math.h>

#include "kitsune_utils.h"

#define match(b1, b2) (((b1) + (b2)) == 3 ? 1 : 0)
#define max_score(s1, s2) ((s1 >= s2) ? s1 : s2)

[[clang::noinline]]
static void init_array(int n, char *seq, float *table_p) {
  float (*table)[n] = (float (*)[n])table_p;

  // base is AGCT/0..3
  for (int i = 0; i < n; i++) {
    seq[i] = (char)((i + 1) % 4);
  }

  for (int i = 0; i < n; i++)
    for (int j = 0; j < n; j++)
      table[i][j] = 0;
}

[[clang::noinline]]
static void kernel_nussinov(int n, char *seq, float *table_p) {
  float (*table)[n] = (float (*)[n])table_p;

  for (int i = n - 1; i >= 0; i--) {
    for (int j = i + 1; j < n; j++) {
      if (j - 1 >= 0)
        table[i][j] = max_score(table[i][j], table[i][j - 1]);
      if (i + 1 < n)
        table[i][j] = max_score(table[i][j], table[i + 1][j]);

      if (j - 1 >= 0 && i + 1 < n) {
        /* don't allow adjacent elements to bond */
        if (i < j - 1)
          table[i][j] = max_score(table[i][j],
                                  table[i + 1][j - 1] + match(seq[i], seq[j]));
        else
          table[i][j] = max_score(table[i][j], table[i + 1][j - 1]);
      }

      for (int k = i + 1; k < j; k++) {
        table[i][j] = max_score(table[i][j], table[i][k] + table[k + 1][j]);
      }
    }
  }
}

[[clang::noinline]]
static void print_array(int n, float *table_p) {
  float (*table)[n] = (float (*)[n])table_p;
  for (int i = 0; i < n; ++i)
    for (int j = i; j < n; ++j)
      printf("%0.7f\n", table[i][j]);
}

int main(int argc, char **argv) {
  int n = (argc > 1) ? atol(argv[1]) : 60;

  char *seq = (char *)kalloc(n * sizeof(char));
  float *table = (float *)kalloc(n * n * sizeof(float));

  init_array(n, seq, table);
  kernel_nussinov(n, seq, table);
  print_array(n, table);

  kfree(seq);
  kfree(table);

  return 0;
}
