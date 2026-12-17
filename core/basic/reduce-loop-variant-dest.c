// Simple test that checks that reduction loops with loop variant destinations
// are handled correctly.

#include "kitsune_utils.h"

__attribute__((noinline)) static int check(const MOBILE_1L res, const long *exp,
                                           int test) {
  if (res[0] != exp[0] || res[1] != exp[1]) {
    printf("ERROR in test %d. Expected [%ld, %ld]. Got [%ld, %ld]\n", test,
           exp[0], exp[1], res[0], res[1]);
    return 1;
  }
  return 0;
}

__attribute__((noinline)) static int test1(MOBILE_1L res, int m) {
  res[0] = 0;
  res[1] = 0;

  // clang-format off
  forall (int i = 0; i < m; ++i) {
    long index = i;
    __kitsune_reduce((long*)&res[index % 2], KIT_ADD, index + 1);
  }
  // clang-format on

  long exp[2] = {0, 0};
  for (int i = 0; i < m; ++i) {
    long index = i;
    exp[index % 2] += index + 1;
  }

  return check(res, exp, 1);
}

__attribute__((noinline)) static int test2(MOBILE_1L res, int m, int n) {
  res[0] = 0;
  res[1] = 0;

  // clang-format off
  forall (int i = 0; i < m; ++i) {
    forall (int j = 0; j < n; ++j) {
      long index = i * m + j;
      __kitsune_reduce((long*)&res[index % 2], KIT_ADD, index + 1);
    }
  }
  // clang-format on

  long exp[2] = {0, 0};
  for (int i = 0; i < m; ++i) {
    for (int j = 0; j < n; ++j) {
      long index = i * m + j;
      exp[index % 2] += index + 1;
    }
  }

  return check(res, exp, 2);
}

__attribute__((noinline)) static int test3(MOBILE_1L res, int m, int n, int p) {
  res[0] = 0;
  res[1] = 0;

  // clang-format off
  forall (int i = 0; i < m; ++i) {
    forall (int j = 0; j < n; ++j) {
      forall (int k = 0; k < p; ++k) {
        long index = i * m * n + j * n + k;
        __kitsune_reduce((long*)&res[index % 2], KIT_ADD, index + 1);
      }
    }
  }
  // clang-format on

  long exp[2] = {0, 0};
  for (int i = 0; i < m; ++i) {
    for (int j = 0; j < n; ++j) {
      for (int k = 0; k < p; ++k) {
        long index = i * m * n + j * n + k;
        exp[index % 2] += index + 1;
      }
    }
  }

  return check(res, exp, 3);
}

int main(int argc, char *argv[]) {
  MOBILE_1L res = (MOBILE_1L)kallocM(sizeof(long) * 2);
  int err = 0;
  err += test1(res, 1022);
  err += test2(res, 30, 32);
  err += test3(res, 9, 8, 10);
  kfreeM(res);

  printf("%s\n", err ? "FAIL" : "PASS");
  return err;
}
