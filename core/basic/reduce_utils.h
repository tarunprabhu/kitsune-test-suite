#include <kitsune.h>

#ifndef KITSUNE_TEST_SUITE_BASIC_REDUCE_UTILS_H
#define KITSUNE_TEST_SUITE_BASIC_REDUCE_UTILS_H

#define MAX(a, b) (((a) > (b)) ? (a) : (b))

#define INIT1(a, m)                                                            \
  do {                                                                         \
    for (long i = 0; i < (m); ++i)                                             \
      (a)[i] = i;                                                              \
  } while (0)

#define INIT2(a, m, n)                                                         \
  do {                                                                         \
    for (long i = 0; i < (m); ++i)                                             \
      for (long j = 0; j < (n); ++j)                                           \
        (a)[i][j] = i * n + j;                                                 \
  } while (0)

#define INIT3(a, m, n, p)                                                      \
  do {                                                                         \
    for (long i = 0; i < (m); ++i)                                             \
      for (long j = 0; j < (n); ++j)                                           \
        for (long k = 0; k < (p); ++k)                                         \
          (a)[i][j][k] = i * n * p + j * p + k;                                \
  } while (0)

#define INIT1V(a, m, v)                                                        \
  do {                                                                         \
    for (long i = 0; i < (m); ++i)                                             \
      (a)[i] = (v);                                                            \
  } while (0)

#define INIT2V(a, m, n, v)                                                     \
  do {                                                                         \
    for (long i = 0; i < (m); ++i)                                             \
      for (long j = 0; j < (n); ++j)                                           \
        (a)[i][j] = (v);                                                       \
  } while (0)

#define INIT3V(a, m, n, p, v)                                                  \
  do {                                                                         \
    for (long i = 0; i < (m); ++i)                                             \
      for (long j = 0; j < (n); ++j)                                           \
        for (long k = 0; k < (p); ++k)                                         \
          (a)[i][j][k] = (v);                                                  \
  } while (0)

[[clang::noinline]]
static inline void *kalloc1(long m, size_t elemSize) {
  size_t elems = MAX(m, 1);
  return (void *)kitsune_mobile_alloc(elems * elemSize);
}

[[clang::noinline]]
static inline void *kalloc2(long m, long n, size_t elemSize) {
  size_t elems = MAX(m * n, 1);
  return (void *)kitsune_mobile_alloc(elems * elemSize);
}

[[clang::noinline]]
static inline void *kalloc3(long m, long n, long p, size_t elemSize) {
  size_t elems = MAX(m * n * p, 1);
  return (void *)kitsune_mobile_alloc(elems * elemSize);
}

[[clang::noinline]]
static void kfree(void *buf) {
  kitsune_mobile_free(__kitsune_mobile_cast_unsafe(buf));
}

#endif // KITSUNE_TEST_SUITE_BASIC_REDUCE3D_UTILS_H
