#include <kitsune.h>

int add(const int *[[kitsune::mobile]] a, const int *[[kitsune::mobile]] b,
        long i) {
  return a[i] + b[i];
}
