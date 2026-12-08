// Check that parallel for loops in a nest of depth 3 operate over the expected
// set of indices.

#include "indices.inc"

template <int N> static Tuples expected(long m, long n, long p);

template <int N> static void test(long m, long n, long p);

template <>
[[clang::noinline]]
Tuples expected<1>(long m, long n, long p) {
  std::vector<std::vector<int>> expected;
  for (int i = 0; i < m; ++i)
    for (int j = 0; j < i; ++j)
      for (int k = 0; k < j; ++k)
        expected.push_back({i, j, k});
  return expected;
}

template <>
[[clang::noinline]]
void test<1>(long m, long n, long p) {
  // clang-format off
  forall (long i = 0; i < m; ++i)
    forall (long j = 0; j < i; ++j)
      forall (long k = 0; k < j; ++k)
        printf("%ld %ld %ld\n", i, j, k);
  // clang-format on
}

template <>
[[clang::noinline]]
Tuples expected<2>(long m, long n, long p) {
  std::vector<std::vector<int>> expected;
  for (int i = 0; i < m; ++i)
    for (int j = 0; j <= i; ++j)
      for (int k = 0; k <= j; ++k)
        expected.push_back({i, j, k});
  return expected;
}

template <>
[[clang::noinline]]
void test<2>(long m, long n, long p) {
  // clang-format off
  forall (long i = 0; i < m; ++i)
    forall (long j = 0; j <= i; ++j)
      forall (long k = 0; k <= j; ++k)
        printf("%ld %ld %ld\n", i, j, k);
  // clang-format on
}

template <>
[[clang::noinline]]
Tuples expected<3>(long m, long n, long p) {
  std::vector<std::vector<int>> expected;
  for (int i = 0; i < m; ++i)
    for (int j = i; j < n; ++j)
      for (int k = j; k < p; ++k)
        expected.push_back({i, j, k});
  return expected;
}

template <>
[[clang::noinline]]
void test<3>(long m, long n, long p) {
  // clang-format off
  forall (long i = 0; i < m; ++i)
    forall (long j = i; j < n; ++j)
      forall (long k = j; k < p; ++k)
        printf("%ld %ld %ld\n", i, j, k);
  // clang-format on
}

template <>
[[clang::noinline]]
Tuples expected<4>(long m, long n, long p) {
  std::vector<std::vector<int>> expected;
  for (int i = 0; i < m; ++i)
    for (int j = i + 1; j < n; ++j)
      for (int k = j + 1; k < p; ++k)
        expected.push_back({i, j, k});
  return expected;
}

template <>
[[clang::noinline]]
void test<4>(long m, long n, long p) {
  // clang-format off
  forall (long i = 0; i < m; ++i)
    forall (long j = i + 1; j < n; ++j)
      forall (long k = j + 1; k < p; ++k)
        printf("%ld %ld %ld\n", i, j, k);
  // clang-format on
}

template <>
[[clang::noinline]]
Tuples expected<5>(long m, long n, long p) {
  std::vector<std::vector<int>> expected;
  for (int i = 0; i < m; ++i)
    for (int j = 0; j < n - i; ++j)
      for (int k = 0; k < p - j; ++k)
        expected.push_back({i, j, k});
  return expected;
}

template <>
[[clang::noinline]]
void test<5>(long m, long n, long p) {
  // clang-format off
  forall (long i = 0; i < m; ++i)
    forall (long j = 0; j < n - i; ++j)
      forall (long k = 0; k < p - j; ++k)
        printf("%ld %ld %ld\n", i, j, k);
  // clang-format on
}

template <>
[[clang::noinline]]
Tuples expected<6>(long m, long n, long p) {
  std::vector<std::vector<int>> expected;
  for (int i = 0; i < m; ++i)
    for (int j = 0; j < n - i - 1; ++j)
      for (int k = 0; k < p - j - 1; ++k)
        expected.push_back({i, j, k});
  return expected;
}

template <>
[[clang::noinline]]
void test<6>(long m, long n, long p) {
  // clang-format off
  forall (long i = 0; i < m; ++i)
    forall (long j = 0; j < n - i - 1; ++j)
      forall (long k = 0; k < p - j - 1; ++k)
        printf("%ld %ld %ld\n", i, j, k);
  // clang-format on
}

template <>
[[clang::noinline]]
Tuples expected<7>(long m, long n, long p) {
  std::vector<std::vector<int>> expected;
  for (int i = 0; i < m; ++i)
    for (int j = 0; j < n - i - 1; ++j)
      for (int k = j; k < p; ++k)
        expected.push_back({i, j, k});
  return expected;
}

template <>
[[clang::noinline]]
void test<7>(long m, long n, long p) {
  // clang-format off
  forall (long i = 0; i < m; ++i)
    forall (long j = 0; j < n - i - 1; ++j)
      forall (long k = j; k < p; ++k)
        printf("%ld %ld %ld\n", i, j, k);
  // clang-format on
}

template <>
[[clang::noinline]]
Tuples expected<8>(long m, long n, long p) {
  std::vector<std::vector<int>> expected;
  for (int i = 0; i < m; ++i)
    for (int j = i; j < n; ++j)
      for (int k = 0; k < p - j - 1; ++k)
        expected.push_back({i, j, k});
  return expected;
}

template <>
[[clang::noinline]]
void test<8>(long m, long n, long p) {
  // clang-format off
  forall (long i = 0; i < m; ++i)
    forall (long j = i; j < n; ++j)
      forall (long k = 0; k < p - j - 1; ++k)
        printf("%ld %ld %ld\n", i, j, k);
  // clang-format on
}

template <int N> static bool run(long m, long n, long p) {
  char *buf = setup(8192);
  test<N>(m, n, p);
  fflush(stdout);
  bool err = check(buf, expected<N>(m, n, p));
  teardown(buf);

  if (err)
    report(err, N);
  return err;
}

int main(int argc, char *argv[]) {
  long m = 10;
  long n = 9;
  long p = 11;
  if (argc > 1)
    m = atol(argv[1]);
  if (argc > 2)
    n = atol(argv[2]);
  if (argc > 3)
    p = atol(argv[3]);

  bool err = false;
  err |= run<1>(m, n, p);
  err |= run<2>(m, n, p);
  err |= run<3>(m, n, p);
  err |= run<4>(m, n, p);
  err |= run<5>(m, n, p);
  err |= run<6>(m, n, p);
  err |= run<7>(m, n, p);
  err |= run<8>(m, n, p);
  return err;
}
