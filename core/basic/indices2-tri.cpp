// Check that parallel for loops in a nest of depth 2 operate over the expected
// set of indices.

#include "indices.inc"

template <int N> static Tuples expected(long m, long n);

template <int N> static void test(long m, long n);

template <>
[[clang::noinline]]
Tuples expected<1>(long m, long n) {
  std::vector<std::vector<int>> expected;
  for (int i = 0; i < m; ++i)
    for (int j = 0; j < i; ++j)
      expected.push_back({i, j});
  return expected;
}

template <>
[[clang::noinline]]
void test<1>(long m, long n) {
  // clang-format off
  forall (long i = 0; i < m; ++i)
    forall (long j = 0; j < i; ++j)
      printf("%ld %ld\n", i, j);
  // clang-format on
}

template <>
[[clang::noinline]]
Tuples expected<2>(long m, long n) {
  std::vector<std::vector<int>> expected;
  for (int i = 0; i < m; ++i)
    for (int j = 0; j <= i; ++j)
      expected.push_back({i, j});
  return expected;
}

template <>
[[clang::noinline]]
void test<2>(long m, long n) {
  // clang-format off
  forall (long i = 0; i < m; ++i)
    forall (long j = 0; j <= i; ++j)
      printf("%ld %ld\n", i, j);
  // clang-format on
}

template <>
[[clang::noinline]]
Tuples expected<3>(long m, long n) {
  std::vector<std::vector<int>> expected;
  for (int i = 0; i < m; ++i)
    for (int j = i; j < n; ++j)
      expected.push_back({i, j});
  return expected;
}

template <>
[[clang::noinline]]
void test<3>(long m, long n) {
  // clang-format off
  forall (long i = 0; i < m; ++i)
    forall (long j = i; j < n; ++j)
      printf("%ld %ld\n", i, j);
  // clang-format on
}

template <>
[[clang::noinline]]
Tuples expected<4>(long m, long n) {
  std::vector<std::vector<int>> expected;
  for (int i = 0; i < m; ++i)
    for (int j = i + 1; j < n; ++j)
      expected.push_back({i, j});
  return expected;
}

template <>
[[clang::noinline]]
void test<4>(long m, long n) {
  // clang-format off
  forall (long i = 0; i < m; ++i)
    forall (long j = i + 1; j < n; ++j)
      printf("%ld %ld\n", i, j);
  // clang-format on
}

template <>
[[clang::noinline]]
Tuples expected<5>(long m, long n) {
  std::vector<std::vector<int>> expected;
  for (int i = 0; i < m; ++i)
    for (int j = 0; j < n - i; ++j)
      expected.push_back({i, j});
  return expected;
}

template <>
[[clang::noinline]]
void test<5>(long m, long n) {
  // clang-format off
  forall(long i = 0; i < m; ++i)
    forall(long j = 0; j < n - i; ++j)
      printf("%ld %ld\n", i, j);
  // clang-format on
}

template <>
[[clang::noinline]]
Tuples expected<6>(long m, long n) {
  std::vector<std::vector<int>> expected;
  for (int i = 0; i < m; ++i)
    for (int j = 0; j < n - i - 1; ++j)
      expected.push_back({i, j});
  return expected;
}

template <>
[[clang::noinline]]
void test<6>(long m, long n) {
  // clang-format off
  forall(long i = 0; i < m; ++i)
    forall(long j = 0; j < n - i - 1; ++j)
      printf("%ld %ld\n", i, j);
  // clang-format on
}

template <int N> static bool run(long m, long n) {
  char *buf = setup(8192);
  test<N>(m, n);
  fflush(stdout);
  bool err = check(buf, expected<N>(m, n));
  teardown(buf);

  if (err)
    report(err, N);
  return err;
}

int main(int argc, char *argv[]) {
  long m = 34;
  long n = 33;
  if (argc > 1)
    m = atol(argv[1]);
  if (argc > 2)
    n = atol(argv[2]);

  bool err = false;
  err |= run<1>(m, n);
  err |= run<2>(m, n);
  err |= run<3>(m, n);
  err |= run<4>(m, n);
  err |= run<5>(m, n);
  err |= run<6>(m, n);
  return err;
}
