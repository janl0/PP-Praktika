#include <algorithm>
#include <cfloat>
#include <cmath>
#include <random>
#include <utility>

#include <omp.h>

#include "backends/backend.h"
#include "backends/bitrev.h"
#include "testing.h"

namespace {

const double kPi = std::acos(-1.0);

ComplexVec run_backend(const std::string& name, const RealVec& x) {
  auto b = make_backend(name);
  ComplexVec w;
  b->load(x, w);
  b->forward(w);
  return w;
}

double rel_l2(const ComplexVec& a, const ComplexVec& ref) {
  double num = 0, den = 0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    num += std::norm(a[i] - ref[i]);
    den += std::norm(ref[i]);
  }
  return std::sqrt(num / den);
}

RealVec random_signal(std::size_t n, std::uint64_t seed) {
  std::mt19937_64 g(seed);
  RealVec x(n);
  for (auto& v : x) v = static_cast<double>(g() >> 11) * (1.0 / 9007199254740992.0) * 2.0 - 1.0;
  return x;
}

void test_bitrev() {
  CHECK(reverse_bits(1, 3) == 4);
  CHECK(reverse_bits(6, 3) == 3);
  CHECK(reverse_bits(5, 0) == 0);
  CHECK(log2_pow2(1) == 0 && log2_pow2(8) == 3 && log2_pow2(std::uint64_t{1} << 40) == 40);
  // N > 2^32: no truncation to 32 bits
  CHECK(reverse_bits(1, 40) == (std::uint64_t{1} << 39));
  CHECK(reverse_bits(std::uint64_t{1} << 39, 40) == 1);
  CHECK(reverse_bits(std::uint64_t{1} << 35, 36) == 1);
  CHECK(reverse_bits(0xFFFFFFFFFFFFFFFFull, 64) == 0xFFFFFFFFFFFFFFFFull);
  CHECK(reverse_bits(1, 64) == (std::uint64_t{1} << 63));
  // involution and permutation property for small sizes
  for (unsigned bits = 1; bits <= 10; ++bits) {
    std::vector<bool> seen(std::size_t{1} << bits, false);
    for (std::uint64_t i = 0; i < (std::uint64_t{1} << bits); ++i) {
      const std::uint64_t r = reverse_bits(i, bits);
      CHECK(reverse_bits(r, bits) == i);
      CHECK(!seen[r]);
      seen[r] = true;
    }
  }
  // involution for large indices
  for (std::uint64_t i : {std::uint64_t{0x123456789ull}, std::uint64_t{(1ull << 40) - 7}})
    CHECK(reverse_bits(reverse_bits(i, 40), 40) == i);
}

// All registered FFT backends except the O(N^2) DFTs (dft = reference, dft_omp); new
// backends are tested automatically.
std::vector<std::string> fast_backends() {
  std::vector<std::string> v;
  for (const auto& n : backend_names())
    if (n.rfind("dft", 0) != 0) v.push_back(n);
  return v;
}

void test_registry() {
  const auto names = backend_names();
  bool dft = false, r2 = false, rec = false;
  for (const auto& n : names) { dft |= n == "dft"; r2 |= n == "radix2"; rec |= n == "recursive"; }
  CHECK(dft && r2 && rec);
  CHECK(make_backend("dft")->soft_max_n() == (std::uint64_t{1} << 18));
  CHECK(make_backend("radix2")->soft_max_n() == 0);
  CHECK_THROWS(make_backend("nope"));
  for (const auto& name : fast_backends()) {
    ComplexVec bad(6);
    CHECK_THROWS(make_backend(name)->forward(bad));
  }
}

void test_vs_dft() {
  for (unsigned l = 1; l <= 14; ++l) {
    const std::size_t n = std::size_t{1} << l;
    const RealVec x = random_signal(n, 1000 + l);
    const ComplexVec ref = run_backend("dft", x);
    for (const auto& name : fast_backends()) {
      const ComplexVec got = run_backend(name, x);
      const double err = rel_l2(got, ref);
      const double tol = 10.0 * DBL_EPSILON * l;
      if (!(err <= tol)) std::cerr << name << " N=2^" << l << " err=" << err << " tol=" << tol << "\n";
      CHECK(err <= tol);
    }
  }
}

void test_impulse() {
  const std::size_t n = 256;
  for (const auto& name : fast_backends())
  for (std::size_t pos : {std::size_t{0}, std::size_t{5}}) {
    RealVec x(n, 0.0);
    x[pos] = 1.0;
    const ComplexVec X = run_backend(name, x);
    for (std::size_t k = 0; k < n; ++k) {
      const double a = -2.0 * kPi * static_cast<double>((k * pos) % n) / static_cast<double>(n);
      CHECK_NEAR(X[k].real(), std::cos(a), 1e-13);
      CHECK_NEAR(X[k].imag(), std::sin(a), 1e-13);
    }
  }
}

void test_cosine() {
  const std::size_t n = 1024, m = 37;
  RealVec x(n);
  for (std::size_t i = 0; i < n; ++i)
    x[i] = std::cos(2.0 * kPi * static_cast<double>((m * i) % n) / static_cast<double>(n));
  for (const auto& name : backend_names()) {
    const ComplexVec X = run_backend(name, x);
    for (std::size_t k = 0; k < n; ++k) {
      if (k == m || k == n - m) CHECK_NEAR(std::abs(X[k]), n / 2.0, 1e-9);
      else CHECK_NEAR(std::abs(X[k]), 0.0, 1e-9);
    }
  }
}

void test_parseval() {
  for (unsigned l : {4u, 10u, 16u}) {
    const std::size_t n = std::size_t{1} << l;
    const RealVec x = random_signal(n, 7 + l);
    for (const auto& name : fast_backends()) {
    const ComplexVec X = run_backend(name, x);
    double et = 0, ef = 0;
    for (double v : x) et += v * v;
    for (const auto& c : X) ef += std::norm(c);
    CHECK(std::fabs(ef / static_cast<double>(n) - et) <= 1e-12 * et);
    }
  }
}

void test_edge() {
  RealVec one{3.5};
  for (const auto& name : backend_names()) {
    const ComplexVec X = run_backend(name, one);
    CHECK(X.size() == 1 && X[0] == Complex(3.5, 0));
  }
}

// The *_sol_omp reference solutions are not shipped to students: skip them when absent.
bool registered(const std::string& name) {
  const auto names = backend_names();
  return std::find(names.begin(), names.end(), name) != names.end();
}

// Each OpenMP backend must match its serial counterpart for several thread counts,
// also at sizes where recursive_omp actually spawns tasks (> 2^12).
void test_omp_vs_serial() {
  const int saved = omp_get_max_threads();
  const std::pair<const char*, const char*> pairs[] = {
      {"dft", "dft_omp"},
      {"radix2", "radix2_omp"},
      {"radix2", "radix2_sol_omp"},
      {"recursive", "recursive_omp"},
      {"recursive", "recursive_sol_omp"},
      {"radix2_complex", "radix2_complex_omp"},
      {"radix2_complex", "radix2_complex_sol_omp"},
      {"recursive_complex", "recursive_complex_omp"},
      {"recursive_complex", "recursive_complex_sol_omp"}};
  for (const auto& [serial, par_name] : pairs) {
    const std::string par = par_name;
    if (!registered(par)) continue;
    const unsigned max_l = std::string(serial) == "dft" ? 12 : 18;
    // 12, 13, 14 and more: task cutoff of the recursive OpenMP backends, 2x and above.
    for (unsigned l : {1u, 5u, 12u, 13u, 14u, 16u, 18u}) {
      if (l > max_l) continue;
      const std::size_t n = std::size_t{1} << l;
      const RealVec x = random_signal(n, 500 + l);
      omp_set_num_threads(1);
      const ComplexVec ref = run_backend(serial, x);
      for (int t : {1, 3, 8}) {
        omp_set_num_threads(t);
        const ComplexVec got = run_backend(par, x);
        const double err = rel_l2(got, ref);
        if (!(err <= 4.0 * DBL_EPSILON))
          std::cerr << par << " N=2^" << l << " threads=" << t << " err=" << err << "\n";
        CHECK(err <= 4.0 * DBL_EPSILON);
      }
    }
  }
  omp_set_num_threads(saved);
}

// The OpenMP versions of the student backends use the same arithmetic: bit-identical results.
void test_student_omp_bitwise() {
  const int saved = omp_get_max_threads();
  const std::pair<const char*, const char*> pairs[] = {
      {"radix2_complex", "radix2_complex_omp"},
      {"radix2_complex", "radix2_complex_sol_omp"},
      {"recursive_complex", "recursive_complex_omp"},
      {"recursive_complex", "recursive_complex_sol_omp"}};
  for (const auto& [base, par] : pairs) {
    if (!registered(par)) continue;
    for (unsigned l : {0u, 1u, 3u, 6u, 12u, 13u, 15u, 17u}) {
      const RealVec x = random_signal(std::size_t{1} << l, 1100 + l);
      omp_set_num_threads(1);
      const ComplexVec ref = run_backend(base, x);
      for (int t : {1, 2, 3, 8}) {
        omp_set_num_threads(t);
        CHECK(run_backend(par, x) == ref);
      }
    }
  }
  omp_set_num_threads(saved);
}

}  // namespace

TEST_MAIN({
  test_bitrev();
  test_registry();
  test_edge();
  test_impulse();
  test_cosine();
  test_parseval();
  test_vs_dft();
  test_omp_vs_serial();
  test_student_omp_bitwise();
})
