#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "backends/backend.h"

namespace {

constexpr double kScaleLimit = 2.0;

double cmax(const Complex& c) { return std::max(std::fabs(c.real()), std::fabs(c.imag())); }

Complex twiddle(std::size_t j, std::size_t n) {
  const double a = 2.0 * std::acos(-1.0) * static_cast<double>(j) / static_cast<double>(n);
  return Complex(std::cos(a), -std::sin(a));
}

Complex* table(Complex* tab, std::size_t m) { return tab + (m / 2 - 1); }

struct NodeInfo {
  int e = 0;
  double m = 0.0;
};

NodeInfo rec(const Complex* in, Complex* out, std::size_t n, std::size_t stride, Complex* tab) {
  if (n == 1) {
    out[0] = in[0];
    return NodeInfo{0, cmax(out[0])};
  }
  const std::size_t half = n / 2;
  const NodeInfo ev = rec(in, out, half, 2 * stride, tab);
  const NodeInfo od = rec(in + stride, out + half, half, 2 * stride, tab);

  int e = std::max(ev.e, od.e);
  double fe = std::ldexp(1.0, ev.e - e);
  double fo = std::ldexp(1.0, od.e - e);
  if (std::max(ev.m * fe, od.m * fo) >= kScaleLimit / 2) {
    ++e;
    fe *= 0.5;
    fo *= 0.5;
  }

  Complex* odd = out + half;
  const Complex* t = table(tab, n);
  for (std::size_t k = 0; k < half; ++k) odd[k] = t[k] * (odd[k] * fo);

  double m = 0.0;
  for (std::size_t k = 0; k < half; ++k) {
    const Complex u = out[k] * fe;
    const Complex v = out[k + half];
    out[k] = u + v;
    out[k + half] = u - v;
    m = std::max(m, std::max(cmax(out[k]), cmax(out[k + half])));
  }
  return NodeInfo{e, m};
}

class RecursiveComplexOmpBackend : public FftBackend {
 public:
  std::string name() const override { return "recursive_complex_omp"; }

  void forward(ComplexVec& work) override {
    const std::size_t n = work.size();
    if (n <= 1) return;
    if ((n & (n - 1)) != 0) throw std::runtime_error("recursive_complex_omp: N must be a power of two");

    ComplexVec tab(n - 1);
    for (std::size_t m = 2; m <= n; m <<= 1) {
      Complex* t = table(tab.data(), m);
      if (m == 2) {
        t[0] = Complex(1.0, 0.0);
        continue;
      }
      const Complex* p = table(tab.data(), m / 2);
      for (std::size_t k = 0; k < m / 2; ++k) t[k] = (k % 2 == 0) ? p[k / 2] : twiddle(k, m);
    }

    const ComplexVec in = work;
    const NodeInfo root = rec(in.data(), work.data(), n, 1, tab.data());

    if (root.e != 0) {
      const double f = std::ldexp(1.0, root.e);
      for (auto& v : work) v *= f;
    }
  }
};

}

REGISTER_FFT_BACKEND(RecursiveComplexOmpBackend, "recursive_complex_omp");
