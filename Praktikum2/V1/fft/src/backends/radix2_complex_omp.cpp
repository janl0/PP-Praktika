#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

#include "backends/backend.h"

namespace {

constexpr double kScaleLimit = 2.0;
constexpr std::size_t kTwiddleBlock = 32;

double cmax(const Complex& c) { return std::max(std::fabs(c.real()), std::fabs(c.imag())); }

Complex twiddle(std::size_t j, std::size_t n) {
  const double a = 2.0 * std::acos(-1.0) * static_cast<double>(j) / static_cast<double>(n);
  return Complex(std::cos(a), -std::sin(a));
}

class Radix2ComplexOmpBackend : public FftBackend {
 public:
  std::string name() const override { return "radix2_complex_omp"; }

  void forward(ComplexVec& work) override {
    const std::size_t n = work.size();
    if (n <= 1) return;
    if ((n & (n - 1)) != 0) throw std::runtime_error("radix2_complex_omp: N must be a power of two");
    const std::size_t half_n = n / 2;
    Complex* a = work.data();

    ComplexVec w(half_n);
    const Complex step = twiddle(1, n);
    Complex c;
    for (std::size_t j = 0; j < half_n; ++j) {
      if (j % kTwiddleBlock == 0)
        c = twiddle(j, n);
      else
        c *= step;
      w[j] = c;
    }

    std::size_t r = 0;
    for (std::size_t i = 0; i < n; ++i) {
      if (r > i) std::swap(a[i], a[r]);
      std::size_t m = n >> 1;
      while (m != 0 && (r & m) != 0) {
        r ^= m;
        m >>= 1;
      }
      r |= m;
    }

    double s = 1.0;
    int e = 0;
    for (std::size_t len = 2; len <= n; len <<= 1) {
      const std::size_t half = len / 2;
      const std::size_t stride = n / len;
      double m = 0.0;
      for (std::size_t base = 0; base < n; base += len) {
        for (std::size_t j = 0; j < half; ++j) {
          const std::size_t i = base + j;
          const Complex u = a[i] * s;
          const Complex t = w[j * stride] * (a[i + half] * s);
          a[i] = u + t;
          a[i + half] = u - t;
          m = std::max(m, std::max(cmax(a[i]), cmax(a[i + half])));
        }
      }
      s = 1.0;
      if (len < n && m >= kScaleLimit) {
        s = 0.5;
        ++e;
      }
    }

    if (e != 0) {
      const double f = std::ldexp(1.0, e);
      for (std::size_t i = 0; i < n; ++i) a[i] *= f;
    }
  }
};

}

REGISTER_FFT_BACKEND(Radix2ComplexOmpBackend, "radix2_complex_omp");
