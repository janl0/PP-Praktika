#include <cmath>
#include <utility>
#include <stdexcept>

#include "backends/backend.h"
#include "backends/bitrev.h"

namespace {

class Radix2OmpBackend : public FftBackend {
 public:
  std::string name() const override { return "radix2_omp"; }

  void forward(ComplexVec& work) override {
    const std::size_t n = work.size();
    if (n <= 1) return;
    if ((n & (n - 1)) != 0) throw std::runtime_error("radix2_omp: N must be a power of two");

    const unsigned bits = log2_pow2(n);
    const std::size_t half_n = n / 2;
    const double two_pi = 2.0 * std::acos(-1.0);
    ComplexVec w(half_n);
    for (std::size_t j = 0; j < half_n; ++j) {
      const double a = two_pi * static_cast<double>(j) / static_cast<double>(n);
      w[j] = Complex(std::cos(a), -std::sin(a));
    }

    for (std::size_t i = 0; i < n; ++i) {
      const std::size_t j = static_cast<std::size_t>(reverse_bits(i, bits));
      if (j > i) std::swap(work[i], work[j]);
    }

    for (std::size_t len = 2; len <= n; len <<= 1) {
      const std::size_t half = len / 2;
      const std::size_t stride = n / len;
      for (std::size_t base = 0; base < n; base += len) {
        for (std::size_t j = 0; j < half; ++j) {
          const Complex t = w[j * stride] * work[base + j + half];
          const Complex u = work[base + j];
          work[base + j] = u + t;
          work[base + j + half] = u - t;
        }
      }
    }
  }
};

}

REGISTER_FFT_BACKEND(Radix2OmpBackend, "radix2_omp");
