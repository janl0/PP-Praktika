#include <cmath>
#include <iostream>
#include <stdexcept>

#include "backends/backend.h"

namespace {

constexpr std::uint64_t kSoftMax = std::uint64_t{1} << 18;
constexpr std::uint64_t kWarnAbove = std::uint64_t{1} << 16;

class DftBackend : public FftBackend {
 public:
  std::string name() const override { return "dft"; }
  std::uint64_t soft_max_n() const override { return kSoftMax; }

  void load(const RealVec& input, ComplexVec& work) override {
    FftBackend::load(input, work);
    if (input.size() > kWarnAbove)
      std::cerr << "warning: dft is O(N^2); N=" << input.size() << " will be slow\n";
  }

  void forward(ComplexVec& work) override {
    const std::size_t n = work.size();
    if (n == 0) return;
    const double two_pi = 2.0 * std::acos(-1.0);
    ComplexVec w(n);
    for (std::size_t m = 0; m < n; ++m) {
      const double a = two_pi * static_cast<double>(m) / static_cast<double>(n);
      w[m] = Complex(std::cos(a), -std::sin(a));
    }
    const ComplexVec x = work;
    for (std::size_t k = 0; k < n; ++k) {
      Complex sum = 0.0;
      std::size_t idx = 0;
      for (std::size_t j = 0; j < n; ++j) {
        sum += x[j] * w[idx];
        idx += k;
        if (idx >= n) idx -= n;
      }
      work[k] = sum;
    }
  }
};

}

REGISTER_FFT_BACKEND(DftBackend, "dft");
