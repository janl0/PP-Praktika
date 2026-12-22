#include <iostream>

#include "backends/backend.h"
#include "backends/omp_util.h"

namespace {

constexpr std::uint64_t kSoftMax = std::uint64_t{1} << 18;
constexpr std::uint64_t kWarnAbove = std::uint64_t{1} << 16;

class DftOmpBackend : public FftBackend {
 public:
  std::string name() const override { return "dft_omp"; }
  std::uint64_t soft_max_n() const override { return kSoftMax; }

  void load(const RealVec& input, ComplexVec& work) override {
    omp_parallel_load(input, work);
    if (input.size() > kWarnAbove)
      std::cerr << "warning: dft_omp is O(N^2); N=" << input.size() << " will be slow\n";
  }

  void forward(ComplexVec& work) override {
    const std::size_t n = work.size();
    if (n == 0) return;
    ComplexVec w;
    omp_twiddles(w, n, n);
    const ComplexVec x = work;
    const Complex* xp = x.data();
    const Complex* wp = w.data();
    Complex* out = work.data();
#pragma omp parallel for schedule(static)
    for (std::size_t k = 0; k < n; ++k) {
      Complex sum = 0.0;
      std::size_t idx = 0;
      for (std::size_t j = 0; j < n; ++j) {
        sum += xp[j] * wp[idx];
        idx += k;
        if (idx >= n) idx -= n;
      }
      out[k] = sum;
    }
  }
};

}

REGISTER_FFT_BACKEND(DftOmpBackend, "dft_omp");
