#include <cmath>
#include <stdexcept>

#include "backends/backend.h"

namespace {

void fft_rec(const Complex* in, Complex* out, std::size_t n, std::size_t stride,
             const Complex* tw, std::size_t tw_stride) {
  if (n == 1) {
    out[0] = in[0];
    return;
  }
  const std::size_t half = n / 2;
  fft_rec(in, out, half, 2 * stride, tw, 2 * tw_stride);
  fft_rec(in + stride, out + half, half, 2 * stride, tw, 2 * tw_stride);
  for (std::size_t k = 0; k < half; ++k) {
    const Complex e = out[k];
    const Complex t = tw[k * tw_stride] * out[k + half];
    out[k] = e + t;
    out[k + half] = e - t;
  }
}

class RecursiveOmpBackend : public FftBackend {
 public:
  std::string name() const override { return "recursive_omp"; }

  void forward(ComplexVec& work) override {
    const std::size_t n = work.size();
    if (n <= 1) return;
    if ((n & (n - 1)) != 0) throw std::runtime_error("recursive_omp: N must be a power of two");

    const double two_pi = 2.0 * std::acos(-1.0);
    ComplexVec tw(n / 2);
    for (std::size_t j = 0; j < n / 2; ++j) {
      const double a = two_pi * static_cast<double>(j) / static_cast<double>(n);
      tw[j] = Complex(std::cos(a), -std::sin(a));
    }

    const ComplexVec in = work;
    fft_rec(in.data(), work.data(), n, 1, tw.data(), 1);
  }
};

}

REGISTER_FFT_BACKEND(RecursiveOmpBackend, "recursive_omp");
