#pragma once
// Helpers for interpreting an (unnormalized) forward DFT  X_k = sum_n x_n e^{-2 pi i k n / N}.
#include <cstdint>
#include <vector>

#include <nlohmann/json.hpp>

#include "types.h"

inline double bin_frequency(std::uint64_t k, std::uint64_t n, double sample_rate) {
  return static_cast<double>(k) * sample_rate / static_cast<double>(n);
}

// Single-sided amplitude estimate of a real input: |X_k| * 2/N (|X_0|/N for DC and Nyquist).
double amplitude(const Complex& x, std::uint64_t k, std::uint64_t n);

struct Peak {
  std::uint64_t bin;
  double frequency;  // Hz
  double amplitude;  // single-sided amplitude estimate
  double phase;      // rad
};

// Top-k local maxima of the amplitude over bins 0..N/2 (descending by amplitude).
// `x` may be a strided sample of the full spectrum: x[j] is bin j*stride.
std::vector<Peak> find_peaks(const ComplexVec& x, std::uint64_t n, double sample_rate,
                             std::size_t k, std::uint64_t stride = 1);
nlohmann::json peaks_to_json(const std::vector<Peak>& p);
