#pragma once
#include <cmath>
#include <cstddef>

#include "types.h"

inline void omp_parallel_load(const RealVec& input, ComplexVec& work) {
  const std::size_t n = input.size();
  work.resize(n);
  Complex* w = work.data();
  const double* x = input.data();
#pragma omp parallel for schedule(static)
  for (std::size_t i = 0; i < n; ++i) w[i] = Complex(x[i], 0.0);
}

inline void omp_twiddles(ComplexVec& w, std::size_t n, std::size_t count) {
  w.resize(count);
  const double two_pi = 2.0 * std::acos(-1.0);
  Complex* p = w.data();
#pragma omp parallel for schedule(static)
  for (std::size_t j = 0; j < count; ++j) {
    const double a = two_pi * static_cast<double>(j) / static_cast<double>(n);
    p[j] = Complex(std::cos(a), -std::sin(a));
  }
}
