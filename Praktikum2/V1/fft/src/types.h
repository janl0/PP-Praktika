#pragma once
#include <complex>
#include <cstdint>
#include <vector>

using Complex = std::complex<double>;
using RealVec = std::vector<double>;
using ComplexVec = std::vector<Complex>;

// Exit codes used by all commands.
constexpr int kExitOk = 0;
constexpr int kExitDifferent = 1;  // compare: results differ
constexpr int kExitError = 2;      // usage error, I/O error, incomparable runs, ...
