#include "rng.h"

#include <cmath>

std::uint64_t rng_u64(std::uint64_t seed, std::uint64_t index, std::uint64_t stream) {
  const std::uint64_t key = splitmix64(seed ^ splitmix64(stream + 0x632BE59BD9B4E019ULL));
  return splitmix64(key ^ splitmix64(index));
}

double rng_uniform01(std::uint64_t seed, std::uint64_t index, std::uint64_t stream) {
  return static_cast<double>(rng_u64(seed, index, stream) >> 11) * 0x1.0p-53;
}

double rng_gaussian(std::uint64_t seed, std::uint64_t index) {
  // Box-Muller with u1 in (0,1] so log() is finite.
  const double u1 = static_cast<double>((rng_u64(seed, index, 0) >> 11) + 1) * 0x1.0p-53;
  const double u2 = rng_uniform01(seed, index, 1);
  constexpr double kTwoPi = 6.283185307179586476925286766559;
  return std::sqrt(-2.0 * std::log(u1)) * std::cos(kTwoPi * u2);
}
