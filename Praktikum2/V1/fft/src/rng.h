#pragma once
// Counter-based RNG: every value depends only on (seed, index, stream), never on call
// order, so data is identical regardless of threads / loop order.
#include <cstdint>

constexpr std::uint64_t splitmix64(std::uint64_t x) {
  x += 0x9E3779B97F4A7C15ULL;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
  return x ^ (x >> 31);
}

std::uint64_t rng_u64(std::uint64_t seed, std::uint64_t index, std::uint64_t stream);
double rng_uniform01(std::uint64_t seed, std::uint64_t index, std::uint64_t stream);  // [0,1)
double rng_gaussian(std::uint64_t seed, std::uint64_t index);  // N(0,1), Box-Muller
