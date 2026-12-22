#pragma once
#include <cstddef>
#include <cstdint>

inline std::uint64_t reverse_bits(std::uint64_t x, unsigned bits) {
  std::uint64_t r = 0;
  for (unsigned b = 0; b < bits; ++b) {
    r = (r << 1) | (x & 1u);
    x >>= 1;
  }
  return r;
}

inline unsigned log2_pow2(std::uint64_t n) {
  unsigned l = 0;
  while ((std::uint64_t{1} << l) < n) ++l;
  return l;
}
