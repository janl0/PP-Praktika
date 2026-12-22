#include "spectrum.h"

#include <algorithm>
#include <cmath>

double amplitude(const Complex& x, std::uint64_t k, std::uint64_t n) {
  const double scale = (k == 0 || 2 * k == n) ? 1.0 : 2.0;
  return scale * std::abs(x) / static_cast<double>(n);
}

std::vector<Peak> find_peaks(const ComplexVec& x, std::uint64_t n, double sample_rate,
                             std::size_t k, std::uint64_t stride) {
  if (stride == 0) stride = 1;
  // Only bins 0..N/2 are relevant for a real input.
  const std::size_t m = std::min<std::size_t>(x.size(), static_cast<std::size_t>(n / 2 / stride + 1));
  std::vector<Peak> peaks;
  auto amp = [&](std::size_t j) { return amplitude(x[j], j * stride, n); };
  for (std::size_t j = 0; j < m; ++j) {
    const double a = amp(j);
    const bool left_ok = j == 0 || a > amp(j - 1);
    const bool right_ok = j + 1 >= m || a >= amp(j + 1);
    if (left_ok && right_ok && a > 0)
      peaks.push_back({j * stride, bin_frequency(j * stride, n, sample_rate), a, std::arg(x[j])});
  }
  const std::size_t keep = std::min(k, peaks.size());
  std::partial_sort(peaks.begin(), peaks.begin() + keep, peaks.end(),
                    [](const Peak& a, const Peak& b) { return a.amplitude > b.amplitude; });
  peaks.resize(keep);
  return peaks;
}

nlohmann::json peaks_to_json(const std::vector<Peak>& p) {
  nlohmann::json a = nlohmann::json::array();
  for (const Peak& q : p)
    a.push_back({{"bin", q.bin}, {"frequency", q.frequency}, {"amplitude", q.amplitude}, {"phase", q.phase}});
  return a;
}
