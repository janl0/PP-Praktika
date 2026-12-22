#include "timing.h"

#include <algorithm>
#include <numeric>
#include <stdexcept>

TimingStats compute_stats(const std::vector<double>& times_ms) {
  if (times_ms.empty()) throw std::invalid_argument("compute_stats: no measurements");
  TimingStats s;
  s.times_ms = times_ms;
  std::vector<double> sorted = times_ms;
  std::sort(sorted.begin(), sorted.end());
  const std::size_t n = sorted.size();
  s.min_ms = sorted.front();
  s.max_ms = sorted.back();
  s.median_ms = (n % 2 == 1) ? sorted[n / 2] : 0.5 * (sorted[n / 2 - 1] + sorted[n / 2]);
  s.mean_ms = std::accumulate(sorted.begin(), sorted.end(), 0.0) / static_cast<double>(n);
  return s;
}

nlohmann::json timing_to_json(const TimingStats& s, unsigned repeat, unsigned warmup) {
  return {{"repeat", repeat},       {"warmup", warmup},         {"times_ms", s.times_ms},
          {"min_ms", s.min_ms},     {"median_ms", s.median_ms}, {"mean_ms", s.mean_ms},
          {"max_ms", s.max_ms}};
}
