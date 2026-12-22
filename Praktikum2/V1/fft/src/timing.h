#pragma once
#include <vector>
#include <nlohmann/json.hpp>

struct TimingStats {
  std::vector<double> times_ms;  // measured repeats only (warmup excluded)
  double min_ms = 0, median_ms = 0, mean_ms = 0, max_ms = 0;
};
TimingStats compute_stats(const std::vector<double>& times_ms);
// {"repeat":R,"warmup":W,"times_ms":[...],"min_ms":..,"median_ms":..,"mean_ms":..,"max_ms":..}
nlohmann::json timing_to_json(const TimingStats& s, unsigned repeat, unsigned warmup);
