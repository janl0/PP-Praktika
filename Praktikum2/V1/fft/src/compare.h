#pragma once
// Tolerance-based comparison of the FFT outputs of two run directories (PLAN.md §9).
#include <cstdint>
#include <optional>
#include <string>

#include <nlohmann/json.hpp>

struct CompareOptions {
  std::optional<double> rtol;  // default: 10 * eps * log2(N)
  double atol = 0.0;           // also equal if max |a-b| <= atol
  bool bitwise = false;        // require identical bit patterns
  bool allow_sampled = false;  // compare sampled outputs on their common grid (approximate)
  std::size_t chunk = std::size_t{1} << 20;  // values per read
};

struct CompareResult {
  enum class Status { Equal, Different, Incomparable } status = Status::Incomparable;
  std::string reason;
  std::uint64_t n = 0;
  std::uint64_t stride = 1;    // compared bins 0, stride, 2*stride, ...
  std::uint64_t compared = 0;  // number of compared values
  double max_abs_error = 0.0;
  std::uint64_t max_abs_error_bin = 0;
  double rel_l2_error = 0.0;          // ||a-b||_2 / max(||a||_2, ||b||_2)
  double max_error_rel_to_max = 0.0;  // max|a-b| / max(max|a|, max|b|)
  std::uint64_t bitwise_mismatches = 0;
  bool has_nan = false;  // NaN or inf in either output (never equal)
  double rtol = 0.0, atol = 0.0;
};

double default_rtol(std::uint64_t n);
CompareResult compare_runs(const std::string& dir_a, const std::string& dir_b, const CompareOptions& opt);
nlohmann::json compare_to_json(const CompareResult& r, const nlohmann::json& meta_a, const nlohmann::json& meta_b);
