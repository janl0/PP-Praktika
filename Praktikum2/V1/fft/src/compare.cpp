#include "compare.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>

#include "io.h"
#include "types.h"

namespace {
struct OutputInfo {
  std::string layout;
  std::uint64_t stride = 1, count = 0;
};

OutputInfo output_info(const nlohmann::json& meta) {
  OutputInfo o;
  const auto out = meta.value("output", nlohmann::json::object());
  o.layout = out.value("layout", std::string("none"));
  o.stride = out.value("stride", std::uint64_t{1});
  o.count = out.value("count", std::uint64_t{0});
  return o;
}

// Reads every `step`-th value of a complex128 file, chunk by chunk.
class StridedReader {
 public:
  StridedReader(const std::string& path, std::uint64_t step, std::size_t chunk)
      : r_(path), step_(step), chunk_(chunk) {}
  std::uint64_t file_count() const { return r_.size(); }
  // Fills `out` with up to `max` selected values; returns the number delivered.
  std::size_t next(ComplexVec& out, std::size_t max) {
    out.clear();
    while (out.size() < max) {
      if (pos_ >= buf_.size()) {
        pos_ = 0;
        if (r_.read(buf_, chunk_) == 0) break;
      }
      if (file_index_ % step_ == 0) out.push_back(buf_[pos_]);
      ++pos_;
      ++file_index_;
    }
    return out.size();
  }

 private:
  ComplexFileReader r_;
  std::uint64_t step_;
  std::size_t chunk_;
  ComplexVec buf_;
  std::size_t pos_ = 0;
  std::uint64_t file_index_ = 0;
};

// Euclidean norm accumulated LAPACK-nrm2 style (scale * sqrt(ssq)): no overflow or
// underflow of the intermediate sum of squares, whatever the magnitude of the data.
struct ScaledNorm {
  double scale = 0.0, ssq = 1.0;
  void add(double x) {
    const double ax = std::fabs(x);
    if (ax == 0.0) return;
    if (scale < ax) {
      ssq = 1.0 + ssq * (scale / ax) * (scale / ax);
      scale = ax;
    } else {
      ssq += (ax / scale) * (ax / scale);
    }
  }
  void add(const Complex& z) { add(z.real()); add(z.imag()); }
  double value() const { return scale * std::sqrt(ssq); }
};

bool finite(const Complex& z) { return std::isfinite(z.real()) && std::isfinite(z.imag()); }

CompareResult incomparable(CompareResult r, std::string why) {
  r.status = CompareResult::Status::Incomparable;
  r.reason = std::move(why);
  return r;
}
}  // namespace

double default_rtol(std::uint64_t n) {
  const double log2n = n > 1 ? std::log2(static_cast<double>(n)) : 1.0;
  return 10.0 * std::numeric_limits<double>::epsilon() * log2n;
}

CompareResult compare_runs(const std::string& dir_a, const std::string& dir_b, const CompareOptions& opt) {
  CompareResult r;
  const nlohmann::json ma = read_meta(dir_a), mb = read_meta(dir_b);
  const std::uint64_t na = ma.at("signal").at("n").get<std::uint64_t>();
  const std::uint64_t nb = mb.at("signal").at("n").get<std::uint64_t>();
  r.n = na;
  r.rtol = opt.rtol ? *opt.rtol : default_rtol(na);
  r.atol = opt.atol;
  if (na != nb) return incomparable(r, "different N (" + std::to_string(na) + " vs " + std::to_string(nb) + ")");
  const std::string ha = ma.value("input", nlohmann::json::object()).value("hash", std::string());
  const std::string hb = mb.value("input", nlohmann::json::object()).value("hash", std::string());
  if (ha.empty() || ha != hb) return incomparable(r, "different input data (hash " + ha + " vs " + hb + ")");

  const OutputInfo oa = output_info(ma), ob = output_info(mb);
  if (oa.layout == "none" || ob.layout == "none" || !ma.contains("files") || !mb.contains("files") ||
      !ma["files"].contains("output") || !mb["files"].contains("output"))
    return incomparable(r, "a run has no stored output (run without --no-output)");
  // Compare on the coarser of the two grids; it must contain the finer one.
  const std::uint64_t s = std::max(oa.stride, ob.stride);
  if (oa.stride == 0 || ob.stride == 0 || s % oa.stride != 0 || s % ob.stride != 0)
    return incomparable(r, "incompatible output strides " + std::to_string(oa.stride) + " and " +
                               std::to_string(ob.stride));
  if (s > 1 && !opt.allow_sampled)
    return incomparable(r, "a run has sampled output (--output-sample " + std::to_string(s) +
                               "); rerun with full output, or pass --allow-sampled for an approximate check");
  r.stride = s;
  const std::uint64_t expected = (na + s - 1) / s;

  StridedReader ra(join_path(dir_a, ma["files"]["output"].get<std::string>()), s / oa.stride, opt.chunk);
  StridedReader rb(join_path(dir_b, mb["files"]["output"].get<std::string>()), s / ob.stride, opt.chunk);
  if (ra.file_count() != (na + oa.stride - 1) / oa.stride || rb.file_count() != (na + ob.stride - 1) / ob.stride)
    return incomparable(r, "output.bin size does not match meta.json");

  ScaledNorm norm_d, norm_a, norm_b;
  double max_a = 0.0, max_b = 0.0;
  ComplexVec a, b;
  std::uint64_t j = 0;
  while (true) {
    const std::size_t ga = ra.next(a, opt.chunk), gb = rb.next(b, opt.chunk);
    if (ga != gb) return incomparable(r, "outputs have different lengths");
    if (ga == 0) break;
    for (std::size_t i = 0; i < ga; ++i, ++j) {
      if (std::memcmp(&a[i], &b[i], sizeof(Complex)) != 0) ++r.bitwise_mismatches;
      if (!finite(a[i]) || !finite(b[i])) {
        if (!r.has_nan) r.max_abs_error_bin = j * s;
        r.has_nan = true;
        continue;
      }
      const Complex diff = a[i] - b[i];  // may overflow to inf for huge values: then "different"
      const double d = std::abs(diff);
      if (d > r.max_abs_error || std::isinf(d)) {
        if (!std::isinf(r.max_abs_error)) r.max_abs_error_bin = j * s;
        r.max_abs_error = d;
      }
      if (finite(diff)) norm_d.add(diff); else norm_d.add(INFINITY);
      norm_a.add(a[i]);
      norm_b.add(b[i]);
      max_a = std::max(max_a, std::abs(a[i]));
      max_b = std::max(max_b, std::abs(b[i]));
    }
  }
  r.compared = j;
  if (j != expected) return incomparable(r, "unexpected number of output values");

  const double ref = std::max(norm_a.value(), norm_b.value()), nd = norm_d.value();
  r.rel_l2_error = ref > 0 ? nd / ref : (nd > 0 ? INFINITY : 0.0);
  const double ref_max = std::max(max_a, max_b);
  r.max_error_rel_to_max = ref_max > 0 ? r.max_abs_error / ref_max : (r.max_abs_error > 0 ? INFINITY : 0.0);

  bool equal;
  if (r.has_nan) {
    equal = false;
    r.reason = "non-finite value (NaN/inf) in output, first at bin " + std::to_string(r.max_abs_error_bin);
    r.max_abs_error = r.rel_l2_error = r.max_error_rel_to_max = INFINITY;
  } else if (opt.bitwise) {
    equal = r.bitwise_mismatches == 0;
    r.reason = equal ? "bitwise identical" : std::to_string(r.bitwise_mismatches) + " values differ bitwise";
  } else {
    const bool rel_ok = r.rel_l2_error <= r.rtol, abs_ok = r.max_abs_error <= r.atol;
    equal = rel_ok || abs_ok;
    r.reason = rel_ok ? "relative L2 error within rtol"
                      : abs_ok ? "max abs error within atol" : "relative L2 error exceeds rtol";
  }
  if (r.stride > 1)
    r.reason += " (APPROXIMATE: only every " + std::to_string(r.stride) +
                "-th bin compared; errors in other bins are not seen)";
  r.status = equal ? CompareResult::Status::Equal : CompareResult::Status::Different;
  return r;
}

nlohmann::json compare_to_json(const CompareResult& r, const nlohmann::json& ma, const nlohmann::json& mb) {
  auto num = [](double v) { return std::isfinite(v) ? nlohmann::json(v) : nlohmann::json(std::to_string(v)); };
  auto run_info = [](const nlohmann::json& m) {
    nlohmann::json o{{"backend", m.value("backend", nlohmann::json(nullptr))},
                     {"label", m.value("label", nlohmann::json(nullptr))}};
    if (m.contains("timing")) o["median_ms"] = m["timing"].value("median_ms", 0.0);
    return o;
  };
  nlohmann::json j{
      {"equal", r.status == CompareResult::Status::Equal},
      {"status", r.status == CompareResult::Status::Equal       ? "equal"
                 : r.status == CompareResult::Status::Different ? "different"
                                                                : "incomparable"},
      {"reason", r.reason},
      {"n", r.n},
      {"stride", r.stride},
      {"compared", r.compared},
      {"metrics",
       {{"max_abs_error", num(r.max_abs_error)},
        {"max_abs_error_bin", r.max_abs_error_bin},
        {"rel_l2_error", num(r.rel_l2_error)},
        {"max_error_rel_to_max", num(r.max_error_rel_to_max)},
        {"bitwise_mismatches", r.bitwise_mismatches}}},
      {"tolerance", {{"rtol", r.rtol}, {"atol", r.atol}, {"mode", "rel_l2"}, {"approximate", r.stride > 1}}},
      {"a", ma.is_null() ? nlohmann::json(nullptr) : run_info(ma)},
      {"b", mb.is_null() ? nlohmann::json(nullptr) : run_info(mb)}};
  const double ta = j["a"].is_object() ? j["a"].value("median_ms", 0.0) : 0.0;
  const double tb = j["b"].is_object() ? j["b"].value("median_ms", 0.0) : 0.0;
  // Typical use: compare <baseline> <new>  ->  speedup of B relative to baseline A.
  if (ta > 0 && tb > 0) j["speedup_b_over_a"] = ta / tb;
  return j;
}
