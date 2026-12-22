// Tests for the tolerance-based run comparison.
#include <cmath>
#include <filesystem>
#include <limits>

#include "compare.h"
#include "io.h"
#include "testing.h"

namespace {
void make_run(const std::string& dir, const ComplexVec& out, const std::string& hash,
              std::uint64_t n, std::uint64_t stride = 1) {
  std::filesystem::remove_all(dir);
  ensure_dir(dir);
  nlohmann::json m = base_meta("run");
  m["signal"] = {{"n", n}};
  m["input"] = {{"source", "generated"}, {"hash", hash}};
  m["backend"] = "test";
  if (!out.empty()) {
    write_complex(join_path(dir, kOutputFile), out);
    m["files"] = {{"output", kOutputFile}};
    m["output"] = {{"layout", stride == 1 ? "full" : "sampled"}, {"stride", stride}, {"count", out.size()}};
  } else {
    m["files"] = nlohmann::json::object();
    m["output"] = {{"layout", "none"}, {"stride", 1}, {"count", 0}};
  }
  write_meta(dir, m);
}

ComplexVec signal(std::uint64_t n) {
  ComplexVec v(n);
  for (std::uint64_t i = 0; i < n; ++i) v[i] = Complex(std::sin(0.1 * i) * 100, std::cos(0.37 * i) * 50);
  return v;
}

using S = CompareResult::Status;
}  // namespace

static void test_compare() {
  const std::uint64_t n = 4096;
  const double eps = std::numeric_limits<double>::epsilon();
  CompareOptions opt;
  opt.chunk = 1000;  // exercise chunk boundaries
  const ComplexVec a = signal(n);
  make_run("cmp_a", a, "0x1", n);

  // Identical.
  make_run("cmp_b", a, "0x1", n);
  CompareResult r = compare_runs("cmp_a", "cmp_b", opt);
  CHECK(r.status == S::Equal && r.rel_l2_error == 0 && r.bitwise_mismatches == 0 && r.compared == n);

  // Rounding-level perturbation: equal, but not bitwise.
  ComplexVec b = a;
  for (std::uint64_t i = 0; i < n; i += 3) b[i] *= (1.0 + 4 * eps);
  make_run("cmp_b", b, "0x1", n);
  r = compare_runs("cmp_a", "cmp_b", opt);
  CHECK(r.status == S::Equal && r.bitwise_mismatches > 0);
  CompareOptions bw = opt;
  bw.bitwise = true;
  CHECK(compare_runs("cmp_a", "cmp_b", bw).status == S::Different);

  // Real error in one bin: different, located correctly.
  b = a;
  b[1234] += Complex(1e-3, 0);
  make_run("cmp_b", b, "0x1", n);
  r = compare_runs("cmp_a", "cmp_b", opt);
  CHECK(r.status == S::Different && r.max_abs_error_bin == 1234);
  CHECK_NEAR(r.max_abs_error, 1e-3, 1e-12);
  CompareOptions loose = opt;
  loose.atol = 2e-3;
  CHECK(compare_runs("cmp_a", "cmp_b", loose).status == S::Equal);

  // NaN is never equal.
  b = a;
  b[7] = Complex(std::nan(""), 0);
  make_run("cmp_b", b, "0x1", n);
  CHECK(compare_runs("cmp_a", "cmp_b", loose).status == S::Different);

  // Different input or N: incomparable.
  make_run("cmp_b", a, "0x2", n);
  CHECK(compare_runs("cmp_a", "cmp_b", opt).status == S::Incomparable);
  make_run("cmp_b", ComplexVec(a.begin(), a.begin() + n / 2), "0x1", n / 2);
  CHECK(compare_runs("cmp_a", "cmp_b", opt).status == S::Incomparable);
  // No output.
  make_run("cmp_b", {}, "0x1", n);
  CHECK(compare_runs("cmp_a", "cmp_b", opt).status == S::Incomparable);
  // Size mismatch with meta.
  make_run("cmp_b", ComplexVec(a.begin(), a.begin() + 10), "0x1", n);
  CHECK(compare_runs("cmp_a", "cmp_b", opt).status == S::Incomparable);

  // Sampled vs full: compared on the sampled grid.
  ComplexVec s;
  for (std::uint64_t k = 0; k < n; k += 8) s.push_back(a[k]);
  make_run("cmp_b", s, "0x1", n, 8);
  CHECK(compare_runs("cmp_a", "cmp_b", opt).status == S::Incomparable);  // opt-in only
  CompareOptions sampled = opt;
  sampled.allow_sampled = true;
  r = compare_runs("cmp_a", "cmp_b", sampled);
  CHECK(r.status == S::Equal && r.stride == 8 && r.compared == n / 8);
  make_run("cmp_c", ComplexVec(s.begin(), s.begin() + n / 6 + 1), "0x1", n, 6);  // 6 does not divide 8
  CHECK(compare_runs("cmp_b", "cmp_c", sampled).status == S::Incomparable);

  // Extreme magnitudes: the norms must neither underflow nor overflow.
  for (double scale : {1e-170, 1e160}) {
    ComplexVec x = a, y = a;
    for (auto& v : x) v *= scale;
    for (auto& v : y) v *= -1000 * scale;
    make_run("cmp_a", x, "0x1", n);
    make_run("cmp_b", y, "0x1", n);
    r = compare_runs("cmp_a", "cmp_b", opt);
    CHECK(r.status == S::Different && r.rel_l2_error > 0.5);
    y = x;
    y[99] += x[99] * 1e-3;
    make_run("cmp_b", y, "0x1", n);
    CHECK(compare_runs("cmp_a", "cmp_b", opt).status == S::Different);
    make_run("cmp_b", x, "0x1", n);
    CHECK(compare_runs("cmp_a", "cmp_b", opt).status == S::Equal);
  }
  // Infinity is never equal, not even to itself.
  ComplexVec inf_v = a;
  inf_v[5] = Complex(INFINITY, 0);
  make_run("cmp_a", inf_v, "0x1", n);
  make_run("cmp_b", inf_v, "0x1", n);
  CHECK(compare_runs("cmp_a", "cmp_b", opt).status == S::Different);

  CHECK(default_rtol(1024) > 0 && default_rtol(1 << 20) > default_rtol(1024));
  for (const char* d : {"cmp_a", "cmp_b", "cmp_c"}) std::filesystem::remove_all(d);
}

TEST_MAIN(test_compare())
