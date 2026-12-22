#include <cstdio>
#include <iostream>
#include <stdexcept>

#include "cli.h"
#include "commands.h"
#include "compare.h"
#include "io.h"
#include "types.h"

static const char* kHelp =
    "usage: fftapp compare DIR_A DIR_B [--rtol x] [--atol y] [--bitwise] [--allow-sampled]\n"
    "                      [--report text|json]\n\n"
    "Compares the FFT outputs of two runs of the same input (same N and input hash).\n"
    "Equal if  ||a-b||_2 / max(||a||_2, ||b||_2) <= rtol  or  max|a-b| <= atol.\n"
    "  --rtol x    default 10 * eps * log2(N)\n"
    "  --atol y    default 0 (disabled)\n"
    "  --bitwise   require bit-identical results instead\n"
    "  --allow-sampled  also compare sampled outputs (--output-sample), on the coarser\n"
    "                   common grid. APPROXIMATE: the norms only cover the compared bins,\n"
    "                   so energy or errors between grid points are not seen.\n"
    "Exit code: 0 equal, 1 different, 2 error / incomparable.\n";

int cmd_compare(const std::vector<std::string>& argv) {
  Args args(argv, {"help", "bitwise", "allow-sampled"}, {"rtol", "atol", "report"});
  if (args.flag("help")) { std::cout << kHelp; return kExitOk; }
  if (args.positionals().size() != 2) throw std::runtime_error("expected two run directories (see --help)");
  const std::string report = args.get_or("report", "text");
  if (report != "text" && report != "json") throw std::runtime_error("--report must be 'text' or 'json'");

  CompareOptions opt;
  if (args.has("rtol")) opt.rtol = args.get_double("rtol", 0.0);
  opt.atol = args.get_double("atol", 0.0);
  opt.bitwise = args.flag("bitwise");
  opt.allow_sampled = args.flag("allow-sampled");
  if ((opt.rtol && *opt.rtol < 0) || opt.atol < 0) throw std::runtime_error("tolerances must be >= 0");

  const std::string a = args.positionals()[0], b = args.positionals()[1];
  const CompareResult r = compare_runs(a, b, opt);
  const int code = r.status == CompareResult::Status::Equal       ? kExitOk
                   : r.status == CompareResult::Status::Different ? kExitDifferent
                                                                  : kExitError;
  if (report == "json") {
    std::cout << compare_to_json(r, read_meta(a), read_meta(b)).dump(2) << "\n";
    return code;
  }
  const char* verdict = code == kExitOk ? "EQUAL" : code == kExitDifferent ? "DIFFERENT" : "INCOMPARABLE";
  const nlohmann::json info = compare_to_json(r, read_meta(a), read_meta(b));
  for (const char* side : {"a", "b"}) {
    const nlohmann::json& o = info[side];
    const std::string name = o["label"].is_string() ? o["label"].get<std::string>() : (side[0] == 'a' ? a : b);
    const std::string& dir = side[0] == 'a' ? a : b;
    std::printf("%s: %-24s (%s)  backend=%s", side[0] == 'a' ? "A" : "B", name.c_str(), dir.c_str(),
                o["backend"].is_string() ? o["backend"].get<std::string>().c_str() : "-");
    if (o.contains("median_ms")) std::printf("  median %.4g ms", o["median_ms"].get<double>());
    std::printf("\n");
  }
  if (info.contains("speedup_b_over_a"))
    std::printf("speedup B vs A: %.3fx\n", info["speedup_b_over_a"].get<double>());
  std::printf("%s: %s\n", verdict, r.reason.c_str());
  if (r.status != CompareResult::Status::Incomparable) {
    std::printf("  N=%llu, compared %llu bins (stride %llu)\n", (unsigned long long)r.n,
                (unsigned long long)r.compared, (unsigned long long)r.stride);
    std::printf("  relative L2 error    %.3e   (rtol %.3e)\n", r.rel_l2_error, r.rtol);
    std::printf("  max abs error        %.3e   at bin %llu   (atol %.3e)\n", r.max_abs_error,
                (unsigned long long)r.max_abs_error_bin, r.atol);
    std::printf("  max error / max|X|   %.3e\n", r.max_error_rel_to_max);
    std::printf("  bitwise mismatches   %llu\n", (unsigned long long)r.bitwise_mismatches);
  }
  return code;
}
