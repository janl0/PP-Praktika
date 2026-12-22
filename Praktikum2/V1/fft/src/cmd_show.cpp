// fftapp show DIR: terminal plots (time domain, spectrum) and a peak table for a run dir.
#include <sys/ioctl.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "cli.h"
#include "commands.h"
#include "config.h"
#include "generator.h"
#include "io.h"
#include "spectrum.h"
#include "termplot.h"
#include "types.h"

namespace fs = std::filesystem;
using nlohmann::json;

namespace {

constexpr double kDbRange = 120.0;  // spectrum dB plots are clamped to max - 120 dB

void print_usage() {
  std::cout <<
      "usage: fftapp show DIR [options]\n"
      "  --what time|spectrum|both   which plots to draw (default both)\n"
      "  --db                        spectrum in dB instead of linear amplitude\n"
      "  --peaks k                   number of peaks in the table (default 5)\n"
      "  --width W                   total line width (default: terminal width, max 400)\n"
      "  --height H                  plot height in rows (default 16)\n"
      "  --ascii                     plain ASCII plots instead of braille\n"
      "  --help                      show this help\n"
      "Colors are used only when stdout is a terminal and NO_COLOR is unset.\n";
}

struct ShowOptions {
  bool time = true;
  bool spectrum = true;
  bool db = false;
  bool ascii = false;
  bool color = false;
  std::uint64_t peaks = 5;
  int width = 100;
  int height = 16;
};

int terminal_width() {
  struct winsize ws {};
  if (isatty(STDOUT_FILENO) && ioctl(STDOUT_FILENO, TIOCGWINSZ, &ws) == 0 && ws.ws_col > 0)
    return ws.ws_col;
  return 100;
}

// File name of `key` as recorded in meta["files"]; falls back to the standard name
// only for metas that do not list files at all. Empty means "not present in this run".
std::string recorded_name(const json& meta, const char* key, const char* fallback) {
  if (!meta.contains("files") || !meta["files"].is_object()) return fallback;
  return meta["files"].value(key, std::string());
}

// Full path if the file is recorded and exists on disk, otherwise empty.
std::string existing_path(const std::string& dir, const std::string& name) {
  if (name.empty()) return {};
  const std::string p = join_path(dir, name);
  return fs::is_regular_file(p) ? p : std::string();
}

std::string fmt(double v, const char* spec = "%.4g") {
  char buf[64];
  std::snprintf(buf, sizeof buf, spec, v);
  return buf;
}

// One-line description of the configured signal (the frequencies that should show up).
std::string describe_components(const json& signal) {
  std::string out;
  if (!signal.contains("components") || !signal["components"].is_array()) return "none";
  for (const auto& c : signal["components"]) {
    if (!out.empty()) out += ", ";
    const std::string type = c.value("type", std::string("?"));
    if (type == "chirp") {
      out += "chirp " + fmt(c.value("f0", 0.0)) + "->" + fmt(c.value("f1", 0.0)) + " Hz";
    } else if (type == "impulse") {
      out += "impulse @" + std::to_string(c.value("position", std::uint64_t(0)));
    } else {
      out += type + " " + fmt(c.value("frequency", 0.0)) + " Hz";
    }
  }
  if (signal.contains("noise") && signal["noise"].is_object()) {
    const json& nz = signal["noise"];
    out += (out.empty() ? "" : ", ") + nz.value("type", std::string("none"));
    if (nz.value("type", std::string("none")) != "none") out += " noise sigma=" + fmt(nz.value("sigma", 0.0));
  }
  return out.empty() ? "none" : out;
}

void print_header(const std::string& dir, const json& meta) {
  const json signal = meta.value("signal", json::object());
  const std::string command = meta.value("command", std::string("?"));
  std::cout << "fftapp show " << dir << "\n";
  if (meta.contains("label") && meta["label"].is_string()) std::cout << "  label: " << meta["label"].get<std::string>() << "\n";
  std::cout << "  command=" << command;
  if (meta.contains("backend")) std::cout << "  backend=" << meta.value("backend", std::string());
  std::cout << "  N=" << signal.value("n", std::uint64_t(0))
            << "  fs=" << fmt(signal.value("sample_rate", 0.0)) << " Hz"
            << "  seed=" << signal.value("seed", std::uint64_t(0)) << "\n";
  std::cout << "  configured: " << describe_components(signal) << "\n";
  if (meta.contains("timing") && meta["timing"].is_object()) {
    const json& t = meta["timing"];
    std::cout << "  timing: repeat=" << t.value("repeat", 0) << " warmup=" << t.value("warmup", 0)
              << "  min=" << fmt(t.value("min_ms", 0.0)) << " ms"
              << "  median=" << fmt(t.value("median_ms", 0.0)) << " ms"
              << "  mean=" << fmt(t.value("mean_ms", 0.0)) << " ms"
              << "  max=" << fmt(t.value("max_ms", 0.0)) << " ms\n";
  }
  std::cout << "\n";
}

// Time-domain data for a run dir without input.bin/clean.bin (run dirs hold only meta and
// output): a file-sourced input is read from its original dir; a generated one is
// regenerated from meta["signal"], which is deterministic. Returns false if neither works.
bool reconstruct_time(const json& meta, RealVec& input, RealVec& clean, std::string& note) {
  const json in = meta.value("input", json::object());
  if (in.value("source", std::string()) == "file") {
    const std::string src = in.value("path", std::string());
    const std::string ip = existing_path(src, kInputFile), cp = existing_path(src, kCleanFile);
    if (ip.empty() && cp.empty()) { note = "input source dir '" + src + "' not found"; return false; }
    if (!ip.empty()) input = read_real(ip);
    if (!cp.empty()) clean = read_real(cp);
    note = "time data from " + src;
    return true;
  }
  if (!meta.contains("signal")) { note = "no signal config in meta"; return false; }
  SignalConfig c = config_from_json(meta["signal"], default_config());
  validate(c);
  RealVec noisy;
  generate(c, &clean, noisy);
  const std::string recorded = in.value("hash", std::string());
  note = "time data regenerated from meta.signal";
  if (!recorded.empty() && hash_real(noisy) != recorded) note += " (WARNING: input hash differs from meta)";
  input = std::move(noisy);
  return true;
}

void show_time(const RealVec& input, const RealVec& clean, double fs, const ShowOptions& o) {
  std::vector<termplot::Series> series;
  if (!input.empty()) series.push_back({"noisy (input)", input});
  if (!clean.empty()) series.push_back({"clean", clean});
  const std::size_t m = series.empty() ? 0 : series[0].y.size();
  if (series.empty()) {
    std::cout << "time domain: no input.bin or clean.bin in this run\n\n";
    return;
  }
  termplot::Options t;
  t.width = o.width;
  t.height = o.height;
  t.color = o.color;
  t.ascii = o.ascii;
  t.reduce = termplot::Reduce::MinMax;
  t.title = "time domain  (" + std::to_string(m) + " samples)";
  t.x_left = "0 s";
  t.x_right = fs > 0 ? fmt(static_cast<double>(m > 0 ? m - 1 : 0) / fs) + " s" : "last sample";
  for (const auto& line : termplot::plot(series, t)) std::cout << line << "\n";
  std::cout << "\n";
}

void print_peak_table(const std::vector<Peak>& peaks, bool db) {
  std::cout << "peaks:\n";
  std::printf("  %4s %8s %14s %14s %12s", "#", "bin", "frequency [Hz]", "amplitude", "phase [rad]");
  if (db) std::printf(" %10s", "[dB]");
  std::printf("\n");
  for (std::size_t i = 0; i < peaks.size(); ++i) {
    const Peak& p = peaks[i];
    std::printf("  %4zu %8llu %14.4f %14.6g %12.4f", i + 1, static_cast<unsigned long long>(p.bin),
                p.frequency, p.amplitude, p.phase);
    if (db) std::printf(" %10.2f", 20.0 * std::log10(std::max(p.amplitude, 1e-300)));
    std::printf("\n");
  }
  std::cout << "\n";
}

// Peaks stored in meta["output"]["peaks"] (used when output.bin is not available).
std::vector<Peak> peaks_from_meta(const json& output, std::uint64_t k) {
  std::vector<Peak> out;
  if (!output.contains("peaks") || !output["peaks"].is_array()) return out;
  for (const auto& p : output["peaks"]) {
    if (out.size() >= k) break;
    out.push_back(Peak{p.value("bin", std::uint64_t(0)), p.value("frequency", 0.0),
                       p.value("amplitude", 0.0), p.value("phase", 0.0)});
  }
  return out;
}

}  // namespace

int cmd_show(const std::vector<std::string>& argv) {
  Args args(argv, {"help", "db", "ascii"}, {"what", "peaks", "width", "height"});
  if (args.flag("help")) {
    print_usage();
    return kExitOk;
  }
  if (args.positionals().size() != 1) throw std::runtime_error("expected exactly one run directory (see --help)");
  const std::string dir = args.positionals()[0];

  ShowOptions o;
  const std::string what = args.get_or("what", "both");
  if (what == "time") o.spectrum = false;
  else if (what == "spectrum") o.time = false;
  else if (what != "both") throw std::runtime_error("--what must be time, spectrum or both");
  o.db = args.flag("db");
  o.ascii = args.flag("ascii");
  o.color = isatty(STDOUT_FILENO) && std::getenv("NO_COLOR") == nullptr && !o.ascii;
  o.peaks = args.get_u64("peaks", 5);
  if (o.peaks == 0) throw std::runtime_error("--peaks must be at least 1");
  o.width = static_cast<int>(std::clamp<std::uint64_t>(args.get_u64("width", terminal_width()), 40, 400));
  o.height = static_cast<int>(std::clamp<std::uint64_t>(args.get_u64("height", 16), 4, 200));

  const json meta = read_meta(dir);
  const json signal = meta.value("signal", json::object());
  const json output = meta.value("output", json::object());
  const double fs = signal.value("sample_rate", 0.0);

  print_header(dir, meta);

  // ---- time domain ----
  const std::string input_path = existing_path(dir, recorded_name(meta, "input", kInputFile));
  const std::string clean_path = existing_path(dir, recorded_name(meta, "clean", kCleanFile));
  if (o.time) {
    RealVec input, clean;
    if (!input_path.empty()) input = read_real(input_path);
    if (!clean_path.empty()) clean = read_real(clean_path);
    if (input.empty() && clean.empty()) {
      std::string note;
      if (reconstruct_time(meta, input, clean, note)) std::cout << "(" << note << ")\n";
      else std::cout << "(no time-domain data: " << note << ")\n";
    }
    show_time(input, clean, fs, o);
  }

  if (!o.spectrum) return kExitOk;

  // ---- spectrum ----
  const std::string layout = output.value("layout", std::string("none"));
  const std::string output_path = existing_path(dir, recorded_name(meta, "output", kOutputFile));
  std::uint64_t n = signal.value("n", std::uint64_t(0));
  std::uint64_t stride = std::max<std::uint64_t>(1, output.value("stride", std::uint64_t(1)));
  if (layout == "full") stride = 1;

  ComplexVec spec;
  if (!output_path.empty() && layout != "none") spec = read_complex(output_path);

  std::vector<Peak> peaks;
  if (!spec.empty() && n > 0) {
    std::vector<termplot::Series> series(1);
    std::vector<double> amp;
    for (std::size_t j = 0; j < spec.size(); ++j) {
      const std::uint64_t bin = j * stride;
      if (bin > n / 2) break;  // only 0 .. fs/2 is shown
      amp.push_back(amplitude(spec[j], bin, n));
    }
    if (o.db) {
      std::vector<double> db(amp.size());
      double top = -1e300;
      for (std::size_t j = 0; j < amp.size(); ++j) {
        db[j] = 20.0 * std::log10(std::max(amp[j], 1e-300));
        top = std::max(top, db[j]);
      }
      for (auto& v : db) v = std::max(v, top - kDbRange);  // floor for zero bins
      series[0].y = std::move(db);
    } else {
      series[0].y = std::move(amp);
    }
    series[0].name = o.db ? "dB" : "amplitude";

    const double f_last = bin_frequency(static_cast<std::uint64_t>(series[0].y.size() - 1) * stride, n, fs);
    termplot::Options t;
    t.width = o.width;
    t.height = o.height;
    t.color = o.color;
    t.ascii = o.ascii;
    t.reduce = termplot::Reduce::Max;
    t.title = std::string("spectrum ") + (o.db ? "[dB]" : "[linear amplitude]") + "  bins " +
              std::to_string(0) + ".." + std::to_string(n / 2) + (stride > 1 ? " (sampled)" : "");
    t.x_left = "0 Hz";
    t.x_right = fmt(f_last) + " Hz";
    for (const auto& line : termplot::plot(series, t)) std::cout << line << "\n";
    std::cout << "\n";

    // Full spectrum: detect here. Sampled: the run detected peaks on all bins, use those.
    if (layout == "full") peaks = find_peaks(spec, n, fs, o.peaks, 1);
  } else {
    std::cout << "spectrum: no output.bin (layout=" << layout << ")\n\n";
  }

  if (peaks.empty()) peaks = peaks_from_meta(output, o.peaks);  // sampled, or no output.bin
  if (!peaks.empty()) print_peak_table(peaks, o.db);
  return kExitOk;
}

int show_before_report(const std::string& dir) {
  try {
    return cmd_show({dir});
  } catch (const std::exception& e) {
    std::cerr << "fftapp show: error: " << e.what() << "\n";
    return kExitError;
  }
}
