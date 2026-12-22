// `fftapp run`: generate / load input, run an FFT backend with timing, write a run dir.
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <set>
#include <sstream>
#include <stdexcept>

#include <omp.h>

#include "backends/backend.h"
#include "cli.h"
#include "commands.h"
#include "config.h"
#include "generator.h"
#include "io.h"
#include "spectrum.h"
#include "sysinfo.h"
#include "timing.h"
#include "types.h"

namespace {

namespace fs = std::filesystem;
using nlohmann::json;

constexpr std::uint64_t kBytesPerSample = 48;  // input 8 + work 16 + output/twiddles ~24

const char* kHelp =
    "usage:\n"
    "  fftapp run --backend B [--config f] [--n N|--log2n L] [--seed S] [options]\n"
    "  fftapp run --backend B --input DIR [options]\n"
    "  fftapp run --repeat-run DIR [--backend B] [options]\n\n"
    "input (one of):\n"
    "  (default)        generate in memory from defaults < --config < --n/--log2n/--seed\n"
    "  --input DIR      load input.bin + meta.json from a run directory (no --n/--seed/--config)\n"
    "  --repeat-run DIR repeat a run with the signal, backend and run options (repeat, warmup,\n"
    "                   output layout, peaks) stored in DIR/meta.json; options given here override\n\n"
    "options:\n"
    "  --backend B         backend name (see 'fftapp --list-backends')\n"
    "  --repeat R          timed repetitions (default 1)\n"
    "  --warmup W          untimed warm-up runs before the measurement (default 0)\n"
    "  --label TEXT        name for this run, stored in meta.json and shown by show/compare/GUI;\n"
    "                      default --out becomes <runs root>/<label> (_2, _3, ... if taken)\n"
    "  --out DIR           output directory (default <runs root>/<label>[_k], or without a label\n"
    "                      <runs root>/<backend>_n<N>_s<seed>_<timestamp>); <runs root> is\n"
    "                      $FFT_RUNS_DIR or /work/scratch/kurse/kurs00107/$USER/runs\n"
    "  --no-output         write only meta.json\n"
    "  --output-sample K   store only bins 0, K, 2K, ... in output.bin\n"
    "  --peaks k           number of spectral peaks stored in meta.json (default 10)\n"
    "  --timing-csv FILE   append one line with the statistics to FILE\n"
    "  --show              print terminal plots (as 'fftapp show') before the timing summary\n"
    "  --force             ignore the memory check, the backend size limit and existing output dirs\n"
    "  --help\n";

std::string n_label(std::uint64_t n) {
  if (n > 0 && (n & (n - 1)) == 0) {
    unsigned l = 0;
    while ((std::uint64_t{1} << l) < n) ++l;
    return "2^" + std::to_string(l);
  }
  return std::to_string(n);
}

std::string fmt1(double v) {
  char b[64];
  std::snprintf(b, sizeof b, v < 10.0 ? "%.3f" : "%.1f", v);
  return b;
}

std::string human_bytes(double b) {
  const char* u[] = {"B", "KiB", "MiB", "GiB", "TiB"};
  int i = 0;
  while (b >= 1024.0 && i < 4) { b /= 1024.0; ++i; }
  char buf[64];
  std::snprintf(buf, sizeof buf, "%.1f %s", b, u[i]);
  return buf;
}

unsigned max_threads() {
  return static_cast<unsigned>(omp_get_max_threads());
}

RealVec load_input_dir(const std::string& dir, const SignalConfig& cfg, const json& meta) {
  RealVec in = read_real(join_path(dir, kInputFile));
  if (in.size() != cfg.n)
    throw std::runtime_error("input.bin in " + dir + " has " + std::to_string(in.size()) +
                             " samples, meta.json says n=" + std::to_string(cfg.n));
  const std::string want = meta.value("input", json::object()).value("hash", std::string());
  if (!want.empty() && hash_real(in) != want)
    throw std::runtime_error("input.bin in " + dir + " does not match the hash in meta.json");
  return in;
}

std::string default_out_dir(const std::string& backend, const SignalConfig& cfg,
                            const std::string& label) {
  if (!label.empty()) return label_out_dir(runs_root(), label);
  std::string ts = iso_timestamp();
  for (char& c : ts) if (c == ':') c = '-';
  return join_path(runs_root(), backend + "_n" + std::to_string(cfg.n) + "_s" + std::to_string(cfg.seed) +
                                      "_" + ts);
}

// CSV field, quoted if needed (labels are free text).
std::string csv_field(const std::string& v) {
  if (v.find_first_of(",\"") == std::string::npos) return v;
  std::string q = "\"";
  for (char c : v) q += (c == '"') ? std::string("\"\"") : std::string(1, c);
  return q + "\"";
}

void append_csv(const std::string& path, const std::string& label, const std::string& backend,
                const SignalConfig& cfg, const TimingStats& s, unsigned repeat, unsigned warmup) {
  std::error_code ec;
  const bool fresh = !fs::exists(path, ec) || fs::file_size(path, ec) == 0;
  std::ofstream f(path, std::ios::app);
  if (!f) throw std::runtime_error("cannot open timing csv " + path);
  f << std::setprecision(10);
  if (fresh) f << "label,backend,n,seed,threads,repeat,warmup,min_ms,median_ms,mean_ms,max_ms,timestamp\n";
  f << csv_field(label) << ',' << backend << ',' << cfg.n << ',' << cfg.seed << ',' << max_threads() << ',' << repeat
    << ',' << warmup << ',' << s.min_ms << ',' << s.median_ms << ',' << s.mean_ms << ','
    << s.max_ms << ',' << iso_timestamp() << '\n';
}

}  // namespace

int cmd_run(const std::vector<std::string>& argv) {
  const std::set<std::string> flags = {"no-output", "show", "force", "help"};
  std::set<std::string> options = {"backend", "input",  "repeat-run", "out",
                                   "repeat",  "warmup", "output-sample", "peaks",
                                   "timing-csv", "label"};
  for (const char* o : kConfigOptions) options.insert(o);
  Args args(argv, flags, options);
  if (args.flag("help")) { std::cout << kHelp; return kExitOk; }
  if (!args.positionals().empty())
    throw std::runtime_error("unexpected argument '" + args.positionals()[0] + "'");

  const bool force = args.flag("force");
  const bool from_input = args.has("input");
  const bool from_repeat = args.has("repeat-run");
  if (from_input && from_repeat) throw std::runtime_error("--input and --repeat-run are exclusive");
  const bool has_cfg_opt = args.has("config") || args.has("n") || args.has("log2n") || args.has("seed");
  if ((from_input || from_repeat) && has_cfg_opt)
    throw std::runtime_error(std::string("--config/--n/--log2n/--seed cannot be combined with ") +
                             (from_input ? "--input" : "--repeat-run"));

  if (args.flag("no-output") && args.has("output-sample"))
    throw std::runtime_error("--no-output and --output-sample are exclusive");

  // Run options. Defaults; --repeat-run takes them from the old run (below), and explicit
  // command-line options override both.
  std::uint64_t repeat = 1, warmup = 0, stride = 1, npeaks = 10;
  bool no_output = false;
  if (from_repeat) {
    const json old = read_meta(*args.get("repeat-run"));
    const json ot = old.value("timing", json::object()), oo = old.value("output", json::object());
    repeat = ot.value("repeat", repeat);
    warmup = ot.value("warmup", warmup);
    const std::string layout = oo.value("layout", std::string("full"));
    no_output = layout == "none";
    if (layout == "sampled") stride = oo.value("stride", stride);
    if (oo.contains("peaks") && oo["peaks"].is_array() && !oo["peaks"].empty()) npeaks = oo["peaks"].size();
  }
  repeat = args.get_u64("repeat", repeat);
  warmup = args.get_u64("warmup", warmup);
  npeaks = args.get_u64("peaks", npeaks);
  if (args.flag("no-output")) no_output = true, stride = 1;
  if (args.has("output-sample")) no_output = false, stride = args.get_u64("output-sample", 1);
  if (repeat < 1) throw std::runtime_error("--repeat must be >= 1");
  if (stride < 1) throw std::runtime_error("--output-sample must be >= 1");

  // ---- resolve signal config, backend and where the input comes from ----
  SignalConfig cfg;
  std::string backend_name = args.get_or("backend", "");
  bool file_source = false;
  std::string src_dir;   // directory input.bin is read from (file_source)
  json src_meta;         // meta.json of that directory
  std::string expected_hash;  // repeat-run: hash of the original input

  if (from_input) {
    src_dir = *args.get("input");
    src_meta = read_meta(src_dir);
    cfg = config_from_json(src_meta.at("signal"), default_config());
    file_source = true;
  } else if (from_repeat) {
    const std::string dir = *args.get("repeat-run");
    const json old = read_meta(dir);
    cfg = config_from_json(old.at("signal"), default_config());
    if (backend_name.empty()) backend_name = old.value("backend", std::string());
    const json oi = old.value("input", json::object());
    expected_hash = oi.value("hash", std::string());
    if (oi.value("source", std::string("generated")) == "file") {
      src_dir = oi.value("path", std::string());
      if (src_dir.empty()) throw std::runtime_error("meta.json of " + dir + " has source=file but no path");
      src_meta = read_meta(src_dir);
      file_source = true;
    }
  } else {
    cfg = resolve_config(args);
  }
  validate(cfg);
  if (backend_name.empty()) throw std::runtime_error("no backend given (use --backend; see --list-backends)");
  std::unique_ptr<FftBackend> backend = make_backend(backend_name);

  // ---- size / memory checks (before any large allocation) ----
  const std::uint64_t n = cfg.n;
  if (backend->soft_max_n() != 0 && n > backend->soft_max_n() && !force)
    throw std::runtime_error("backend '" + backend_name + "' is limited to N <= " +
                             std::to_string(backend->soft_max_n()) + " (use --force to override)");
  const std::uint64_t avail = available_memory_bytes();
  const double need = static_cast<double>(n) * static_cast<double>(kBytesPerSample);
  if (avail != 0 && need > static_cast<double>(avail) && !force)
    throw std::runtime_error("N=" + n_label(n) + " needs about " + human_bytes(need) +
                             " but only " + human_bytes(static_cast<double>(avail)) +
                             " are available (use --force to override)");

  // The label is not inherited by --repeat-run: a repetition is a new run.
  const std::string label = args.has("label") ? check_label(*args.get("label")) : std::string();
  const std::string out_dir = args.get_or("out", default_out_dir(backend_name, cfg, label));
  {
    std::error_code ec;
    for (const std::string& other : {src_dir, args.get_or("input", ""), args.get_or("repeat-run", "")})
      if (!other.empty() && fs::exists(out_dir, ec) && fs::exists(other, ec) &&
          fs::equivalent(out_dir, other, ec))
        throw std::runtime_error("--out must differ from the input run directory");
  }

  {
    std::error_code ec;
    if (!force && fs::exists(fs::path(out_dir) / kMetaFile, ec))
      throw std::runtime_error("output directory '" + out_dir +
                               "' already contains a run (use --force to overwrite)");
  }

  // ---- obtain input (untimed) ----
  RealVec input;
  if (file_source) {
    input = load_input_dir(src_dir, cfg, src_meta);
  } else {
    generate(cfg, nullptr, input);
  }
  const std::string hash = hash_real(input);
  if (!expected_hash.empty() && hash != expected_hash)
    std::cerr << "warning: input hash " << hash << " differs from the original run's "
              << expected_hash << " (different generator version?)\n";

  // ---- warmup + measurement ----
  using clock = std::chrono::steady_clock;
  ComplexVec work;
  for (std::uint64_t i = 0; i < warmup; ++i) {
    backend->load(input, work);
    backend->forward(work);
  }
  std::vector<double> times;
  times.reserve(static_cast<std::size_t>(repeat));
  for (std::uint64_t i = 0; i < repeat; ++i) {
    backend->load(input, work);  // untimed reset
    const auto t0 = clock::now();
    backend->forward(work);
    const auto t1 = clock::now();
    times.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
  }
  const TimingStats stats = compute_stats(times);

  // ---- output ----
  json meta = base_meta("run");
  meta["signal"] = config_to_json(cfg);
  meta["generator_version"] = kGeneratorVersion;
  meta["input"] = {{"source", file_source ? "file" : "generated"}, {"hash", hash}};
  if (file_source) meta["input"]["path"] = fs::absolute(src_dir).lexically_normal().string();
  meta["backend"] = backend_name;
  meta["threads"] = max_threads();
  if (!label.empty()) meta["label"] = label;

  json files = json::object();
  std::string layout;
  std::uint64_t count = 0;
  // Peaks always come from the full spectrum, which is still in memory here.
  const std::vector<Peak> peaks =
      find_peaks(work, n, cfg.sample_rate, static_cast<std::size_t>(npeaks), 1);
  ensure_dir(out_dir);
  if (no_output) {
    layout = "none";
  } else if (stride == 1) {
    layout = "full";
    count = n;
    write_complex(join_path(out_dir, kOutputFile), work);
    files["output"] = kOutputFile;
  } else {
    layout = "sampled";
    ComplexVec sampled;
    sampled.reserve(static_cast<std::size_t>((n + stride - 1) / stride));
    for (std::uint64_t k = 0; k < n; k += stride) sampled.push_back(work[static_cast<std::size_t>(k)]);
    count = sampled.size();
    write_complex(join_path(out_dir, kOutputFile), sampled);
    files["output"] = kOutputFile;
  }
  meta["files"] = files;
  meta["output"] = {{"layout", layout}, {"stride", layout == "sampled" ? stride : 1},
                    {"count", count}, {"peaks", peaks_to_json(peaks)}};
  meta["timing"] = timing_to_json(stats, static_cast<unsigned>(repeat), static_cast<unsigned>(warmup));
  write_meta(out_dir, meta);

  // ---- report ----
  // Plots first, so the timing summary ends up at the bottom of the output.
  const int show_rc = args.flag("show") ? show_before_report(out_dir) : kExitOk;
  if (!label.empty()) std::cout << "label=" << label << "  ";
  std::cout << "backend=" << backend_name << "  N=" << n_label(n) << "  repeats=" << repeat
            << "  warmup=" << warmup << "\n"
            << "fft time [ms]: min " << fmt1(stats.min_ms) << "  median " << fmt1(stats.median_ms)
            << "  mean " << fmt1(stats.mean_ms) << "  max " << fmt1(stats.max_ms) << "\n"
            << "run directory: " << out_dir << "\n";
  if (args.has("timing-csv"))
    append_csv(*args.get("timing-csv"), label, backend_name, cfg, stats, static_cast<unsigned>(repeat),
               static_cast<unsigned>(warmup));
  return show_rc;
}
