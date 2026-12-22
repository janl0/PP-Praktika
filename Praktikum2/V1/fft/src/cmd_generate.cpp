#include <filesystem>
#include <iostream>
#include <stdexcept>

#include "cli.h"
#include "commands.h"
#include "config.h"
#include "generator.h"
#include "io.h"
#include "sysinfo.h"
#include "types.h"

static const char* kHelp =
    "usage: fftapp generate [--config FILE] [--n N | --log2n L] [--seed S] [--label T] [--out DIR]\n"
    "                       [--show] [--force]\n\n"
    "Generates the clean and the noisy (= FFT input) signal and writes a run directory\n"
    "(meta.json, clean.bin, input.bin). Parameter precedence: built-in defaults <\n"
    "--config file < --n/--log2n/--seed. N must be a power of two, e.g. 4096 or 2^12.\n\n"
    "  --label T   name for this dataset, stored in meta.json (default --out: <data root>/<label>, _2, _3, ...)\n"
    "  --out DIR   output directory (default: <data root>/<label>[_k] or <data root>/gen_n<N>_s<seed>_<timestamp>;\n"
    "              <data root> is $FFT_DATA_DIR or /work/scratch/kurse/kurs00107/$USER/data)\n"
    "  --show      plot the data in the terminal before the summary line\n"
    "  --force     overwrite an existing run directory / skip the memory check\n";

int cmd_generate(const std::vector<std::string>& argv) {
  Args args(argv, {"help", "show", "force"}, {"config", "n", "log2n", "seed", "out", "label"});
  if (args.flag("help")) { std::cout << kHelp; return kExitOk; }
  if (!args.positionals().empty()) throw std::runtime_error("unexpected argument '" + args.positionals()[0] + "'");

  const SignalConfig cfg = resolve_config(args);
  std::string ts = iso_timestamp();
  for (char& ch : ts) if (ch == ':') ch = '-';
  const std::string label = args.has("label") ? check_label(*args.get("label")) : std::string();
  const std::string out = args.get_or(
      "out", !label.empty() ? label_out_dir(data_root(), label)
                            : join_path(data_root(), "gen_n" + std::to_string(cfg.n) + "_s" +
                                                       std::to_string(cfg.seed) + "_" + ts));

  if (!args.flag("force")) {
    if (std::filesystem::exists(join_path(out, kMetaFile)))
      throw std::runtime_error("'" + out + "' already contains a run (use --force to overwrite)");
    // In double: n * 16 overflows uint64 for n >= 2^60.
    const double need = static_cast<double>(cfg.n) * 2 * sizeof(double);
    const std::uint64_t avail = available_memory_bytes();
    if (avail != 0 && need > static_cast<double>(avail))
      throw std::runtime_error("generating N=" + std::to_string(cfg.n) + " needs ~" +
                               std::to_string(static_cast<unsigned long long>(need / 1048576.0)) + " MiB, only " +
                               std::to_string(avail >> 20) + " MiB available (use --force)");
  }

  RealVec clean, noisy;
  generate(cfg, &clean, noisy);

  ensure_dir(out);
  write_real(join_path(out, kCleanFile), clean);
  write_real(join_path(out, kInputFile), noisy);

  nlohmann::json meta = base_meta("generate");
  if (!label.empty()) meta["label"] = label;
  meta["signal"] = config_to_json(cfg);
  meta["generator_version"] = kGeneratorVersion;
  meta["input"] = {{"source", "generated"}, {"hash", hash_real(noisy)}};
  meta["files"] = {{"clean", kCleanFile}, {"input", kInputFile}};
  write_meta(out, meta);

  // Plots first, so the summary line ends up at the bottom of the output.
  const int show_rc = args.flag("show") ? show_before_report(out) : kExitOk;
  std::cout << "generated N=" << cfg.n << " seed=" << cfg.seed << " -> " << out
            << "  (input hash " << meta["input"]["hash"].get<std::string>() << ")\n";
  return show_rc;
}
