#include <exception>
#include <iostream>
#include <string>
#include <vector>

#include "backends/backend.h"
#include "commands.h"
#include "types.h"

static void usage() {
  std::cout <<
      "fftapp " FFTAPP_VERSION " - synthetic 1D FFT test application\n"
      "\n"
      "commands:\n"
      "  generate   generate a dataset and store it (default: $FFT_DATA_DIR or /work/scratch/kurse/kurs00107/$USER/data)\n"
      "  run        run and time an FFT backend, store the result (default: $FFT_RUNS_DIR or /work/scratch/kurse/kurs00107/$USER/runs)\n"
      "  show       plot a run or dataset in the terminal\n"
      "  compare    check whether two runs agree within rounding tolerance\n"
      "             (exit code 0 = equal, 1 = different, 2 = not comparable)\n"
      "\n"
      "  --list-backends   list the available FFT backends\n"
      "  --version         print the version\n"
      "\n"
      "examples:\n"
      "  fftapp run --backend radix2 --log2n 20 --label baseline\n"
      "  fftapp compare runs/baseline runs/other\n"
      "\n"
      "N must be a power of two (--n 1048576, --n 2^20 or --log2n 20).\n"
      "Use 'fftapp <command> --help' for the options of a command.\n";
}

int main(int argc, char** argv) {
  std::vector<std::string> args(argv + 1, argv + argc);
  if (args.empty() || args[0] == "--help" || args[0] == "-h") {
    usage();
    return args.empty() ? kExitError : kExitOk;
  }
  const std::string cmd = args[0];
  std::vector<std::string> rest(args.begin() + 1, args.end());
  try {
    if (cmd == "--list-backends") {
      for (const auto& n : backend_names()) std::cout << n << "\n";
      return kExitOk;
    }
    if (cmd == "--version") { std::cout << FFTAPP_VERSION << "\n"; return kExitOk; }
    if (cmd == "generate") return cmd_generate(rest);
    if (cmd == "run") return cmd_run(rest);
    if (cmd == "show") return cmd_show(rest);
    if (cmd == "compare") return cmd_compare(rest);
    std::cerr << "fftapp: unknown command '" << cmd << "'\n";
    usage();
    return kExitError;
  } catch (const std::exception& e) {
    std::cerr << "fftapp " << cmd << ": error: " << e.what() << "\n";
    return kExitError;
  }
}
