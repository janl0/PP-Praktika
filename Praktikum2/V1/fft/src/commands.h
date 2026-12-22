#pragma once
#include <string>
#include <vector>

// Each command receives the arguments after the command name and returns an exit code
// (see types.h). Commands may throw; main() reports the error and returns kExitError.
int cmd_generate(const std::vector<std::string>& args);  // src/cmd_generate.cpp
int cmd_run(const std::vector<std::string>& args);       // src/cmd_run.cpp
int cmd_show(const std::vector<std::string>& args);      // src/cmd_show.cpp
int cmd_compare(const std::vector<std::string>& args);   // src/cmd_compare.cpp

// For --show of generate/run: plots the run directory like 'fftapp show' so that the caller can
// print its summary afterwards. Errors are reported on stderr instead of thrown; returns the
// exit code of show (kExitError on failure).
int show_before_report(const std::string& dir);  // src/cmd_show.cpp
