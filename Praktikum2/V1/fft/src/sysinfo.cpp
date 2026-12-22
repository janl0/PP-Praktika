#include "sysinfo.h"

#include <unistd.h>

#include <cctype>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <set>
#include <string>
#include <thread>

namespace {
nlohmann::json env_or_null(const char* name) {
  const char* v = std::getenv(name);
  return v ? nlohmann::json(v) : nlohmann::json(nullptr);
}

std::string trim(const std::string& s) {
  auto b = s.find_first_not_of(" \t");
  auto e = s.find_last_not_of(" \t\r\n");
  return b == std::string::npos ? "" : s.substr(b, e - b + 1);
}
}  // namespace

nlohmann::json system_info() {
  std::string model = "unknown";
  std::set<std::string> sockets;
  {
    std::ifstream in("/proc/cpuinfo");
    std::string line;
    while (std::getline(in, line)) {
      auto colon = line.find(':');
      if (colon == std::string::npos) continue;
      const std::string key = trim(line.substr(0, colon)), val = trim(line.substr(colon + 1));
      if (key == "model name" && model == "unknown") model = val;
      if (key == "physical id") sockets.insert(val);
    }
  }
  int numa = 0;
  std::error_code ec;
  for (const auto& e : std::filesystem::directory_iterator("/sys/devices/system/node", ec)) {
    const std::string n = e.path().filename().string();
    if (n.rfind("node", 0) == 0 && n.size() > 4 && std::isdigit(static_cast<unsigned char>(n[4]))) ++numa;
  }
  char host[256] = {0};
  if (gethostname(host, sizeof host - 1) != 0) host[0] = '\0';

  nlohmann::json omp{{"OMP_NUM_THREADS", env_or_null("OMP_NUM_THREADS")},
                     {"OMP_PROC_BIND", env_or_null("OMP_PROC_BIND")},
                     {"OMP_PLACES", env_or_null("OMP_PLACES")}};
  omp["available"] = true;  // OpenMP is required by the build; kept for the meta format
  return nlohmann::json{{"hostname", host},
                        {"cpu_model", model},
                        {"logical_cpus", std::thread::hardware_concurrency()},
                        {"sockets", sockets.empty() ? 1 : static_cast<int>(sockets.size())},
                        {"numa_nodes", numa == 0 ? 1 : numa},
                        {"compiler", FFTAPP_COMPILER},
                        {"flags", FFTAPP_FLAGS},
                        {"build_type", FFTAPP_BUILD_TYPE},
                        {"openmp", omp}};
}

std::uint64_t available_memory_bytes() {
  std::ifstream in("/proc/meminfo");
  std::string key;
  std::uint64_t kb = 0;
  std::string unit;
  while (in >> key >> kb >> unit)
    if (key == "MemAvailable:") return kb * 1024;
  return 0;
}
