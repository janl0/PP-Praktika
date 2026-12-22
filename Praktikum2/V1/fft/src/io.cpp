#include "io.h"
#include <cstdlib>
#include <pwd.h>
#include <unistd.h>

#include <cctype>
#include <cerrno>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <stdexcept>

#include "rng.h"
#include "sysinfo.h"

namespace fs = std::filesystem;

#if !defined(__BYTE_ORDER__) || __BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__
#error "fftapp's binary format is little-endian; big-endian hosts are not supported"
#endif

namespace {
constexpr std::size_t kChunkBytes = std::size_t{64} << 20;  // 64 MiB per fread/fwrite

std::FILE* open_or_throw(const std::string& path, const char* mode) {
  std::FILE* f = std::fopen(path.c_str(), mode);
  if (!f) throw std::runtime_error("cannot open '" + path + "': " + std::strerror(errno));
  return f;
}

void write_bytes(const std::string& path, const void* data, std::uint64_t bytes) {
  std::FILE* f = open_or_throw(path, "wb");
  const char* p = static_cast<const char*>(data);
  while (bytes > 0) {
    const std::size_t chunk = bytes < kChunkBytes ? static_cast<std::size_t>(bytes) : kChunkBytes;
    if (std::fwrite(p, 1, chunk, f) != chunk) {
      std::fclose(f);
      throw std::runtime_error("write error on '" + path + "'");
    }
    p += chunk;
    bytes -= chunk;
  }
  if (std::fclose(f) != 0) throw std::runtime_error("write error on '" + path + "'");
}

void read_bytes(const std::string& path, void* data, std::uint64_t bytes) {
  std::FILE* f = open_or_throw(path, "rb");
  char* p = static_cast<char*>(data);
  while (bytes > 0) {
    const std::size_t chunk = bytes < kChunkBytes ? static_cast<std::size_t>(bytes) : kChunkBytes;
    if (std::fread(p, 1, chunk, f) != chunk) {
      std::fclose(f);
      throw std::runtime_error("read error / unexpected end of '" + path + "'");
    }
    p += chunk;
    bytes -= chunk;
  }
  std::fclose(f);
}
}  // namespace

void ensure_dir(const std::string& dir) {
  std::error_code ec;
  fs::create_directories(dir, ec);
  if (ec) throw std::runtime_error("cannot create directory '" + dir + "': " + ec.message());
}

std::string join_path(const std::string& dir, const std::string& file) {
  return (fs::path(dir) / file).string();
}

std::uint64_t file_size(const std::string& path) {
  std::error_code ec;
  auto s = fs::file_size(path, ec);
  if (ec) throw std::runtime_error("cannot stat '" + path + "': " + ec.message());
  return s;
}

void write_real(const std::string& path, const RealVec& v) {
  write_bytes(path, v.data(), v.size() * sizeof(double));
}

RealVec read_real(const std::string& path) {
  const std::uint64_t bytes = file_size(path);
  if (bytes % sizeof(double) != 0) throw std::runtime_error("'" + path + "': size is not a multiple of 8 bytes");
  RealVec v(bytes / sizeof(double));
  read_bytes(path, v.data(), bytes);
  return v;
}

void write_complex(const std::string& path, const ComplexVec& v) {
  static_assert(sizeof(Complex) == 2 * sizeof(double), "std::complex<double> layout");
  write_bytes(path, v.data(), v.size() * sizeof(Complex));
}

ComplexVec read_complex(const std::string& path) {
  const std::uint64_t bytes = file_size(path);
  if (bytes % sizeof(Complex) != 0) throw std::runtime_error("'" + path + "': size is not a multiple of 16 bytes");
  ComplexVec v(bytes / sizeof(Complex));
  read_bytes(path, v.data(), bytes);
  return v;
}

ComplexFileReader::ComplexFileReader(const std::string& path) {
  const std::uint64_t bytes = file_size(path);
  if (bytes % sizeof(Complex) != 0) throw std::runtime_error("'" + path + "': size is not a multiple of 16 bytes");
  count_ = bytes / sizeof(Complex);
  f_ = open_or_throw(path, "rb");
}

ComplexFileReader::~ComplexFileReader() {
  if (f_) std::fclose(f_);
}

std::size_t ComplexFileReader::read(ComplexVec& buf, std::size_t max_count) {
  buf.resize(max_count);
  const std::size_t got = std::fread(buf.data(), sizeof(Complex), max_count, f_);
  if (got < max_count && std::ferror(f_)) throw std::runtime_error("read error");
  buf.resize(got);
  return got;
}

nlohmann::json read_meta(const std::string& dir) {
  const std::string path = join_path(dir, kMetaFile);
  std::ifstream in(path);
  if (!in) throw std::runtime_error("cannot open '" + path + "' (not a run directory?)");
  nlohmann::json j;
  try {
    in >> j;
  } catch (const nlohmann::json::exception& e) {
    throw std::runtime_error("'" + path + "': " + e.what());
  }
  if (!j.is_object() || j.value("format_version", 0) != kFormatVersion)
    throw std::runtime_error("'" + path + "': unsupported or missing format_version");
  return j;
}

void write_meta(const std::string& dir, const nlohmann::json& meta) {
  ensure_dir(dir);
  const std::string path = join_path(dir, kMetaFile);
  std::ofstream out(path);
  if (!out) throw std::runtime_error("cannot write '" + path + "'");
  out << meta.dump(2) << "\n";
  if (!out) throw std::runtime_error("write error on '" + path + "'");
}

std::string hash_real(const RealVec& v) {
  // Four independent lanes (for speed), combined at the end. Changing this changes all
  // stored hashes: bump kGeneratorVersion/kFormatVersion if you ever do.
  std::uint64_t h[4] = {splitmix64(v.size()), splitmix64(v.size() + 1), splitmix64(v.size() + 2),
                        splitmix64(v.size() + 3)};
  const std::size_t n = v.size();
  std::size_t i = 0;
  auto bits = [&](std::size_t k) {
    std::uint64_t w;
    std::memcpy(&w, &v[k], sizeof w);
    return w;
  };
  for (; i + 4 <= n; i += 4)
    for (int l = 0; l < 4; ++l) h[l] = splitmix64(h[l] ^ bits(i + l));
  for (; i < n; ++i) h[0] = splitmix64(h[0] ^ bits(i));
  std::uint64_t r = h[0];
  for (int l = 1; l < 4; ++l) r = splitmix64(r ^ h[l]);
  char buf[19];
  std::snprintf(buf, sizeof buf, "0x%016llx", static_cast<unsigned long long>(r));
  return buf;
}

std::string check_label(const std::string& label) {
  if (label.empty() || label.size() > 100) throw std::runtime_error("--label must have 1 to 100 characters");
  for (unsigned char c : label)
    if (c < 0x20 || c == 0x7f) throw std::runtime_error("--label must not contain control characters");
  return label;
}

std::string label_to_dirname(const std::string& label) {
  std::string d = label;
  for (char& c : d)
    if (!(std::isalnum(static_cast<unsigned char>(c)) || c == '.' || c == '_' || c == '-')) c = '_';
  if (d == "." || d == "..") d = "_";
  return d;
}

std::string next_free_dir(const std::string& base) {
  std::error_code ec;
  if (!fs::exists(base, ec)) return base;
  for (std::uint64_t k = 2;; ++k) {
    const std::string cand = base + "_" + std::to_string(k);
    if (!fs::exists(cand, ec)) return cand;
  }
}

std::string default_root(const char* env_var, const char* dir_name) {
  if (const char* v = std::getenv(env_var); v && *v) return v;
  std::string user;
  if (const char* u = std::getenv("USER"); u && *u) user = u;
  else if (const passwd* pw = getpwuid(getuid())) user = pw->pw_name;
  else user = "unknown";
  return std::string("/work/scratch/kurse/kurs00107/") + user + "/" + dir_name;
}

std::string label_out_dir(const std::string& root, const std::string& label) {
  return next_free_dir(join_path(root, label_to_dirname(label)));
}

std::string iso_timestamp() {
  std::time_t t = std::time(nullptr);
  std::tm tm{};
  localtime_r(&t, &tm);
  char buf[32];
  std::strftime(buf, sizeof buf, "%Y-%m-%dT%H:%M:%S", &tm);
  return buf;
}

nlohmann::json base_meta(const std::string& command) {
  return nlohmann::json{{"format_version", kFormatVersion},
                        {"program_version", FFTAPP_VERSION},
                        {"command", command},
                        {"timestamp", iso_timestamp()},
                        {"system", system_info()}};
}
