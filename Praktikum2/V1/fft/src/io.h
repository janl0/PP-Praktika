#pragma once
// Run directory format (see PLAN.md §6):
//   meta.json, clean.bin (float64 LE), input.bin (float64 LE),
//   output.bin (complex128 LE, interleaved re/im)
#include <cstdint>
#include <cstdio>
#include <string>

#include <nlohmann/json.hpp>

#include "types.h"

constexpr int kFormatVersion = 1;
inline const char* kMetaFile = "meta.json";
inline const char* kCleanFile = "clean.bin";
inline const char* kInputFile = "input.bin";
inline const char* kOutputFile = "output.bin";

void ensure_dir(const std::string& dir);
std::string join_path(const std::string& dir, const std::string& file);

void write_real(const std::string& path, const RealVec& v);
RealVec read_real(const std::string& path);  // throws if size is not a multiple of 8
void write_complex(const std::string& path, const ComplexVec& v);
ComplexVec read_complex(const std::string& path);
std::uint64_t file_size(const std::string& path);

// Sequential chunked reader for large complex128 files.
class ComplexFileReader {
 public:
  explicit ComplexFileReader(const std::string& path);
  ~ComplexFileReader();
  ComplexFileReader(const ComplexFileReader&) = delete;
  ComplexFileReader& operator=(const ComplexFileReader&) = delete;
  std::uint64_t size() const { return count_; }  // number of complex values
  // Reads up to max_count values into buf (resized); returns count read (0 at EOF).
  std::size_t read(ComplexVec& buf, std::size_t max_count);
 private:
  std::FILE* f_ = nullptr;
  std::uint64_t count_ = 0;
};

nlohmann::json read_meta(const std::string& dir);
void write_meta(const std::string& dir, const nlohmann::json& meta);

// 64-bit content hash of a float64 array ("0x" + 16 hex digits). Independent of
// machine and threading; defined over the raw IEEE bit patterns.
std::string hash_real(const RealVec& v);

std::string iso_timestamp();  // local time, e.g. 2026-12-10T11:30:00

// Run labels (--label): free text, 1..100 printable characters, no control characters.
// Throws std::runtime_error otherwise; returns the label unchanged.
std::string check_label(const std::string& label);
// Directory-name form of a label: characters other than [A-Za-z0-9._-] become '_'.
std::string label_to_dirname(const std::string& label);
// `base` if no such path exists, else the first free `base_2`, `base_3`, ...
std::string next_free_dir(const std::string& base);
// Default directory for a labeled run or dataset: next_free_dir(root + "/" + label_to_dirname(label)).
std::string label_out_dir(const std::string& root, const std::string& label);

// Default roots: FFT results (`run`) and generated input datasets (`generate`).
// Default: /work/scratch/kurse/kurs00107/<user>/{runs,data}; override with FFT_RUNS_DIR / FFT_DATA_DIR.
std::string default_root(const char* env_var, const char* dir_name);
inline std::string runs_root() { return default_root("FFT_RUNS_DIR", "runs"); }
inline std::string data_root() { return default_root("FFT_DATA_DIR", "data"); }

// Common skeleton of meta.json:
//   format_version, program_version, command, timestamp, system
nlohmann::json base_meta(const std::string& command);
