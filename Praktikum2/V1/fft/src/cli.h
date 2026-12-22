#pragma once
// Minimal command-line parser.
//   --key value | --key=value  -> option
//   --flag                     -> flag (only if the name is listed in `flags`)
//   anything else              -> positional
#include <cstdint>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <vector>

class Args {
 public:
  Args(const std::vector<std::string>& argv, const std::set<std::string>& flags,
       const std::set<std::string>& options);  // throws std::runtime_error on unknown/malformed

  bool flag(const std::string& name) const { return flags_.count(name) > 0; }
  bool has(const std::string& name) const { return opts_.count(name) > 0; }
  std::optional<std::string> get(const std::string& name) const;
  std::string get_or(const std::string& name, const std::string& def) const;
  std::uint64_t get_u64(const std::string& name, std::uint64_t def) const;
  double get_double(const std::string& name, double def) const;
  const std::vector<std::string>& positionals() const { return pos_; }

 private:
  std::set<std::string> flags_;
  std::map<std::string, std::string> opts_;
  std::vector<std::string> pos_;
};

std::uint64_t parse_u64(const std::string& s, const std::string& what);
double parse_double(const std::string& s, const std::string& what);
