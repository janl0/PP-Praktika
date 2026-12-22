#include "cli.h"

#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <stdexcept>

Args::Args(const std::vector<std::string>& argv, const std::set<std::string>& flags,
           const std::set<std::string>& options) {
  for (std::size_t i = 0; i < argv.size(); ++i) {
    const std::string& a = argv[i];
    if (a.size() > 2 && a.compare(0, 2, "--") == 0) {
      std::string name = a.substr(2), value;
      bool inline_value = false;
      if (auto eq = name.find('='); eq != std::string::npos) {
        value = name.substr(eq + 1);
        name = name.substr(0, eq);
        inline_value = true;
      }
      if (flags.count(name)) {
        if (inline_value) throw std::runtime_error("flag --" + name + " takes no value");
        flags_.insert(name);
      } else if (options.count(name)) {
        if (!inline_value) {
          if (i + 1 >= argv.size()) throw std::runtime_error("option --" + name + " needs a value");
          value = argv[++i];
        }
        if (opts_.count(name)) throw std::runtime_error("option --" + name + " given twice");
        opts_[name] = value;
      } else {
        throw std::runtime_error("unknown option --" + name);
      }
    } else {
      pos_.push_back(a);
    }
  }
}

std::optional<std::string> Args::get(const std::string& name) const {
  auto it = opts_.find(name);
  if (it == opts_.end()) return std::nullopt;
  return it->second;
}

std::string Args::get_or(const std::string& name, const std::string& def) const {
  auto v = get(name);
  return v ? *v : def;
}

std::uint64_t Args::get_u64(const std::string& name, std::uint64_t def) const {
  auto v = get(name);
  return v ? parse_u64(*v, "--" + name) : def;
}

double Args::get_double(const std::string& name, double def) const {
  auto v = get(name);
  return v ? parse_double(*v, "--" + name) : def;
}

std::uint64_t parse_u64(const std::string& s, const std::string& what) {
  if (s.empty() || !std::isdigit(static_cast<unsigned char>(s[0])))
    throw std::runtime_error(what + ": expected a non-negative integer, got '" + s + "'");
  errno = 0;
  char* end = nullptr;
  unsigned long long v = std::strtoull(s.c_str(), &end, 10);
  if (errno == ERANGE || end == s.c_str() || *end != '\0')
    throw std::runtime_error(what + ": expected a non-negative integer, got '" + s + "'");
  return v;
}

double parse_double(const std::string& s, const std::string& what) {
  errno = 0;
  char* end = nullptr;
  double v = std::strtod(s.c_str(), &end);
  if (s.empty() || errno == ERANGE || end == s.c_str() || *end != '\0' || !std::isfinite(v))
    throw std::runtime_error(what + ": expected a finite number, got '" + s + "'");
  return v;
}
