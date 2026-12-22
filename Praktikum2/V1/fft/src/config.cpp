#include "config.h"

#include <cmath>
#include <fstream>
#include <set>
#include <stdexcept>

#include "cli.h"

using nlohmann::json;

const char* const kConfigOptions[4] = {"config", "n", "log2n", "seed"};

bool is_power_of_two(std::uint64_t n) { return n != 0 && (n & (n - 1)) == 0; }

std::uint64_t parse_n(const std::string& s) {
  std::uint64_t n;
  if (auto caret = s.find('^'); caret != std::string::npos) {
    if (s.substr(0, caret) != "2") throw std::runtime_error("N: only powers of two '2^k' are supported, got '" + s + "'");
    const std::uint64_t k = parse_u64(s.substr(caret + 1), "N exponent");
    if (k > 62) throw std::runtime_error("N: exponent too large: " + s);
    n = std::uint64_t{1} << k;
  } else {
    n = parse_u64(s, "N");
  }
  if (!is_power_of_two(n)) throw std::runtime_error("N must be a power of two, got " + s);
  return n;
}

SignalConfig default_config() {
  SignalConfig c;
  Component a; a.type = "sine"; a.amplitude = 1.0; a.frequency = 50.0;
  Component b; b.type = "sine"; b.amplitude = 0.5; b.frequency = 120.0; b.phase = 1.57;
  c.components = {a, b};
  return c;
}

namespace {
void check_keys(const json& j, const std::set<std::string>& allowed, const std::string& where) {
  if (!j.is_object()) throw std::runtime_error(where + ": expected a JSON object");
  for (auto it = j.begin(); it != j.end(); ++it)
    if (!allowed.count(it.key())) throw std::runtime_error(where + ": unknown key '" + it.key() + "'");
}

template <class T>
void read_field(const json& j, const char* key, T& out, const std::string& where) {
  if (!j.contains(key)) return;
  try {
    out = j.at(key).get<T>();
  } catch (const json::exception&) {
    throw std::runtime_error(where + ": invalid value for '" + key + "'");
  }
}

void read_u64(const json& j, const char* key, std::uint64_t& out, const std::string& where) {
  if (!j.contains(key)) return;
  const json& v = j.at(key);
  if (v.is_number_unsigned()) out = v.get<std::uint64_t>();
  else if (v.is_number_integer() && v.get<std::int64_t>() >= 0) out = static_cast<std::uint64_t>(v.get<std::int64_t>());
  else if (v.is_string()) out = parse_u64(v.get<std::string>(), where + "." + key);
  else throw std::runtime_error(where + ": invalid value for '" + key + "'");
}

Component component_from_json(const json& j, const std::string& where) {
  if (!j.is_object() || !j.contains("type") || !j["type"].is_string())
    throw std::runtime_error(where + ": component needs a string 'type'");
  Component k;
  k.type = j["type"].get<std::string>();
  if (k.type == "sine" || k.type == "cosine" || k.type == "square" || k.type == "sawtooth") {
    check_keys(j, {"type", "amplitude", "frequency", "phase"}, where);
    read_field(j, "frequency", k.frequency, where);
    read_field(j, "phase", k.phase, where);
  } else if (k.type == "chirp") {
    check_keys(j, {"type", "amplitude", "f0", "f1", "phase"}, where);
    read_field(j, "f0", k.f0, where);
    read_field(j, "f1", k.f1, where);
    read_field(j, "phase", k.phase, where);
  } else if (k.type == "impulse") {
    check_keys(j, {"type", "amplitude", "position"}, where);
    read_u64(j, "position", k.position, where);
  } else {
    throw std::runtime_error(where + ": unknown component type '" + k.type + "'");
  }
  read_field(j, "amplitude", k.amplitude, where);
  return k;
}
}  // namespace

SignalConfig config_from_json(const json& j, SignalConfig c) {
  const std::string where = "config";
  check_keys(j, {"n", "seed", "sample_rate", "dc_offset", "components", "noise"}, where);
  if (j.contains("n")) {
    const json& v = j["n"];
    if (v.is_string()) c.n = parse_n(v.get<std::string>());
    else { read_u64(j, "n", c.n, where); }
  }
  read_u64(j, "seed", c.seed, where);
  read_field(j, "sample_rate", c.sample_rate, where);
  read_field(j, "dc_offset", c.dc_offset, where);
  if (j.contains("components")) {
    if (!j["components"].is_array()) throw std::runtime_error("config: 'components' must be an array");
    c.components.clear();
    for (std::size_t i = 0; i < j["components"].size(); ++i)
      c.components.push_back(component_from_json(j["components"][i], "config.components[" + std::to_string(i) + "]"));
  }
  if (j.contains("noise")) {
    check_keys(j["noise"], {"type", "sigma"}, "config.noise");
    read_field(j["noise"], "type", c.noise.type, "config.noise");
    read_field(j["noise"], "sigma", c.noise.sigma, "config.noise");
  }
  return c;
}

json config_to_json(const SignalConfig& c) {
  json comps = json::array();
  for (const Component& k : c.components) {
    json o{{"type", k.type}, {"amplitude", k.amplitude}};
    if (k.type == "chirp") { o["f0"] = k.f0; o["f1"] = k.f1; o["phase"] = k.phase; }
    else if (k.type == "impulse") { o["position"] = k.position; }
    else { o["frequency"] = k.frequency; o["phase"] = k.phase; }
    comps.push_back(o);
  }
  return json{{"n", c.n}, {"seed", c.seed}, {"sample_rate", c.sample_rate},
              {"dc_offset", c.dc_offset}, {"components", comps},
              {"noise", {{"type", c.noise.type}, {"sigma", c.noise.sigma}}}};
}

void validate(const SignalConfig& c) {
  if (!is_power_of_two(c.n)) throw std::runtime_error("config: n must be a power of two, got " + std::to_string(c.n));
  if (!(c.sample_rate > 0) || !std::isfinite(c.sample_rate)) throw std::runtime_error("config: sample_rate must be > 0");
  if (!std::isfinite(c.dc_offset)) throw std::runtime_error("config: dc_offset must be finite");
  if (c.noise.type != "gaussian" && c.noise.type != "uniform" && c.noise.type != "none")
    throw std::runtime_error("config: unknown noise type '" + c.noise.type + "'");
  if (!(c.noise.sigma >= 0) || !std::isfinite(c.noise.sigma)) throw std::runtime_error("config: noise sigma must be >= 0");
  for (const Component& k : c.components) {
    if (!std::isfinite(k.amplitude) || !std::isfinite(k.frequency) || !std::isfinite(k.phase) ||
        !std::isfinite(k.f0) || !std::isfinite(k.f1))
      throw std::runtime_error("config: component values must be finite");
    if (k.type == "impulse" && k.position >= c.n)
      throw std::runtime_error("config: impulse position " + std::to_string(k.position) + " >= n");
  }
}

SignalConfig load_config_file(const std::string& path, SignalConfig base) {
  std::ifstream in(path);
  if (!in) throw std::runtime_error("cannot open config file '" + path + "'");
  json j;
  try {
    in >> j;
  } catch (const json::exception& e) {
    throw std::runtime_error("config file '" + path + "': " + e.what());
  }
  return config_from_json(j, base);
}

SignalConfig resolve_config(const Args& args) {
  SignalConfig c = default_config();
  if (auto f = args.get("config")) c = load_config_file(*f, c);
  if (args.has("n") && args.has("log2n")) throw std::runtime_error("use either --n or --log2n, not both");
  if (auto n = args.get("n")) c.n = parse_n(*n);
  if (auto l = args.get("log2n")) c.n = parse_n("2^" + *l);
  if (auto s = args.get("seed")) c.seed = parse_u64(*s, "--seed");
  validate(c);
  return c;
}
