#pragma once
// Signal configuration. Precedence: built-in defaults < JSON config file < CLI args.
#include <cstdint>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

class Args;

struct Component {
  std::string type = "sine";  // sine | cosine | square | sawtooth | chirp | impulse
  double amplitude = 1.0;
  double frequency = 0.0;     // Hz   (sine, cosine, square, sawtooth)
  double phase = 0.0;         // rad  (all periodic types and chirp)
  double f0 = 0.0, f1 = 0.0;  // Hz   (chirp: linear sweep f0 -> f1 over the whole signal)
  std::uint64_t position = 0; // sample index (impulse)
};

struct Noise {
  std::string type = "gaussian";  // gaussian | uniform | none
  double sigma = 0.3;             // standard deviation (uniform: half-width = sigma*sqrt(3))
};

struct SignalConfig {
  std::uint64_t n = 4096;  // number of samples, power of two
  std::uint64_t seed = 42;
  double sample_rate = 1000.0;  // Hz
  double dc_offset = 0.0;
  std::vector<Component> components;
  Noise noise;
};

SignalConfig default_config();  // two sines + gaussian noise

// Overlays the keys present in `j` onto `base`. Unknown keys / wrongly typed values throw.
// Does NOT call validate() (later overrides may still change n); callers validate the final config.
SignalConfig config_from_json(const nlohmann::json& j, SignalConfig base);
nlohmann::json config_to_json(const SignalConfig& c);
SignalConfig load_config_file(const std::string& path, SignalConfig base);
void validate(const SignalConfig& c);  // throws std::runtime_error

// Parses "16777216" or "2^24"; must be a power of two >= 1.
std::uint64_t parse_n(const std::string& s);
bool is_power_of_two(std::uint64_t n);

// CLI options recognized by resolve_config: --config, --n, --log2n, --seed
extern const char* const kConfigOptions[4];
// defaults < --config file < --n/--log2n/--seed
SignalConfig resolve_config(const Args& args);
