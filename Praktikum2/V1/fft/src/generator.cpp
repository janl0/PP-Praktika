#include "generator.h"

#include <cmath>

#include "rng.h"

namespace {
constexpr double kTwoPi = 6.283185307179586476925286766559;

// Phase in cycles, reduced to [0,1) before scaling by 2*pi, keeps the trig argument small
// (and accurate) even for very large sample indices.
double cycles(double f, double t, double phase) {
  double c = f * t + phase / kTwoPi;
  return c - std::floor(c);
}
}  // namespace

double clean_sample(const SignalConfig& c, std::uint64_t i) {
  const double t = static_cast<double>(i) / c.sample_rate;
  double v = c.dc_offset;
  for (const Component& k : c.components) {
    if (k.type == "sine") {
      v += k.amplitude * std::sin(kTwoPi * cycles(k.frequency, t, k.phase));
    } else if (k.type == "cosine") {
      v += k.amplitude * std::cos(kTwoPi * cycles(k.frequency, t, k.phase));
    } else if (k.type == "square") {
      v += cycles(k.frequency, t, k.phase) < 0.5 ? k.amplitude : -k.amplitude;
    } else if (k.type == "sawtooth") {
      // Rising ramp from -A to +A once per period.
      v += k.amplitude * (2.0 * cycles(k.frequency, t, k.phase) - 1.0);
    } else if (k.type == "chirp") {
      // Linear sweep f0 -> f1 over duration T = N / fs: phase = 2pi (f0 t + (f1-f0) t^2 / (2T)).
      const double T = static_cast<double>(c.n) / c.sample_rate;
      double cyc = k.f0 * t + (k.f1 - k.f0) * t * t / (2.0 * T) + k.phase / kTwoPi;
      cyc -= std::floor(cyc);
      v += k.amplitude * std::sin(kTwoPi * cyc);
    } else if (k.type == "impulse") {
      if (i == k.position) v += k.amplitude;
    }
  }
  return v;
}

double noise_sample(const SignalConfig& c, std::uint64_t i) {
  if (c.noise.type == "gaussian") return c.noise.sigma * rng_gaussian(c.seed, i);
  if (c.noise.type == "uniform")
    return c.noise.sigma * std::sqrt(3.0) * (2.0 * rng_uniform01(c.seed, i, 2) - 1.0);
  return 0.0;
}

void generate(const SignalConfig& c, RealVec* clean, RealVec& noisy) {
  noisy.resize(c.n);
  if (clean) clean->resize(c.n);
  // Every sample depends only on (config, i): this loop can be parallelized freely.
  for (std::uint64_t i = 0; i < c.n; ++i) {
    const double s = clean_sample(c, i);
    if (clean) (*clean)[i] = s;
    noisy[i] = s + noise_sample(c, i);
  }
}
