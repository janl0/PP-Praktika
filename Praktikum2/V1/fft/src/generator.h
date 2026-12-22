#pragma once
#include "config.h"
#include "types.h"

// Bump whenever generated values change for the same config.
constexpr int kGeneratorVersion = 1;

double clean_sample(const SignalConfig& c, std::uint64_t i);
double noise_sample(const SignalConfig& c, std::uint64_t i);

// noisy = clean + noise. `clean` may be nullptr. Resizes the outputs to c.n.
void generate(const SignalConfig& c, RealVec* clean, RealVec& noisy);
