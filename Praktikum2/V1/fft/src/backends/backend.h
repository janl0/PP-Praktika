#pragma once
#include <functional>
#include <map>
#include <memory>
#include <string>

#include "types.h"

class FftBackend {
 public:
  virtual ~FftBackend() = default;
  virtual std::string name() const = 0;

  virtual void load(const RealVec& input, ComplexVec& work);

  virtual void forward(ComplexVec& work) = 0;

  virtual std::uint64_t soft_max_n() const { return 0; }
};

using BackendFactory = std::function<std::unique_ptr<FftBackend>()>;
std::map<std::string, BackendFactory>& backend_registry();
std::unique_ptr<FftBackend> make_backend(const std::string& name);
std::vector<std::string> backend_names();

struct BackendRegistrar {
  BackendRegistrar(const std::string& name, BackendFactory f);
};
#define REGISTER_FFT_BACKEND(cls, name)                                     \
  static const BackendRegistrar _fft_backend_registrar_##cls{               \
      name, [] { return std::unique_ptr<FftBackend>(std::make_unique<cls>()); }}
