#include "backends/backend.h"

#include <stdexcept>

void FftBackend::load(const RealVec& input, ComplexVec& work) {
  work.resize(input.size());
  for (std::size_t i = 0; i < input.size(); ++i) work[i] = Complex(input[i], 0.0);
}

std::map<std::string, BackendFactory>& backend_registry() {
  static std::map<std::string, BackendFactory> registry;
  return registry;
}

BackendRegistrar::BackendRegistrar(const std::string& name, BackendFactory f) {
  backend_registry()[name] = std::move(f);
}

std::unique_ptr<FftBackend> make_backend(const std::string& name) {
  auto& r = backend_registry();
  auto it = r.find(name);
  if (it == r.end()) {
    std::string known;
    for (const auto& [n, _] : r) known += (known.empty() ? "" : ", ") + n;
    throw std::runtime_error("unknown backend '" + name + "' (available: " + known + ")");
  }
  return it->second();
}

std::vector<std::string> backend_names() {
  std::vector<std::string> v;
  for (const auto& [n, _] : backend_registry()) v.push_back(n);
  return v;
}
