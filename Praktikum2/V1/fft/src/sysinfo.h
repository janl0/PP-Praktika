#pragma once
#include <cstdint>
#include <nlohmann/json.hpp>

// cpu_model, logical_cpus, sockets, numa_nodes, hostname, compiler, flags, build_type,
// openmp (available + OMP_NUM_THREADS / OMP_PROC_BIND / OMP_PLACES)
nlohmann::json system_info();
std::uint64_t available_memory_bytes();  // MemAvailable from /proc/meminfo, 0 if unknown
