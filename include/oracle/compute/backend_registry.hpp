#pragma once

// Hardware backend discovery and capability-tier classification.
//
// Milestone 1 provides a pure C++20 portable implementation that probes CPU
// cores and host RAM via PressureMonitor, honors --device / --cpu-only /
// --max-vram overrides, and validates trusted absolute plugin directories so
// runtime plugin loading (ggml GGML_BACKEND_DL in Milestone 2) can never be
// hijacked via relative paths or parent-directory traversal.

#include "oracle/types.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace oracle::compute {

enum class BackendKind { Cpu, Accelerate, Metal, Cuda, Vulkan, Hip, Sycl };

const char* backend_kind_name(BackendKind k);

enum class NodeCapabilityTier { LargeShard, SmallExecutor };

const char* capability_tier_name(NodeCapabilityTier t);

struct DeviceCapability {
  std::string id;
  std::string name;
  BackendKind backend{BackendKind::Cpu};
  uint64_t total_memory_bytes{0};
  uint64_t free_memory_bytes{0};
  bool is_gpu{false};
  bool available{true};
};

struct DeviceConfig {
  std::string device_filter;
  bool cpu_only{false};
  uint64_t max_vram_bytes{0};
  std::string trusted_plugin_dir;
  uint64_t large_shard_min_ram_bytes{8ull << 30};
};

class BackendRegistry {
 public:
  // Anti-hijacking guard for runtime backend plugin directories.
  // Empty is allowed when no external plugins are requested; non-empty paths
  // must be absolute and contain no "." or ".." path traversal components.
  static Status validate_plugin_dir(const std::string& dir);

  // Probes CPU cores, host RAM (via PressureMonitor), and optional GPU VRAM,
  // applies config overrides, and classifies NodeCapabilityTier.
  Status discover(const DeviceConfig& cfg, uint64_t detected_vram_bytes = 0);

  [[nodiscard]] const std::vector<DeviceCapability>& devices() const noexcept { return devices_; }
  [[nodiscard]] NodeCapabilityTier tier() const noexcept { return tier_; }
  [[nodiscard]] const DeviceConfig& config() const noexcept { return cfg_; }
  [[nodiscard]] uint32_t cpu_cores() const noexcept { return cpu_cores_; }
  [[nodiscard]] uint64_t host_total_ram_bytes() const noexcept { return host_total_ram_bytes_; }
  [[nodiscard]] uint64_t host_free_ram_bytes() const noexcept { return host_free_ram_bytes_; }
  [[nodiscard]] std::string to_json() const;

 private:
  DeviceConfig cfg_{};
  std::vector<DeviceCapability> devices_;
  NodeCapabilityTier tier_{NodeCapabilityTier::SmallExecutor};
  uint32_t cpu_cores_{1};
  uint64_t host_total_ram_bytes_{0};
  uint64_t host_free_ram_bytes_{0};
};

}  // namespace oracle::compute
