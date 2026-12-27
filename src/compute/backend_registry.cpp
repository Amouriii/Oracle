#include "oracle/compute/backend_registry.hpp"

#include "oracle/shard/memory_shard_manager.hpp"
#include "oracle/util/json.hpp"

#include <algorithm>
#include <cctype>
#include <sstream>
#include <string_view>
#include <thread>

namespace oracle::compute {
namespace {

std::string to_lower(std::string_view sv) {
  std::string out;
  out.reserve(sv.size());
  for (unsigned char c : sv) {
    out.push_back(static_cast<char>(std::tolower(c)));
  }
  return out;
}

bool contains_case_insensitive(std::string_view haystack, std::string_view needle) {
  if (needle.empty()) {
    return true;
  }
  const std::string h = to_lower(haystack);
  const std::string n = to_lower(needle);
  return h.find(n) != std::string::npos;
}

bool matches_filter(const DeviceCapability& dev, std::string_view filter) {
  if (filter.empty()) {
    return true;
  }
  return contains_case_insensitive(dev.id, filter) ||
         contains_case_insensitive(dev.name, filter) ||
         contains_case_insensitive(backend_kind_name(dev.backend), filter);
}

}  // namespace

const char* backend_kind_name(BackendKind k) {
  switch (k) {
    case BackendKind::Cpu:
      return "cpu";
    case BackendKind::Accelerate:
      return "accelerate";
    case BackendKind::Metal:
      return "metal";
    case BackendKind::Cuda:
      return "cuda";
    case BackendKind::Vulkan:
      return "vulkan";
    case BackendKind::Hip:
      return "hip";
    case BackendKind::Sycl:
      return "sycl";
  }
  return "unknown";
}

const char* capability_tier_name(NodeCapabilityTier t) {
  switch (t) {
    case NodeCapabilityTier::LargeShard:
      return "large_shard";
    case NodeCapabilityTier::SmallExecutor:
      return "small_executor";
  }
  return "unknown";
}

Status BackendRegistry::validate_plugin_dir(const std::string& dir) {
  if (dir.empty()) {
    return Status::OK();
  }
  if (dir.find('\0') != std::string::npos) {
    return Status::fail(Errc::invalid_argument, "trusted_plugin_dir contains NUL byte");
  }
  if (dir == "." || dir == "..") {
    return Status::fail(Errc::invalid_argument, "trusted_plugin_dir cannot be '.' or '..'");
  }
  if (dir[0] != '/') {
    return Status::fail(Errc::invalid_argument, "trusted_plugin_dir must be an absolute path");
  }

  // Reject any "." or ".." path component to prevent directory traversal.
  size_t pos = 0;
  while (pos < dir.size()) {
    while (pos < dir.size() && (dir[pos] == '/' || dir[pos] == '\\')) {
      ++pos;
    }
    if (pos >= dir.size()) {
      break;
    }
    size_t end = pos;
    while (end < dir.size() && dir[end] != '/' && dir[end] != '\\') {
      ++end;
    }
    const std::string_view segment(dir.data() + pos, end - pos);
    if (segment == "." || segment == "..") {
      return Status::fail(Errc::invalid_argument,
                          "trusted_plugin_dir must not contain '.' or '..' traversal components");
    }
    pos = end;
  }

  return Status::OK();
}

Status BackendRegistry::discover(const DeviceConfig& cfg, uint64_t detected_vram_bytes) {
  if (const Status st = validate_plugin_dir(cfg.trusted_plugin_dir); !st.ok()) {
    return st;
  }

  const unsigned hw = std::thread::hardware_concurrency();
  const uint32_t cores = hw > 0 ? static_cast<uint32_t>(hw) : 1u;

  PressureMonitor monitor;
  const MemorySnapshot snap = monitor.sample();

  std::vector<DeviceCapability> candidates;

  if (!cfg.cpu_only) {
    uint64_t gpu_total = detected_vram_bytes;
    uint64_t gpu_free = detected_vram_bytes;

#if defined(__APPLE__)
    // On Apple Silicon unified memory, expose Metal even without an explicit
    // external VRAM probe.  On Intel Macs, wait for an explicit VRAM probe.
#if defined(__aarch64__) || defined(__arm64__)
    if (gpu_total == 0 && snap.total_bytes > 0) {
      gpu_total = snap.vram_recommended_bytes > 0 ? snap.vram_recommended_bytes : snap.total_bytes;
      gpu_free = std::min(snap.free_bytes > 0 ? snap.free_bytes : gpu_total, gpu_total);
    }
#endif
    if (gpu_total > 0) {
      DeviceCapability metal;
      metal.id = "metal:0";
      metal.name = "Apple Metal GPU";
      metal.backend = BackendKind::Metal;
      metal.total_memory_bytes = gpu_total;
      metal.free_memory_bytes = gpu_free > 0 ? std::min(gpu_free, gpu_total) : gpu_total;
      metal.is_gpu = true;
      metal.available = true;
      candidates.push_back(std::move(metal));
    }
#else
    if (gpu_total > 0) {
      DeviceCapability gpu;
      gpu.id = "gpu:0";
      gpu.name = "Detected GPU";
      gpu.backend = BackendKind::Vulkan;
      gpu.total_memory_bytes = gpu_total;
      gpu.free_memory_bytes = gpu_free > 0 ? std::min(gpu_free, gpu_total) : gpu_total;
      gpu.is_gpu = true;
      gpu.available = true;
      candidates.push_back(std::move(gpu));
    }
#endif

    if (cfg.max_vram_bytes > 0) {
      for (auto& dev : candidates) {
        if (dev.is_gpu) {
          dev.total_memory_bytes = std::min(dev.total_memory_bytes, cfg.max_vram_bytes);
          dev.free_memory_bytes = std::min(dev.free_memory_bytes, cfg.max_vram_bytes);
        }
      }
    }

#if defined(__APPLE__)
    DeviceCapability accel;
    accel.id = "accelerate:0";
    accel.name = "Apple Accelerate BLAS";
    accel.backend = BackendKind::Accelerate;
    accel.total_memory_bytes = snap.total_bytes;
    accel.free_memory_bytes = snap.free_bytes;
    accel.is_gpu = false;
    accel.available = true;
    candidates.push_back(std::move(accel));
#endif
  }

  DeviceCapability cpu;
  cpu.id = "cpu:0";
  cpu.name = "CPU (" + std::to_string(cores) + " cores)";
  cpu.backend = BackendKind::Cpu;
  cpu.total_memory_bytes = snap.total_bytes;
  cpu.free_memory_bytes = snap.free_bytes;
  cpu.is_gpu = false;
  cpu.available = true;
  candidates.push_back(std::move(cpu));

  std::vector<DeviceCapability> filtered;
  for (auto& dev : candidates) {
    if (matches_filter(dev, cfg.device_filter)) {
      filtered.push_back(std::move(dev));
    }
  }

  if (filtered.empty()) {
    return Status::fail(Errc::not_found,
                        "no compute backend matched device filter '" + cfg.device_filter + "'");
  }

  // Prioritize GPUs before CPU fallbacks (matches ARCHITECTURE.md §6.2).
  std::stable_sort(filtered.begin(), filtered.end(),
                   [](const DeviceCapability& a, const DeviceCapability& b) {
                     return a.is_gpu && !b.is_gpu;
                   });

  uint64_t best_mem = 0;
  for (const auto& dev : filtered) {
    if (dev.available && dev.total_memory_bytes > best_mem) {
      best_mem = dev.total_memory_bytes;
    }
  }

  cfg_ = cfg;
  devices_ = std::move(filtered);
  cpu_cores_ = cores;
  host_total_ram_bytes_ = snap.total_bytes;
  host_free_ram_bytes_ = snap.free_bytes;
  tier_ = best_mem >= cfg.large_shard_min_ram_bytes ? NodeCapabilityTier::LargeShard
                                                    : NodeCapabilityTier::SmallExecutor;
  return Status::OK();
}

std::string BackendRegistry::to_json() const {
  std::ostringstream os;
  os << "{"
     << "\"tier\":" << json::quote(capability_tier_name(tier_)) << ","
     << "\"cpu_cores\":" << cpu_cores_ << ","
     << "\"host_total_ram_bytes\":" << host_total_ram_bytes_ << ","
     << "\"host_free_ram_bytes\":" << host_free_ram_bytes_ << ","
     << "\"cpu_only\":" << (cfg_.cpu_only ? "true" : "false") << ","
     << "\"device_filter\":" << json::quote(cfg_.device_filter) << ","
     << "\"max_vram_bytes\":" << cfg_.max_vram_bytes << ","
     << "\"trusted_plugin_dir\":" << json::quote(cfg_.trusted_plugin_dir) << ","
     << "\"large_shard_min_ram_bytes\":" << cfg_.large_shard_min_ram_bytes << ","
     << "\"devices\":[";
  for (size_t i = 0; i < devices_.size(); ++i) {
    if (i > 0) {
      os << ",";
    }
    const auto& d = devices_[i];
    os << "{"
       << "\"id\":" << json::quote(d.id) << ","
       << "\"name\":" << json::quote(d.name) << ","
       << "\"backend\":" << json::quote(backend_kind_name(d.backend)) << ","
       << "\"total_memory_bytes\":" << d.total_memory_bytes << ","
       << "\"free_memory_bytes\":" << d.free_memory_bytes << ","
       << "\"is_gpu\":" << (d.is_gpu ? "true" : "false") << ","
       << "\"available\":" << (d.available ? "true" : "false") << "}";
  }
  os << "]}";
  return os.str();
}

}  // namespace oracle::compute
