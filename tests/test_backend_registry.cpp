#include "check.hpp"

#include "oracle/compute/backend_registry.hpp"
#include "oracle/util/json.hpp"

#include <iostream>
#include <string>

using namespace oracle;
using namespace oracle::compute;

namespace {

void check_names() {
  CHECK(std::string(backend_kind_name(BackendKind::Cpu)) == "cpu");
  CHECK(std::string(backend_kind_name(BackendKind::Accelerate)) == "accelerate");
  CHECK(std::string(backend_kind_name(BackendKind::Metal)) == "metal");
  CHECK(std::string(backend_kind_name(BackendKind::Cuda)) == "cuda");
  CHECK(std::string(backend_kind_name(BackendKind::Vulkan)) == "vulkan");
  CHECK(std::string(backend_kind_name(BackendKind::Hip)) == "hip");
  CHECK(std::string(backend_kind_name(BackendKind::Sycl)) == "sycl");

  CHECK(std::string(capability_tier_name(NodeCapabilityTier::LargeShard)) == "large_shard");
  CHECK(std::string(capability_tier_name(NodeCapabilityTier::SmallExecutor)) == "small_executor");
}

void check_plugin_dir_validation() {
  // Empty path is allowed (no external plugin loading requested).
  CHECK_OK(BackendRegistry::validate_plugin_dir(""));
  // Clean absolute paths are allowed.
  CHECK_OK(BackendRegistry::validate_plugin_dir("/opt/oracle/lib"));
  CHECK_OK(BackendRegistry::validate_plugin_dir("/usr/local/lib/oracle/backends/"));
  // Filenames merely containing two dots are not traversal components.
  CHECK_OK(BackendRegistry::validate_plugin_dir("/opt/oracle/v1..2/lib"));

  // Relative paths and traversal components must be rejected.
  const char* bad[] = {
      ".",
      "..",
      "./plugins",
      "../plugins",
      "plugins/lib",
      "/opt/oracle/.",
      "/opt/oracle/..",
      "/opt/../etc",
      "/opt/oracle/./lib",
      "/opt/oracle/lib/../other",
  };
  for (const char* p : bad) {
    const Status st = BackendRegistry::validate_plugin_dir(p);
    CHECK(!st.ok());
    CHECK(st.code == Errc::invalid_argument);
  }

  // Embedded NUL byte rejected.
  std::string with_nul = "/opt/oracle";
  with_nul.push_back('\0');
  with_nul += "lib";
  CHECK(!BackendRegistry::validate_plugin_dir(with_nul).ok());
}

void check_discover_and_overrides() {
  BackendRegistry reg;
  DeviceConfig cfg;
  cfg.trusted_plugin_dir = "/opt/oracle/backends";
  CHECK_OK(reg.discover(cfg, 6ull << 30));
  CHECK(!reg.devices().empty());
  CHECK(reg.cpu_cores() >= 1);
  CHECK(reg.host_total_ram_bytes() > 0);
  // GPUs must be prioritized ahead of CPU devices.
  CHECK(reg.devices().front().is_gpu);
  CHECK(reg.devices().front().total_memory_bytes == (6ull << 30));

  // Verify max_vram_bytes caps GPU memory cleanly.
  DeviceConfig cap_cfg = cfg;
  cap_cfg.max_vram_bytes = 2ull << 30;
  CHECK_OK(reg.discover(cap_cfg, 6ull << 30));
  CHECK(reg.devices().front().is_gpu);
  CHECK(reg.devices().front().total_memory_bytes == (2ull << 30));
  CHECK(reg.devices().front().free_memory_bytes <= (2ull << 30));

  // Verify cpu_only hides GPU devices.
  DeviceConfig cpu_cfg;
  cpu_cfg.cpu_only = true;
  CHECK_OK(reg.discover(cpu_cfg, 16ull << 30));
  CHECK(reg.devices().size() == 1);
  CHECK(reg.devices()[0].backend == BackendKind::Cpu);
  CHECK(!reg.devices()[0].is_gpu);

  // Verify device_filter selects matching devices (case-insensitive).
  DeviceConfig filter_cfg;
  filter_cfg.device_filter = "CPU";
  CHECK_OK(reg.discover(filter_cfg, 8ull << 30));
  CHECK(reg.devices().size() == 1);
  CHECK(reg.devices()[0].backend == BackendKind::Cpu);

  // Unmatched filter fails cleanly and preserves prior state.
  DeviceConfig bad_filter;
  bad_filter.device_filter = "nonexistent-accelerator-xyz";
  const Status miss = reg.discover(bad_filter);
  CHECK(!miss.ok());
  CHECK(miss.code == Errc::not_found);
  CHECK(reg.devices().size() == 1);
  CHECK(reg.devices()[0].backend == BackendKind::Cpu);

  // cpu_only + gpu filter fails cleanly.
  DeviceConfig conflict;
  conflict.cpu_only = true;
#if defined(__APPLE__)
  conflict.device_filter = "metal";
#else
  conflict.device_filter = "vulkan";
#endif
  CHECK(reg.discover(conflict, 8ull << 30).code == Errc::not_found);

  // Invalid plugin dir fails discover() without mutating prior state.
  DeviceConfig hijack;
  hijack.trusted_plugin_dir = "../evil";
  CHECK(reg.discover(hijack).code == Errc::invalid_argument);
  CHECK(reg.config().device_filter == "CPU");
}

void check_capability_tier_and_json() {
  BackendRegistry reg;

  DeviceConfig small_cfg;
  small_cfg.cpu_only = true;
  // Require absurdly high RAM so any host classifies as SmallExecutor.
  small_cfg.large_shard_min_ram_bytes = 1ull << 60;
  CHECK_OK(reg.discover(small_cfg));
  CHECK(reg.tier() == NodeCapabilityTier::SmallExecutor);

  DeviceConfig large_cfg;
  large_cfg.cpu_only = true;
  large_cfg.large_shard_min_ram_bytes = 1;
  large_cfg.trusted_plugin_dir = "/usr/local/lib/oracle";
  CHECK_OK(reg.discover(large_cfg));
  CHECK(reg.tier() == NodeCapabilityTier::LargeShard);

  // Verify JSON output is strictly valid and carries all expected fields.
  const std::string doc = reg.to_json();
  const auto parsed = json::parse(doc);
  CHECK(parsed.ok);
  CHECK(parsed.value.is_object());
  CHECK(parsed.value.str("tier") == "large_shard");
  CHECK(parsed.value.boolean("cpu_only") == true);
  CHECK(parsed.value.num("cpu_cores") >= 1.0);
  CHECK(parsed.value.str("trusted_plugin_dir") == "/usr/local/lib/oracle");
  const auto* devs = parsed.value.find("devices");
  CHECK(devs && devs->is_array() && devs->as_array().size() == 1);
  CHECK(devs->as_array()[0].str("backend") == "cpu");
  CHECK(devs->as_array()[0].boolean("available") == true);
}

}  // namespace

int main() {
  check_names();
  check_plugin_dir_validation();
  check_discover_and_overrides();
  check_capability_tier_and_json();
  std::cout << "test_backend_registry ok\n";
  return 0;
}
