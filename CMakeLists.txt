cmake_minimum_required(VERSION 3.20)

# OBJCXX only exists on Apple toolchains; enabling it unconditionally makes the
# whole project unconfigurable on Linux (and therefore in Docker).
if(APPLE)
  project(oracle-llm-engine VERSION 0.2.0 LANGUAGES C CXX OBJCXX)
else()
  project(oracle-llm-engine VERSION 0.2.0 LANGUAGES C CXX)
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
if(APPLE)
  set(CMAKE_OBJCXX_STANDARD 20)
endif()

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")

option(ORACLE_BUILD_PYTHON "Build pybind11 module" OFF)
option(ORACLE_BUILD_TESTS "Build unit tests" ON)
option(ORACLE_HAS_LLAMA_CPP "Link llama.cpp if present" OFF)
option(ORACLE_NATIVE_ARCH "Compile with -march=native" OFF)
option(ORACLE_WERROR "Treat compiler warnings as errors" OFF)
set(ORACLE_SANITIZER "OFF" CACHE STRING "Sanitizer mode: OFF | ASAN_UBSAN | TSAN")
set_property(CACHE ORACLE_SANITIZER PROPERTY STRINGS "OFF" "ASAN_UBSAN" "TSAN")

# --------------------------------------------------------------- warnings -----
add_library(oracle_warnings INTERFACE)
if(MSVC)
  target_compile_options(oracle_warnings INTERFACE /W4)
  if(ORACLE_WERROR)
    target_compile_options(oracle_warnings INTERFACE /WX)
  endif()
else()
  target_compile_options(oracle_warnings INTERFACE
    -Wall -Wextra -Wpedantic -Wnon-virtual-dtor)
  if(ORACLE_WERROR)
    target_compile_options(oracle_warnings INTERFACE -Werror)
  endif()
endif()

# ------------------------------------------------------------- sanitizers -----
string(TOUPPER "${ORACLE_SANITIZER}" _ORACLE_SAN)
if(_ORACLE_SAN STREQUAL "ASAN_UBSAN")
  if(MSVC)
    target_compile_options(oracle_warnings INTERFACE /fsanitize=address)
  else()
    target_compile_options(oracle_warnings INTERFACE
      -fsanitize=address,undefined -fno-omit-frame-pointer -fno-optimize-sibling-calls)
    target_link_options(oracle_warnings INTERFACE
      -fsanitize=address,undefined)
  endif()
elseif(_ORACLE_SAN STREQUAL "TSAN")
  if(MSVC)
    message(FATAL_ERROR "TSan is not supported on MSVC")
  else()
    target_compile_options(oracle_warnings INTERFACE
      -fsanitize=thread -fno-omit-frame-pointer)
    target_link_options(oracle_warnings INTERFACE
      -fsanitize=thread)
  endif()
elseif(NOT _ORACLE_SAN STREQUAL "OFF" AND NOT _ORACLE_SAN STREQUAL "")
  message(FATAL_ERROR "Invalid ORACLE_SANITIZER='${ORACLE_SANITIZER}' (expected OFF, ASAN_UBSAN, or TSAN)")
endif()

find_package(Threads REQUIRED)

if(APPLE AND NOT DEFINED OPENSSL_ROOT_DIR AND NOT DEFINED ENV{OPENSSL_ROOT_DIR})
  if(EXISTS "/opt/homebrew/opt/openssl@3/include/openssl/ssl.h")
    set(OPENSSL_ROOT_DIR "/opt/homebrew/opt/openssl@3")
  elseif(EXISTS "/usr/local/opt/openssl@3/include/openssl/ssl.h")
    set(OPENSSL_ROOT_DIR "/usr/local/opt/openssl@3")
  endif()
endif()
find_package(OpenSSL 3 REQUIRED)

set(ORACLE_PLATFORM_LIBS Threads::Threads)
if(NOT APPLE AND UNIX)
  list(APPEND ORACLE_PLATFORM_LIBS rt)
endif()

set(HTTPLIB_PATH "${CMAKE_CURRENT_SOURCE_DIR}/third_party/httplib.h")
if(NOT EXISTS "${HTTPLIB_PATH}")
  message(FATAL_ERROR "third_party/httplib.h missing; run scripts/fetch_deps.sh")
endif()

# ---------------------------------------------------------------- compute -----
add_library(oracle_compute src/compute/blas.cpp)
target_include_directories(oracle_compute PUBLIC include)
target_compile_features(oracle_compute PUBLIC cxx_std_20)
target_link_libraries(oracle_compute PUBLIC ${ORACLE_PLATFORM_LIBS} PRIVATE oracle_warnings)
if(APPLE)
  find_package(Accelerate)
  if(Accelerate_FOUND)
    target_compile_definitions(oracle_compute PRIVATE ORACLE_HAS_ACCELERATE=1 ACCELERATE_NEW_LAPACK=1)
    target_link_libraries(oracle_compute PUBLIC Accelerate::Accelerate)
  endif()
endif()
if(ORACLE_NATIVE_ARCH)
  include(CheckCXXCompilerFlag)
  check_cxx_compiler_flag("-march=native" ORACLE_HAS_MARCH_NATIVE)
  if(ORACLE_HAS_MARCH_NATIVE)
    target_compile_options(oracle_compute PRIVATE -march=native)
  endif()
endif()

# -------------------------------------------------------------- transport -----
add_library(oracle_tb3
  src/tb3-transport/protocol.cpp
  src/tb3-transport/ring_buffer.cpp
  src/tb3-transport/socket_transport.cpp
  src/security/tls.cpp
)
target_include_directories(oracle_tb3 PUBLIC include)
target_compile_features(oracle_tb3 PUBLIC cxx_std_20)
target_link_libraries(oracle_tb3 PUBLIC ${ORACLE_PLATFORM_LIBS} OpenSSL::SSL OpenSSL::Crypto PRIVATE oracle_warnings)

# ----------------------------------------------------------------- shard ------
add_library(oracle_shard
  src/mem-shard-manager/cluster_config.cpp
  src/mem-shard-manager/memory_shard_manager.cpp
  src/mem-shard-manager/kv_partitioner.cpp
  src/mem-shard-manager/pressure_monitor.cpp
)
target_include_directories(oracle_shard PUBLIC include)
target_link_libraries(oracle_shard PUBLIC oracle_tb3 PRIVATE oracle_warnings)

# -------------------------------------------------------------- backends ------
add_library(oracle_backends src/compute/backend_registry.cpp)
target_include_directories(oracle_backends PUBLIC include)
target_link_libraries(oracle_backends PUBLIC oracle_shard oracle_compute PRIVATE oracle_warnings)

# --------------------------------------------------------------- economy ------
add_library(oracle_economy src/economy/credit_ledger.cpp)
target_include_directories(oracle_economy PUBLIC include)
target_compile_features(oracle_economy PUBLIC cxx_std_20)
target_link_libraries(oracle_economy PRIVATE oracle_warnings)

# ---------------------------------------------------------------- model -------
add_library(oracle_model
  src/model/gguf.cpp
  src/model/quant.cpp
  src/model/tokenizer.cpp
)
target_include_directories(oracle_model PUBLIC include)
target_link_libraries(oracle_model PUBLIC oracle_compute oracle_shard PRIVATE oracle_warnings)

# --------------------------------------------------------------- runner -------
set(ORACLE_RUNNER_SOURCES
  src/metal-cpu-runner/accelerate_runner.cpp
  src/metal-cpu-runner/llamacpp_runner.cpp
  src/metal-cpu-runner/gguf_runner.cpp
)
if(APPLE)
  list(APPEND ORACLE_RUNNER_SOURCES src/metal-cpu-runner/metal_node_runner.mm)
else()
  list(APPEND ORACLE_RUNNER_SOURCES src/metal-cpu-runner/metal_stub.cpp)
endif()

add_library(oracle_runner ${ORACLE_RUNNER_SOURCES})
target_include_directories(oracle_runner PUBLIC include)
target_link_libraries(oracle_runner PUBLIC oracle_compute oracle_model PRIVATE oracle_warnings)
if(APPLE)
  set_source_files_properties(src/metal-cpu-runner/metal_node_runner.mm
                              PROPERTIES COMPILE_FLAGS "-fobjc-arc")
  find_library(METAL_LIBRARY Metal)
  find_library(FOUNDATION_LIBRARY Foundation)
  find_library(QUARTZCORE_LIBRARY QuartzCore)
  if(METAL_LIBRARY AND FOUNDATION_LIBRARY)
    target_link_libraries(oracle_runner PUBLIC ${METAL_LIBRARY} ${FOUNDATION_LIBRARY})
  endif()
  if(QUARTZCORE_LIBRARY)
    target_link_libraries(oracle_runner PUBLIC ${QUARTZCORE_LIBRARY})
  endif()
endif()
if(ORACLE_HAS_LLAMA_CPP)
  target_compile_definitions(oracle_runner PUBLIC ORACLE_HAS_LLAMA_CPP=1)
endif()

# -------------------------------------------------------------- security ------
add_library(oracle_security
  src/security/api_keys.cpp
  src/security/rate_limiter.cpp
  src/security/integrity.cpp
  src/security/audit_log.cpp
  src/security/gate.cpp
  src/security/canary.cpp
)
target_include_directories(oracle_security PUBLIC include)
target_link_libraries(oracle_security PUBLIC oracle_tb3 PRIVATE oracle_warnings)

# ----------------------------------------------------------- orchestrator -----
add_library(oracle_orch
  src/orchestrator-core/pipeline_orchestrator.cpp
  src/orchestrator-core/openai_server.cpp
  src/orchestrator-core/scheduler.cpp
  src/orchestrator-core/worker_registry.cpp
  src/orchestrator-core/dashboard.cpp
  src/orch/task_dag.cpp
)
target_include_directories(oracle_orch PUBLIC include)
target_include_directories(oracle_orch SYSTEM PRIVATE third_party)
target_link_libraries(oracle_orch PUBLIC oracle_runner oracle_security oracle_backends oracle_economy PRIVATE oracle_warnings)

# ------------------------------------------------------------------ apps ------
add_executable(oracle-engine-master apps/oracle-engine-master.cpp)
target_link_libraries(oracle-engine-master PRIVATE oracle_orch oracle_warnings)

add_executable(oracle-engine-worker apps/oracle-engine-worker.cpp)
target_link_libraries(oracle-engine-worker PRIVATE oracle_orch oracle_warnings)

add_executable(oracle-engine-bench-net apps/oracle-engine-bench-net.cpp)
target_link_libraries(oracle-engine-bench-net PRIVATE oracle_tb3 oracle_warnings)

add_executable(oracle-model-info apps/oracle-model-info.cpp)
target_link_libraries(oracle-model-info PRIVATE oracle_runner oracle_warnings)

# ----------------------------------------------------------------- tests ------
if(ORACLE_BUILD_TESTS)
  enable_testing()
  foreach(t ring_buffer protocol shard_plan pipeline_tiny transport_tcp tls_mtls gguf quant tokenizer
            security scheduler json credit_ledger canary task_dag backend_registry)
    add_executable(test_${t} tests/test_${t}.cpp)
    target_include_directories(test_${t} PRIVATE tests)
    add_test(NAME ${t} COMMAND test_${t})
    set_tests_properties(${t} PROPERTIES TIMEOUT 120)
  endforeach()
  target_link_libraries(test_ring_buffer PRIVATE oracle_tb3 oracle_warnings)
  target_link_libraries(test_protocol PRIVATE oracle_tb3 oracle_warnings)
  target_link_libraries(test_shard_plan PRIVATE oracle_shard oracle_warnings)
  target_link_libraries(test_pipeline_tiny PRIVATE oracle_orch oracle_warnings)
  target_link_libraries(test_transport_tcp PRIVATE oracle_tb3 oracle_warnings)
  target_link_libraries(test_tls_mtls PRIVATE oracle_runner oracle_warnings)
  target_link_libraries(test_gguf PRIVATE oracle_runner oracle_warnings)
  target_link_libraries(test_quant PRIVATE oracle_model oracle_warnings)
  target_link_libraries(test_tokenizer PRIVATE oracle_model oracle_warnings)
  target_link_libraries(test_security PRIVATE oracle_security oracle_warnings)
  target_link_libraries(test_scheduler PRIVATE oracle_orch oracle_warnings)
  target_link_libraries(test_json PRIVATE oracle_tb3 oracle_warnings)
  target_link_libraries(test_credit_ledger PRIVATE oracle_economy oracle_warnings)
  target_link_libraries(test_canary PRIVATE oracle_security oracle_warnings)
  target_link_libraries(test_task_dag PRIVATE oracle_orch oracle_warnings)
  target_link_libraries(test_backend_registry PRIVATE oracle_backends oracle_warnings)
endif()

# ---------------------------------------------------------------- python ------
if(ORACLE_BUILD_PYTHON)
  include(FetchContent)
  FetchContent_Declare(pybind11
    GIT_REPOSITORY https://github.com/pybind/pybind11.git
    GIT_TAG v2.13.6)
  FetchContent_MakeAvailable(pybind11)
  pybind11_add_module(oracle_engine python/oracle_engine/bindings.cpp)
  target_link_libraries(oracle_engine PRIVATE oracle_orch oracle_warnings)
endif()

install(TARGETS oracle-engine-master oracle-engine-worker oracle-engine-bench-net oracle-model-info
        RUNTIME DESTINATION bin)
install(DIRECTORY include/oracle DESTINATION include)
install(DIRECTORY configs/ DESTINATION share/oracle/configs)
