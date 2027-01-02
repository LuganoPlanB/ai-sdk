// Copyright (C) 2026-2027 Denis Roio, Plan B foundation
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <planb/models.hpp>

#include <memory>

namespace planb::openvino {

enum class RuntimeFailure { invalid_pin, integrity, unavailable, version_mismatch, origin_conflict };

class RuntimeError : public std::runtime_error {
public:
    RuntimeError(RuntimeFailure failure, const char* message) : std::runtime_error(message), failure_(failure) {}
    [[nodiscard]] RuntimeFailure failure() const noexcept { return failure_; }

private:
    RuntimeFailure failure_;
};

struct RuntimePins {
    std::filesystem::path root;
    std::string_view core_library; // Name relative to root, in libraries.
    std::string_view version;      // Semantic version preceding any reported build suffix.
    std::span<const llm::ModelFile> libraries;
};

class Runtime {
public:
    // Keep the lease alive until after all runtime objects and modules are released.
    explicit Runtime(const RuntimePins& pins, std::stop_token stop = {});
    [[nodiscard]] const std::filesystem::path& origin() const noexcept;
    [[nodiscard]] std::string_view version() const noexcept;
    // Call before loading explicit modules and again after each synchronous setup.
    // After the core has been loaded, pass true to also require its presence.
    void verify_loaded(bool require_core = false) const;
    void verify_build(std::string_view reported) const;

private:
    struct Impl;
    std::shared_ptr<const Impl> impl_;
};

struct Device {
    std::string id;
    float int8_gops = 0;
};

struct SetupOptions {
    std::span<const std::string_view> requested;
    std::filesystem::path cache_root;
    std::string_view model_cache_key;
    bool rank_gpu_adapters = true;
    bool static_pipeline = true;
    bool retry_cpu_without_static = true;
    bool npu_driver_compiler = true;
};

struct Attempt {
    std::string requested;
    std::string target;
    std::filesystem::path cache;
    bool static_pipeline;
    bool npu_driver_compiler;
};

enum class AttemptStatus { selected, not_visible, plugin_unavailable, initialization_failed };

struct AttemptResult {
    AttemptStatus status;
    std::vector<std::string> execution_devices;
};

struct AttemptDiagnostic {
    Attempt attempt;
    AttemptStatus status;
};

struct Selection {
    std::vector<std::string> requested;
    std::vector<Device> visible;
    std::vector<AttemptDiagnostic> attempts;
    std::string selected;
    // Runtime-reported device IDs do not measure where graph operators execute.
    std::vector<std::string> execution_devices;
};

using DeviceQuery = std::function<std::vector<Device>(std::stop_token)>;
using Initialize = std::function<AttemptResult(const Attempt&, std::stop_token)>;

// Only reported plugin/initialization failures permit retry. Model resolution,
// cache errors and exceptions remain fatal. Stop prevents further attempts.
[[nodiscard]] Selection select(const SetupOptions& options, const DeviceQuery& discover,
    const Initialize& initialize, std::stop_token stop = {});
[[nodiscard]] bool matches_device(std::string_view visible, std::string_view requested);

} // namespace planb::openvino
