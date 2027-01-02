// Copyright (C) 2026-2027 Denis Roio, Plan B foundation
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <cstdint>
#include <filesystem>
#include <functional>
#include <optional>
#include <span>
#include <stdexcept>
#include <stop_token>
#include <string>
#include <string_view>
#include <vector>

namespace planb::llm {

struct ModelFile {
    std::string name;  // Portable relative path, with '/' as the separator.
    std::uint64_t bytes;
    std::string sha256;  // 64 lowercase hexadecimal digits.
};

struct ModelManifest {
    std::string repository;  // Hugging Face owner/name.
    std::string revision;    // Full 40-digit lowercase commit ID.
    std::vector<ModelFile> files;
    std::string notice;      // License and attribution text required for new installs.
};

struct ModelStorage {
    std::filesystem::path registry;
    std::filesystem::path hub;
    std::filesystem::path compiled;
};

// An empty or omitted override selects the documented default. Injected environment
// values are UTF-8. An empty environment callback reads the process environment.
using Environment = std::function<std::string(std::string_view)>;
[[nodiscard]] ModelStorage model_storage(const ModelStorage& overrides = {},
                                         const Environment& environment = {});
[[nodiscard]] bool hub_offline(bool requested = false, const Environment& environment = {});
// HF_TOKEN takes precedence over HUGGINGFACE_HUB_TOKEN. Treat the result as secret.
[[nodiscard]] std::string hub_token(const Environment& environment = {});
[[nodiscard]] std::filesystem::path compiled_cache(const ModelStorage& storage,
                                                  std::string_view provider);

enum class ModelErrorCode {
    invalid_manifest, cache_miss, integrity, storage, cancelled, consent_required, offline, network
};

class ModelError : public std::runtime_error {
public:
    ModelError(ModelErrorCode code, const char* message) : std::runtime_error(message), code_(code) {}
    [[nodiscard]] ModelErrorCode code() const noexcept { return code_; }

private:
    ModelErrorCode code_;
};

enum class ModelSource { explicit_path, registry, hub_snapshot, hub_blob };

struct ResolvedModel {
    ModelSource source;
    std::vector<std::filesystem::path> files;  // Canonical paths in manifest order.
    std::optional<std::string> snapshot_revision;
};

// Read-only and offline. A file override is valid for a single-file manifest.
// A directory override must contain the entire file set.
[[nodiscard]] ResolvedModel resolve_model(const ModelManifest& manifest, const ModelStorage& storage,
                                          const std::filesystem::path& path_override = {},
                                          std::stop_token stop = {});

enum class HubSnapshotPolicy { pinned_only, allow_verified_older };

// Inspect the Hub cache directly. An exact selector can require its pinned
// snapshot, while automatic selection can reuse other copies of the same bytes.
[[nodiscard]] ResolvedModel resolve_hub_model(const ModelManifest& manifest, const std::filesystem::path& hub,
                                              HubSnapshotPolicy policy = HubSnapshotPolicy::pinned_only,
                                              std::stop_token stop = {});

// Check required regular files for an existing legacy export whose hashes are
// unavailable. The application supplies the required names and selects the model.
[[nodiscard]] bool complete_model_export(const std::filesystem::path& directory,
                                          std::span<const std::string_view> required_files,
                                          std::stop_token stop = {});
[[nodiscard]] std::optional<std::filesystem::path> find_hub_export(
    std::string_view repository, const std::filesystem::path& hub,
    std::span<const std::string_view> required_files, std::stop_token stop = {});

enum class InstallPhase { waiting, transferring, verifying, ready };

struct InstallProgress {
    InstallPhase phase;
    std::uint64_t bytes;
    std::uint64_t total_bytes;
};

struct ModelInstallOptions {
    std::stop_token stop;
    std::function<void(InstallProgress)> progress;
};

// Import verifies a complete selection and publishes it atomically, or reuses
// an existing verified selection. Disjoint selections can share a revision.
[[nodiscard]] ResolvedModel import_model(const ModelManifest& manifest, const ModelStorage& storage,
                                         const std::filesystem::path& source,
                                         const ModelInstallOptions& options = {});

enum class DownloadConsent { withheld, granted };
enum class ModelDestination { registry, hub };

struct ModelAcquisitionOptions {
    DownloadConsent consent = DownloadConsent::withheld;
    bool offline = false;
    std::string bearer_token;
    ModelInstallOptions install;
    ModelDestination destination = ModelDestination::registry;
    // Set only when the pinned manifest represents the remote main ref.
    bool publish_hub_main = false;
};

// Acquisition first tries local resolution. A network miss requires consent and
// an online environment. Hub acquisition uses the exact pinned snapshot.
[[nodiscard]] ResolvedModel acquire_model(const ModelManifest& manifest, const ModelStorage& storage,
                                          const ModelAcquisitionOptions& options = {});

} // namespace planb::llm
