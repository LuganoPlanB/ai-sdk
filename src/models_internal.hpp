// Copyright (C) 2026-2027 Denis Roio, Plan B foundation
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <planb/models.hpp>

namespace planb::llm::detail {

inline constexpr char registry_selections_folder[] = ".planb-selections";

[[nodiscard]] std::string environment_value(const Environment& environment, std::string_view name);
[[nodiscard]] std::filesystem::path utf8_path(std::string_view value);
[[nodiscard]] bool portable_model_path(std::string_view value);
void validate_manifest(const ModelManifest& manifest);
[[nodiscard]] bool inside(const std::filesystem::path& parent, const std::filesystem::path& path);
[[nodiscard]] std::filesystem::path absolute_location(const std::filesystem::path& path);
[[nodiscard]] std::string cache_repository(const ModelManifest& manifest);
[[nodiscard]] std::optional<ResolvedModel> resolve_registry(const ModelManifest& manifest,
                                                           const ModelStorage& storage,
                                                           std::stop_token stop);
void require_disjoint_registry_selection(const ModelManifest& manifest, const std::filesystem::path& repository,
                                         std::stop_token stop);
void check_stop(std::stop_token stop);
void verify_file(const std::filesystem::path& file, const ModelFile& expected, std::stop_token stop);
using HashProgress = std::function<void(std::uint64_t)>;
void verify_file_with_progress(const std::filesystem::path& file, const ModelFile& expected,
                               std::stop_token stop, const HashProgress& progress);
[[nodiscard]] std::vector<unsigned char> read_verified_file(const std::filesystem::path& file,
                                                           const ModelFile& expected, std::stop_token stop);

} // namespace planb::llm::detail
