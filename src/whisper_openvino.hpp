// Copyright (C) 2026-2027 Denis Roio, Plan B foundation
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include "whisper_native.hpp"
#include <planb/openvino.hpp>

namespace planb::whisper::detail {

using PipelineFactory = std::function<std::unique_ptr<BatchBackend>(
    const openvino::Attempt&, const std::filesystem::path&, std::size_t, std::stop_token)>;

[[nodiscard]] std::unique_ptr<BatchBackend> select_openvino(const OpenVinoOptions& options,
    const openvino::DeviceQuery& discover, const PipelineFactory& initialize, std::stop_token stop);

[[nodiscard]] double genai_end_seconds(double start, double end, double source_duration) noexcept;

} // namespace planb::whisper::detail
