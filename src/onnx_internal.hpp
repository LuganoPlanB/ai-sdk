// Copyright (C) 2026-2027 Denis Roio, Plan B foundation
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <memory>
#include <span>
#include <stop_token>

#include <onnxruntime_c_api.h>

namespace planb::onnx::detail {

[[nodiscard]] std::shared_ptr<OrtEnv> acquire_cpu_environment(const OrtApi& api);
[[nodiscard]] OrtSession* load_ort(const OrtApi& api, OrtEnv* environment,
    std::span<const unsigned char> graph, OrtSessionOptions* options, std::stop_token stop);
void run_ort(const OrtApi& api, OrtSession* session, OrtRunOptions* options,
    std::span<const char* const> input_names, std::span<const OrtValue* const> inputs,
    std::span<const char* const> output_names, std::span<OrtValue*> outputs, std::stop_token stop);

} // namespace planb::onnx::detail
