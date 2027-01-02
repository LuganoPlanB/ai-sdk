// Copyright (C) 2026-2027 Denis Roio, Plan B foundation
// SPDX-License-Identifier: GPL-3.0-or-later

#include "ort_cpu.hpp"

namespace planb::llm::detail {

OrtCpuSession::OrtCpuSession(const std::filesystem::path& runtime, const std::filesystem::path& model,
    const ModelFile& model_pin, const planb_llm_session_options* options, std::stop_token stop)
try : session_(runtime, {model, model_pin}, options, stop) {
} catch (const onnx::Error& error) {
    throw InferenceError(error.status());
}

onnx::Tensor OrtCpuSession::run(const TokenBatch& batch, const char* output_name, std::stop_token stop) const {
    const std::array<onnx::Input, 3> inputs{{
        {"input_ids", {batch.shape, std::span<const int64_t>(batch.ids)}},
        {"attention_mask", {batch.shape, std::span<const int64_t>(batch.mask)}},
        {"token_type_ids", {batch.shape, std::span<const int64_t>(batch.types)}}
    }};
    const std::array<std::string_view, 1> outputs{output_name};
    try {
        auto result = session_.run(std::span(inputs).first(batch.types.empty() ? 2 : 3), outputs, stop);
        return std::move(result.front());
    } catch (const onnx::Error& error) {
        throw InferenceError(error.status());
    }
}

std::span<const float> OrtCpuSession::output(const onnx::Tensor& result, std::span<const int64_t> shape) const {
    const auto view = result.view();
    const auto* values = std::get_if<std::span<const float>>(&view.data);
    if (!values || !std::ranges::equal(shape, view.shape))
        throw InferenceError(PLANB_LLM_INFERENCE_ERROR);
    return *values;
}

} // namespace planb::llm::detail
