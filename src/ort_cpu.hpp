// Copyright (C) 2026-2027 Denis Roio, Plan B foundation
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <planb/llm.hpp>
#include <planb/onnx.hpp>

namespace planb::llm::detail {

struct TokenBatch {
    std::array<int64_t, 2> shape;
    std::vector<int64_t> ids;
    std::vector<int64_t> mask;
    std::vector<int64_t> types;
};

class OrtCpuSession {
public:
    OrtCpuSession(const std::filesystem::path& runtime, const std::filesystem::path& model,
        const ModelFile& model_pin, const planb_llm_session_options* options, std::stop_token stop);

    [[nodiscard]] const char* provider() const noexcept { return session_.provider().data(); }
    [[nodiscard]] planb_llm_selection selection() const noexcept { return session_.selection(); }

    [[nodiscard]] onnx::Tensor run(const TokenBatch& batch, const char* output_name, std::stop_token stop) const;
    [[nodiscard]] std::span<const float> output(const onnx::Tensor& result,
        std::span<const int64_t> shape) const;

private:
    onnx::Session session_;
};

} // namespace planb::llm::detail
