// Copyright (C) 2027 Denis Roio, Plan B foundation
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include "whisper_onnx_profile.hpp"

namespace planb::whisper::detail {

[[nodiscard]] std::unique_ptr<BatchBackend> make_onnx_whisper(const OnnxOptions& options,
    const OnnxWhisperProfile& profile, std::stop_token stop);

} // namespace planb::whisper::detail
