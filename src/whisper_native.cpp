// Copyright (C) 2026-2027 Denis Roio, Plan B foundation
// SPDX-License-Identifier: GPL-3.0-or-later

#include "whisper_native.hpp"
#if PLANB_WHISPER_HAS_ONNX
#include "whisper_onnx.hpp"
#endif

namespace planb::whisper {

bool available(Backend backend) noexcept {
    switch (backend) {
    case Backend::openvino:
        return PLANB_WHISPER_HAS_GENAI;
    case Backend::whisper_cpp:
        return PLANB_WHISPER_HAS_CPP;
    case Backend::onnx:
        return PLANB_WHISPER_HAS_ONNX;
    }
    return false;
}

bool available(WhisperCppDevice device) noexcept {
    switch (device) {
    case WhisperCppDevice::cpu: return PLANB_WHISPER_HAS_CPP;
    case WhisperCppDevice::metal: return PLANB_WHISPER_HAS_METAL;
    case WhisperCppDevice::vulkan: return PLANB_WHISPER_HAS_VULKAN;
    }
    return false;
}

Batch open(const OpenVinoOptions& options, std::stop_token stop) {
#if PLANB_WHISPER_HAS_GENAI
    return Batch([&](std::stop_token token) { return detail::make_openvino(options, token); }, stop);
#else
    (void)options;
    if (stop.stop_requested())
        throw Cancelled();
    throw std::runtime_error("This SDK build does not include OpenVINO GenAI Whisper");
#endif
}

Batch open(const WhisperCppOptions& options, std::stop_token stop) {
    if (stop.stop_requested())
        throw Cancelled();
    if (!available(options.device))
        throw std::runtime_error("This SDK build does not include the requested whisper.cpp device mode");
#if PLANB_WHISPER_HAS_CPP
    return Batch([&](std::stop_token token) { return detail::make_whisper_cpp(options, token); }, stop);
#else
    throw std::runtime_error("This SDK build does not include whisper.cpp");
#endif
}

Batch open(const OnnxOptions& options, std::stop_token stop) {
    if (stop.stop_requested())
        throw Cancelled();
#if PLANB_WHISPER_HAS_ONNX
    if (!options.runtime.is_absolute())
        throw OnnxInitializationError("ONNX Whisper requires an absolute runtime library path");
    const auto& profile = detail::onnx_whisper_profile(options.tier);
    return Batch([&](std::stop_token token) { return detail::make_onnx_whisper(options, profile, token); }, stop);
#else
    (void)options;
    throw std::runtime_error("This SDK build does not include ONNX Whisper");
#endif
}

} // namespace planb::whisper
