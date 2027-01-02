// Copyright (C) 2026-2027 Denis Roio, Plan B foundation
// SPDX-License-Identifier: GPL-3.0-or-later

#include <planb/whisper.hpp>

#ifndef PLANB_TEST_SPEECH_ONLY
#include <planb/commands.h>
#endif

#include <iostream>

namespace {
namespace speech = planb::whisper;

void require(bool condition, const char* message) {
    if (!condition)
        throw std::logic_error(message);
}

template<typename Config>
void require_refusal(const Config& config, std::string_view expected) {
    try {
        (void)speech::open(config);
    } catch (const std::exception& error) {
        require(std::string_view(error.what()).find(expected) != std::string_view::npos,
            "unexpected native backend diagnostic");
        return;
    }
    throw std::logic_error("unconfigured backend options were accepted");
}
} // namespace

int main(int argc, char** argv) {
    try {
        require(argc == 6, "expected GenAI, whisper.cpp, Metal, Vulkan and ONNX capability flags");
        const auto enabled = [&](int index) { return std::string_view(argv[index]) == "ON"; };
        require(speech::available(speech::Backend::openvino) == enabled(1), "wrong OpenVINO capability");
        require(speech::available(speech::Backend::whisper_cpp) == enabled(2), "wrong whisper.cpp capability");
        require(speech::available(speech::WhisperCppDevice::cpu) == enabled(2), "wrong CPU capability");
        require(speech::available(speech::WhisperCppDevice::metal) == enabled(3), "wrong Metal capability");
        require(speech::available(speech::WhisperCppDevice::vulkan) == enabled(4), "wrong Vulkan capability");
        require(speech::available(speech::Backend::onnx) == enabled(5), "wrong ONNX capability");
#ifndef PLANB_TEST_SPEECH_ONLY
        require(planb_llm_query_parser_open(nullptr, nullptr, nullptr) == PLANB_LLM_INVALID_ARGUMENT,
            "text API invalid argument handling");
#endif
        // These exact invalid inputs fail before model resolution or initialization.
        require_refusal(speech::OpenVinoOptions{}, enabled(1) ? "runtime pins" : "does not include OpenVINO");
        require_refusal(speech::WhisperCppOptions{}, enabled(2) ? "local GGML file" : "device mode");
        require_refusal(speech::OnnxOptions{}, enabled(5) ? "absolute runtime" : "does not include ONNX");
        if (!enabled(3)) {
            speech::WhisperCppOptions metal;
            metal.device = speech::WhisperCppDevice::metal;
            require_refusal(metal, "device mode");
        }
        if (!enabled(4)) {
            speech::WhisperCppOptions vulkan;
            vulkan.device = speech::WhisperCppDevice::vulkan;
            require_refusal(vulkan, "device mode");
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
