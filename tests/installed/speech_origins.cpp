// Copyright (C) 2026-2027 Denis Roio, Plan B foundation
// SPDX-License-Identifier: GPL-3.0-or-later

#include <planb/whisper.hpp>

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>

#include <filesystem>
#include <iostream>
#include <vector>

namespace {
namespace speech = planb::whisper;

template<typename Config>
void require_refusal(const Config& options, std::string_view expected) {
    try {
        (void)speech::open(options);
    } catch (const std::invalid_argument& error) {
        if (std::string_view(error.what()).find(expected) == std::string_view::npos)
            throw;
        return;
    }
    throw std::logic_error("The speech backend accepted incomplete options");
}

void require_origin(const std::filesystem::path& expected) {
    const auto handle = GetModuleHandleW(expected.filename().c_str());
    if (!handle)
        throw std::runtime_error("Speech module is not loaded: " + expected.filename().string());
    std::vector<wchar_t> path(32768);
    const auto length = GetModuleFileNameW(handle, path.data(), static_cast<DWORD>(path.size()));
    if (!length || length >= path.size())
        throw std::runtime_error("Cannot identify the loaded speech module: " + expected.filename().string());
    const std::filesystem::path loaded(path.data());
    if (!std::filesystem::equivalent(loaded, expected))
        throw std::runtime_error("Wrong speech module origin: loaded " + loaded.string() +
                                 ", expected " + expected.string());
    std::cout << loaded << '\n';
}
}

int wmain(int argc, wchar_t** argv) {
    try {
        if (argc != 3 || !speech::available(speech::WhisperCppDevice::cpu) ||
            !speech::available(speech::WhisperCppDevice::vulkan) || !speech::available(speech::Backend::openvino))
            throw std::runtime_error("Expected the CPU, Vulkan and OpenVINO speech adapters");
        // Reference the actual backends. Both reject these empty options
        // before any filesystem model lookup or runtime initialization.
        require_refusal(speech::WhisperCppOptions{}, "local GGML file");
        require_refusal(speech::OpenVinoOptions{}, "runtime pins");
        const std::filesystem::path modules = argv[2];
        require_origin(argv[1]);
        require_origin(modules / "openvino_genai.dll");
        require_origin(modules / "openvino.dll");
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}
