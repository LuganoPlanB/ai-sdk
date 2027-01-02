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
void require_origin(const std::filesystem::path& expected) {
    const auto handle = GetModuleHandleW(expected.filename().c_str());
    std::vector<wchar_t> path(32768);
    const auto length = handle ? GetModuleFileNameW(handle, path.data(), static_cast<DWORD>(path.size())) : 0;
    if (!length || length >= path.size() || !std::filesystem::equivalent(path.data(), expected))
        throw std::runtime_error("Wrong loaded module for " + expected.string());
    std::cout << std::filesystem::path(path.data()) << '\n';
}
}

int wmain(int argc, wchar_t** argv) {
    try {
        namespace speech = planb::whisper;
        if (argc != 3 || !speech::available(speech::WhisperCppDevice::cpu) ||
            !speech::available(speech::WhisperCppDevice::vulkan) || !speech::available(speech::Backend::openvino))
            throw std::runtime_error("Expected the CPU, Vulkan and OpenVINO speech adapters");
        const std::filesystem::path modules = argv[2];
        require_origin(argv[1]);
        require_origin(modules / "openvino_genai.dll");
        require_origin(modules / "openvino.dll");
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
