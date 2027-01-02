// Copyright (C) 2026-2027 Denis Roio, Plan B foundation
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <planb/whisper.hpp>

namespace planb::whisper::detail {

#if defined(PLANB_WHISPER_CPP_SHARED)
#if defined(_WIN32)
#define PLANB_WHISPER_CPP_API __declspec(dllexport)
#else
#define PLANB_WHISPER_CPP_API __attribute__((visibility("default")))
#endif
#elif defined(PLANB_WHISPER_CPP_IMPORT) && defined(_WIN32)
#define PLANB_WHISPER_CPP_API __declspec(dllimport)
#else
#define PLANB_WHISPER_CPP_API
#endif

[[nodiscard]] PLANB_WHISPER_CPP_API std::unique_ptr<BatchBackend>
make_whisper_cpp(const WhisperCppOptions& options, std::stop_token stop);

[[nodiscard]] std::unique_ptr<BatchBackend>
make_openvino(const OpenVinoOptions& options, std::stop_token stop);

} // namespace planb::whisper::detail
