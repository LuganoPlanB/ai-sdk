// Copyright (C) 2027 Denis Roio, Plan B foundation
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <array>
#include <complex>
#include <span>
#include <stop_token>
#include <vector>

namespace planb::whisper::detail {

inline constexpr int onnx_whisper_frames = 3000;

class OnnxWhisperFrontend {
public:
    explicit OnnxWhisperFrontend(std::size_t mel_bins);
    [[nodiscard]] std::vector<float> extract(std::span<const float> pcm, std::stop_token stop) const;

private:
    static constexpr int fft_size = 400;
    struct Filter {
        std::size_t first = 0;
        std::vector<float> weights;
    };
    std::array<float, fft_size> window_;
    std::array<std::complex<float>, fft_size> roots_;
    std::vector<Filter> filters_;
};

} // namespace planb::whisper::detail
