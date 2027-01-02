// Copyright (C) 2027 Denis Roio, Plan B foundation
// SPDX-License-Identifier: GPL-3.0-or-later

#include "whisper_onnx_frontend.hpp"

#include <planb/whisper.hpp>

#include <algorithm>
#include <cmath>
#include <numbers>
#include <numeric>

namespace planb::whisper::detail {
namespace {

constexpr int hop = 160;
constexpr int sample_count = onnx_whisper_frames * hop;
constexpr double linear_hz = 200.0 / 3;
constexpr double transition_mel = 15;
constexpr double transition_hz = 1000;
const double log_step = std::log(6.4) / 27;

double hz(double mel) {
    return mel < transition_mel ? linear_hz * mel :
        transition_hz * std::exp(log_step * (mel - transition_mel));
}

float sample_at(std::span<const float> pcm, int index) {
    if (index < 0)
        index = -index;
    if (index >= sample_count)
        index = 2 * sample_count - index - 2;
    const auto position = static_cast<std::size_t>(index);
    return position < pcm.size() ? pcm[position] : 0.F;
}

} // namespace

OnnxWhisperFrontend::OnnxWhisperFrontend(std::size_t mel_bins) {
    if (mel_bins != 80 && mel_bins != 128)
        throw std::invalid_argument("Unsupported ONNX Whisper mel filter count");
    for (int i = 0; i < fft_size; ++i) {
        const auto angle = 2 * std::numbers::pi * i / fft_size;
        window_[i] = static_cast<float>((1 - std::cos(angle)) / 2);
        roots_[i] = {static_cast<float>(std::cos(angle)), static_cast<float>(-std::sin(angle))};
    }

    // Slaney's linear/log scale and area normalization.
    const auto max_mel = transition_mel + std::log((sample_rate / 2) / transition_hz) / log_step;
    const auto step = max_mel / (mel_bins + 1);
    filters_.reserve(mel_bins);
    for (std::size_t index = 0; index < mel_bins; ++index) {
        const auto lower = hz(step * index);
        const auto center = hz(step * (index + 1));
        const auto upper = hz(step * (index + 2));
        Filter filter;
        for (int bin = 0; bin <= fft_size / 2; ++bin) {
            const auto frequency = static_cast<double>(bin * sample_rate) / fft_size;
            if (frequency <= lower || frequency >= upper)
                continue;
            if (filter.weights.empty())
                filter.first = bin;
            const auto triangle = std::min((frequency - lower) / (center - lower),
                (upper - frequency) / (upper - center));
            filter.weights.push_back(static_cast<float>(triangle * 2 / (upper - lower)));
        }
        filters_.push_back(std::move(filter));
    }
}

std::vector<float> OnnxWhisperFrontend::extract(std::span<const float> pcm, std::stop_token stop) const {
    if (pcm.size() > sample_count)
        throw std::invalid_argument("ONNX Whisper PCM exceeds the encoder window");
    std::vector<float> mel(filters_.size() * onnx_whisper_frames);
    float peak = -10.F;
    // First transform 16 interleaved rows of length 25, then combine to
    // produce the 201 nonnegative-frequency bins of the 400-point transform.
    constexpr int stride = 16;
    constexpr int row_size = fft_size / stride;
    std::array<std::array<std::complex<float>, row_size>, stride> rows{};
    std::array<float, fft_size> samples{};
    std::array<float, fft_size / 2 + 1> power{};

    for (int frame = 0; frame < onnx_whisper_frames; ++frame) {
        if (stop.stop_requested())
            throw Cancelled();
        const int from = frame * hop - fft_size / 2;
        for (int i = 0; i < fft_size; ++i)
            samples[i] = sample_at(pcm, from + i) * window_[i];
        if (std::ranges::all_of(samples, [](float value) { return value == 0.F; })) {
            for (std::size_t filter = 0; filter < filters_.size(); ++filter)
                mel[filter * onnx_whisper_frames + frame] = -10.F;
            continue;
        }
        for (int row = 0; row < stride; ++row) {
            for (int k = 0; k < row_size; ++k) {
                std::complex<float> transformed{};
                for (int sample = 0; sample < row_size; ++sample)
                    transformed += samples[row + stride * sample] * roots_[(stride * sample * k) % fft_size];
                rows[row][k] = transformed;
            }
        }
        for (int k = 0; k <= fft_size / 2; ++k) {
            std::complex<float> transformed{};
            for (int row = 0; row < stride; ++row)
                transformed += rows[row][k % row_size] * roots_[(k * row) % fft_size];
            power[k] = std::norm(transformed);
        }
        for (std::size_t filter = 0; filter < filters_.size(); ++filter) {
            const auto& band = filters_[filter];
            const auto energy = std::inner_product(band.weights.begin(), band.weights.end(),
                power.begin() + band.first, 0.F);
            const auto value = std::log10(std::max(energy, 1.e-10F));
            mel[filter * onnx_whisper_frames + frame] = value;
            peak = std::max(peak, value);
        }
    }
    for (auto& value : mel)
        value = (std::max(value, peak - 8.F) + 4.F) / 4.F;
    return mel;
}

} // namespace planb::whisper::detail
