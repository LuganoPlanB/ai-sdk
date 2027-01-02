// Copyright (C) 2026-2027 Denis Roio, Plan B foundation
// SPDX-License-Identifier: GPL-3.0-or-later

#include <planb/whisper.hpp>

#include <algorithm>
#include <cmath>
#include <utility>

namespace planb::whisper {
namespace {

void check_stop(std::stop_token stop) {
    if (stop.stop_requested())
        throw Cancelled();
}

template<class Call>
auto interruptible_call(std::stop_token stop, Call call) {
    check_stop(stop);
    try {
        auto result = call();
        check_stop(stop);
        return result;
    } catch (...) {
        check_stop(stop);
        throw;
    }
}

std::string normalize_language(std::string_view language) {
    if (language.empty())
        return "auto";
    if (language.size() >= 4 && language.starts_with("<|") && language.ends_with("|>"))
        language = language.substr(2, language.size() - 4);
    if (language.empty() || language.size() > 32 ||
        !std::ranges::all_of(language, [](unsigned char ch) { return ch >= 'a' && ch <= 'z'; }))
        throw std::invalid_argument("Use auto, a Whisper language code or a legacy <|code|> token");
    return std::string(language);
}

void validate_window(const Window& window) {
    // Leave room for a full window and signed 64-bit subtitle milliseconds.
    constexpr double timestamp_limit = 0x1p63 / 1000 - max_window_seconds - 1;
    if (!std::isfinite(window.start_seconds) || std::abs(window.start_seconds) >= timestamp_limit ||
        !std::isfinite(window.duration_seconds) || window.duration_seconds <= 0 ||
        window.duration_seconds > max_window_seconds)
        throw std::invalid_argument("Invalid Whisper source interval");
    if (window.pcm.size() > max_window_samples ||
        static_cast<double>(window.pcm.size()) > std::ceil(window.duration_seconds * sample_rate) + 1)
        throw std::invalid_argument("Whisper PCM exceeds its source interval");
    if (!std::ranges::all_of(window.pcm, [](float sample) { return sample >= -1.F && sample <= 1.F; }))
        throw std::invalid_argument("Whisper PCM must be finite and normalized");
}

void validate_result(const Result& result) {
    if (result.text.size() > max_text_bytes || result.text.find('\0') != std::string::npos)
        throw std::runtime_error("Whisper returned invalid window text");
    if (result.segments.empty() && result.text.find_first_not_of(" \t\r\n\v\f") != std::string::npos)
        throw std::runtime_error("Whisper returned text without segment timestamps");
    if (result.segments.size() > max_segments)
        throw std::runtime_error("Whisper returned too many segments");
    std::size_t text_bytes = 0;
    double previous_start = 0;
    for (const auto& segment : result.segments) {
        if (!std::isfinite(segment.start_seconds) || !std::isfinite(segment.end_seconds) ||
            segment.start_seconds < previous_start || segment.end_seconds < segment.start_seconds)
            throw std::runtime_error("Whisper returned invalid segment timestamps");
        if (segment.text.size() > max_text_bytes - text_bytes || segment.text.find('\0') != std::string::npos)
            throw std::runtime_error("Whisper returned invalid segment text");
        text_bytes += segment.text.size();
        previous_start = segment.start_seconds;
    }
}

} // namespace

Cancelled::Cancelled() : std::runtime_error("Whisper operation cancelled") {}

File::File(std::shared_ptr<BatchBackend> owner, std::unique_ptr<FileBackend> backend,
    std::size_t minimum_samples)
    : owner_(std::move(owner)), backend_(std::move(backend)), minimum_samples_(minimum_samples) {}

CueBatch File::transcribe(const Window& window, Options options, std::stop_token stop) {
    check_stop(stop);
    if (options.task != Task::transcribe)
        throw std::invalid_argument("Whisper supports transcription only");
    const auto language = normalize_language(options.language);
    validate_window(window);

    CueBatch batch{{}, {}, std::max(0., window.start_seconds + window.duration_seconds)};
    if (window.pcm.empty()) {
        check_stop(stop);
        return batch;
    }
    auto input = window.pcm;
    std::vector<float> padded;
    if (input.size() < minimum_samples_) {
        padded.assign(input.begin(), input.end());
        padded.resize(minimum_samples_, 0.F);
        input = padded;
    }
    auto result = interruptible_call(stop, [&] {
        return backend_->transcribe(input, window.duration_seconds, language, stop);
    });
    validate_result(result);
    batch.text = std::move(result.text);
    for (auto& segment : result.segments) {
        auto absolute_time = [&](double time) {
            return std::max(0., window.start_seconds + std::min(time, window.duration_seconds));
        };
        segment.start_seconds = absolute_time(segment.start_seconds);
        segment.end_seconds = absolute_time(segment.end_seconds);
        if (!segment.text.empty() && segment.end_seconds > segment.start_seconds)
            batch.cues.push_back(std::move(segment));
    }
    check_stop(stop);
    return batch;
}

Batch::Batch(const BackendFactory& factory, std::stop_token stop) {
    backend_ = interruptible_call(stop, [&] { return factory(stop); });
    if (!backend_)
        throw std::runtime_error("Whisper did not initialize a batch backend");
    identity_ = backend_->identity();
    minimum_samples_ = backend_->minimum_samples();
    if (identity_.device.empty() || identity_.model.empty() || minimum_samples_ > max_window_samples)
        throw std::runtime_error("Whisper backend reported an invalid identity or minimum window size");
    check_stop(stop);
}

const Identity& Batch::identity() const noexcept {
    return identity_;
}

File Batch::open_file(std::stop_token stop) {
    auto file = interruptible_call(stop, [&] { return backend_->open_file(stop); });
    if (!file)
        throw std::runtime_error("Whisper did not initialize per-file state");
    return File(backend_, std::move(file), minimum_samples_);
}

} // namespace planb::whisper
