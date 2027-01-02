// Copyright (C) 2026-2027 Denis Roio, Plan B foundation
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <planb/llm.h>

#include <cstddef>
#include <filesystem>
#include <functional>
#include <memory>
#include <span>
#include <stdexcept>
#include <stop_token>
#include <string>
#include <string_view>
#include <vector>

namespace planb::openvino {
struct RuntimePins;
struct Attempt;
}

namespace planb::whisper {

inline constexpr int sample_rate = 16'000;
inline constexpr int max_window_seconds = 30;
inline constexpr std::size_t max_window_samples = max_window_seconds * sample_rate;
inline constexpr std::size_t max_segments = 4'096;
inline constexpr std::size_t max_text_bytes = 1024 * 1024;

enum class Backend { openvino, whisper_cpp, onnx };
enum class Task { transcribe };

struct Identity {
    Backend backend;
    std::string device;
    std::filesystem::path model;
};

struct Options {
    std::string_view language = "auto";
    Task task = Task::transcribe;
};

struct Window {
    // At 16 kHz, mono, normalized float PCM. Empty PCM marks gated silence.
    std::span<const float> pcm;
    double start_seconds;
    double duration_seconds;
};

struct Segment {
    double start_seconds;
    double end_seconds;
    std::string text;
};

struct Result {
    std::vector<Segment> segments;
    std::string text;
};

struct CueBatch {
    std::vector<Segment> cues;
    // Full backend text before cue clipping, for application-level filtering.
    std::string text;
    // Absolute source checkpoint, including silent portions, before padding.
    double source_end_seconds;
};

class Cancelled : public std::runtime_error {
public:
    Cancelled();
};

class FileBackend {
public:
    virtual ~FileBackend() = default;

    // The returned segments use seconds relative to the beginning of pcm.
    // Decode each window independently. Supply full UTF-8 text and timestamps
    // for any speech. Keep segment count, combined segment text and full text
    // within their bounds, with no callbacks that publish cues.
    virtual Result transcribe(std::span<const float> pcm, double source_duration_seconds,
        const std::string& language, std::stop_token stop) = 0;
};

class BatchBackend {
public:
    virtual ~BatchBackend() = default;
    [[nodiscard]] virtual Identity identity() const = 0;
    [[nodiscard]] virtual std::size_t minimum_samples() const noexcept = 0;
    [[nodiscard]] virtual std::unique_ptr<FileBackend> open_file(std::stop_token stop) = 0;
};

using BackendFactory = std::function<std::unique_ptr<BatchBackend>(std::stop_token)>;

class File {
public:
    File(File&&) noexcept = default;
    File& operator=(File&&) = delete;

    // Windows carry their own media offsets. The caller owns decoding, silence
    // gating, discontinuity handling and publishing each complete cue batch.
    [[nodiscard]] CueBatch transcribe(const Window& window, Options options = {},
        std::stop_token stop = {});

private:
    friend class Batch;
    File(std::shared_ptr<BatchBackend> owner, std::unique_ptr<FileBackend> backend,
        std::size_t minimum_samples);

    // The model must stay alive until after the per-file state is destroyed.
    std::shared_ptr<BatchBackend> owner_;
    std::unique_ptr<FileBackend> backend_;
    std::size_t minimum_samples_;
};

class Batch {
public:
    explicit Batch(const BackendFactory& factory, std::stop_token stop = {});
    Batch(Batch&&) noexcept = default;
    Batch& operator=(Batch&&) noexcept = default;

    [[nodiscard]] const Identity& identity() const noexcept;
    // Use this batch and its files serially. Stop may be requested from
    // another thread. Cancellation discards an in-flight call's entire result.
    [[nodiscard]] File open_file(std::stop_token stop = {});

private:
    std::shared_ptr<BatchBackend> backend_;
    Identity identity_;
    std::size_t minimum_samples_;
};

enum class OpenVinoProfile { driver, legacy };
enum class WhisperCppDevice { cpu, metal, vulkan };

struct OpenVinoOptions {
    std::filesystem::path model;
    std::filesystem::path cache_root;
    std::vector<std::string> devices;
    const openvino::RuntimePins* runtime = nullptr;
    OpenVinoProfile profile = OpenVinoProfile::driver;
    // Called before initialization with an empty message, and on an
    // initialization failure with its diagnostic. Views last for the call.
    std::function<void(const openvino::Attempt&, std::string_view)> observe;
};

struct WhisperCppOptions {
    std::filesystem::path model;
    WhisperCppDevice device = WhisperCppDevice::cpu;
    int gpu_index = 0;
};

enum class OnnxTier { turbo, tiny };

class OnnxInitializationError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

struct OnnxOptions {
    std::filesystem::path runtime; // Absolute path to the pinned SDK ORT library.
    std::filesystem::path model;   // Optional explicit directory for the exact export.
    OnnxTier tier = OnnxTier::turbo;
    const planb_llm_session_options* provider = nullptr; // Defaults to CPU.
    // Called with encoder/decoder selection after both graphs validate.
    std::function<void(const planb_llm_selection&, const planb_llm_selection&)> observe;
};

// These queries report build capabilities and do not load models or inspect devices.
[[nodiscard]] bool available(Backend backend) noexcept;
[[nodiscard]] bool available(WhisperCppDevice device) noexcept;
// Model and cache paths belong to the caller. Backend, device and model selection
// are explicit. The OpenVINO overload may retry only within the given device list.
[[nodiscard]] Batch open(const OpenVinoOptions& options, std::stop_token stop = {});
[[nodiscard]] Batch open(const WhisperCppOptions& options, std::stop_token stop = {});
[[nodiscard]] Batch open(const OnnxOptions& options, std::stop_token stop = {});

} // namespace planb::whisper
