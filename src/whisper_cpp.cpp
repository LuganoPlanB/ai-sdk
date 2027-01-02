// Copyright (C) 2026-2027 Denis Roio, Plan B foundation
// SPDX-License-Identifier: GPL-3.0-or-later

#include "whisper_native.hpp"

#include <ggml-backend.h>
#include <whisper.h>

#include <fstream>
#include <limits>
#include <utility>

#if defined(_WIN32) && PLANB_WHISPER_HAS_VULKAN
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>

// The linked Vulkan imports are delayed. GGML must skip Vulkan registration
// when the system has no Vulkan loader, including when a CPU run is selected.
extern "C" bool planb_whisper_vulkan_loader() noexcept {
    static const HMODULE loader = LoadLibraryExW(L"vulkan-1.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
    return loader != nullptr;
}
#endif

namespace planb::whisper::detail {
namespace {

using Context = std::unique_ptr<whisper_context, decltype(&whisper_free)>;
using State = std::unique_ptr<whisper_state, decltype(&whisper_free_state)>;
constexpr std::size_t minimum_window = 1920;

std::string require_device(WhisperCppDevice device, int gpu_index) {
    if (device == WhisperCppDevice::cpu)
        return "CPU";
    if (gpu_index < 0)
        throw std::invalid_argument("whisper.cpp GPU index cannot be negative");
    const auto mode = device == WhisperCppDevice::metal ? "Metal" : "Vulkan";
    int ordinal = 0;
    for (std::size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        const auto candidate = ggml_backend_dev_get(i);
        const auto kind = ggml_backend_dev_type(candidate);
        if (kind != GGML_BACKEND_DEVICE_TYPE_GPU && kind != GGML_BACKEND_DEVICE_TYPE_IGPU)
            continue;
        if (ordinal++ == gpu_index)
            return std::string(mode) + ":" + ggml_backend_dev_name(candidate);
    }
    throw std::runtime_error(std::string("Requested whisper.cpp ") + mode + " GPU is not visible");
}

Context load_context(const std::filesystem::path& model, int gpu_index, bool gpu) {
    std::ifstream input(model, std::ios::binary);
    if (!input)
        throw std::runtime_error("Cannot open the selected GGML model");
    whisper_model_loader source{
        &input,
        [](void* opaque, void* buffer, std::size_t bytes) -> std::size_t {
            if (bytes > static_cast<std::size_t>(std::numeric_limits<std::streamsize>::max()))
                return 0;
            auto& stream = *static_cast<std::ifstream*>(opaque);
            stream.read(static_cast<char*>(buffer), static_cast<std::streamsize>(bytes));
            return static_cast<std::size_t>(stream.gcount());
        },
        [](void* opaque) { return static_cast<std::ifstream*>(opaque)->eof(); },
        [](void*) {}
    };
    auto params = whisper_context_default_params();
    params.use_gpu = gpu;
    params.gpu_device = gpu_index;
    return Context(whisper_init_with_params_no_state(&source, params), whisper_free);
}

class CppFile final : public FileBackend {
public:
    CppFile(whisper_context& context, State state) : context_(context), state_(std::move(state)) {}

    Result transcribe(std::span<const float> pcm, double,
        const std::string& language, std::stop_token stop) override {
        if (language != "auto" && whisper_lang_id(language.c_str()) < 0)
            throw std::invalid_argument("Unsupported whisper.cpp language code");
        auto params = whisper_full_default_params(WHISPER_SAMPLING_GREEDY);
        params.translate = false;
        params.no_timestamps = false;
        params.single_segment = false;
        params.token_timestamps = false;
        params.no_context = true;
        params.n_max_text_ctx = 0;
        params.initial_prompt = nullptr;
        params.carry_initial_prompt = false;
        params.prompt_tokens = nullptr;
        params.prompt_n_tokens = 0;
        params.language = language.c_str();
        params.detect_language = false;
        params.vad = false;
        params.offset_ms = 0;
        params.duration_ms = 0;
        params.print_special = false;
        params.print_progress = false;
        params.print_realtime = false;
        params.print_timestamps = false;
        params.abort_callback_user_data = &stop;
        params.abort_callback = [](void* token) noexcept {
            return static_cast<const std::stop_token*>(token)->stop_requested();
        };
        params.encoder_begin_callback_user_data = &stop;
        params.encoder_begin_callback = [](whisper_context*, whisper_state*, void* token) noexcept {
            return !static_cast<const std::stop_token*>(token)->stop_requested();
        };
        const int status = whisper_full_with_state(&context_, state_.get(), params,
            pcm.data(), static_cast<int>(pcm.size()));
        // The shared caller maps a stop request to Cancelled and drops all
        // output, including results returned with success by the C API.
        if (stop.stop_requested())
            return {};
        if (status != 0)
            throw std::runtime_error("whisper.cpp inference failed: " + std::to_string(status));
        Result result;
        const int count = whisper_full_n_segments_from_state(state_.get());
        if (count < 0 || static_cast<std::size_t>(count) > max_segments)
            throw std::runtime_error("whisper.cpp returned an invalid segment count");
        result.segments.reserve(static_cast<std::size_t>(count));
        for (int i = 0; i < count; ++i) {
            const auto* text = whisper_full_get_segment_text_from_state(state_.get(), i);
            if (!text)
                throw std::runtime_error("whisper.cpp returned a null segment");
            const auto remaining = max_text_bytes - result.text.size();
            std::size_t length = 0;
            while (length < remaining && text[length] != '\0')
                ++length;
            if (length == remaining)
                throw std::runtime_error("whisper.cpp returned too much text");
            result.text.append(text, length);
            result.text.push_back(' ');
            result.segments.push_back({
                whisper_full_get_segment_t0_from_state(state_.get(), i) / 100.0,
                whisper_full_get_segment_t1_from_state(state_.get(), i) / 100.0,
                std::string(text, length)
            });
        }
        return result;
    }

private:
    whisper_context& context_;
    State state_;
};

class CppBatch final : public BatchBackend {
public:
    CppBatch(const WhisperCppOptions& options, std::stop_token stop)
        : identity_{Backend::whisper_cpp, require_device(options.device, options.gpu_index), options.model},
          context_(nullptr, whisper_free), first_file_(nullptr, whisper_free_state) {
        if (stop.stop_requested())
            return;
        const bool gpu = options.device != WhisperCppDevice::cpu;
        context_ = load_context(options.model, options.gpu_index, gpu);
        if (!context_)
            throw std::runtime_error("whisper.cpp could not initialize the selected GGML model");
        if (gpu && !stop.stop_requested())
            first_file_ = make_state();
    }

    Identity identity() const override { return identity_; }
    std::size_t minimum_samples() const noexcept override { return minimum_window; }

    std::unique_ptr<FileBackend> open_file(std::stop_token) override {
        auto state = first_file_ ? std::move(first_file_) : make_state();
        return std::make_unique<CppFile>(*context_, std::move(state));
    }

private:
    State make_state() {
        State state(whisper_init_state(context_.get()), whisper_free_state);
        if (!state)
            throw std::runtime_error("whisper.cpp could not initialize state on the selected device");
        return state;
    }

    Identity identity_;
    Context context_;
    State first_file_;
};

} // namespace

std::unique_ptr<BatchBackend> make_whisper_cpp(const WhisperCppOptions& options, std::stop_token stop) {
    if (!std::filesystem::is_regular_file(options.model))
        throw std::invalid_argument("whisper.cpp requires a selected local GGML file");
    return std::make_unique<CppBatch>(options, stop);
}

} // namespace planb::whisper::detail
