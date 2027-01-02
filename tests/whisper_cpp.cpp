// Copyright (C) 2026-2027 Denis Roio, Plan B foundation
// SPDX-License-Identifier: GPL-3.0-or-later

#include "whisper_native.hpp"

#include <ggml-backend.h>
#include <whisper.h>

#include <array>
#include <fstream>
#include <iostream>

namespace pb = planb::whisper;

struct whisper_context {};
struct whisper_state { whisper_context* owner; int number; };
struct ggml_backend_device { const char* name; enum ggml_backend_dev_type type; };

namespace {
struct Fixture {
    std::vector<std::string> events;
    std::vector<float> pcm;
    std::string language;
    std::stop_source* stop_during_setup = nullptr;
    std::stop_source* stop_during_generate = nullptr;
    bool gpu = false;
    int files = 0;
    int segment_reads = 0;
} fixture;

void require(bool condition, const char* message) {
    if (!condition)
        throw std::logic_error(message);
}

template<typename Error, typename Call>
void require_error(Call call, const char* message) {
    try {
        call();
    } catch (const Error&) {
        return;
    }
    throw std::logic_error(message);
}

pb::Batch open_fixture(const pb::WhisperCppOptions& options, std::stop_token stop = {}) {
    return pb::Batch([&](std::stop_token token) { return pb::detail::make_whisper_cpp(options, token); }, stop);
}

ggml_backend_device devices[]{{"cpu", GGML_BACKEND_DEVICE_TYPE_CPU}, {"synthetic-gpu", GGML_BACKEND_DEVICE_TYPE_GPU}};
} // namespace

// Link the real C++ adapter to these native ABI stubs. The stubs use only the
// synthetic fixture bytes and never initialize Whisper or perform inference.
size_t ggml_backend_dev_count() { return std::size(devices); }
ggml_backend_dev_t ggml_backend_dev_get(size_t index) { return &devices[index]; }
enum ggml_backend_dev_type ggml_backend_dev_type(ggml_backend_dev_t device) { return device->type; }
const char* ggml_backend_dev_name(ggml_backend_dev_t device) { return device->name; }

whisper_context_params whisper_context_default_params() {
    whisper_context_params result{};
    result.use_gpu = true;
    return result;
}

whisper_context* whisper_init_with_params_no_state(whisper_model_loader* loader, whisper_context_params params) {
    require(params.use_gpu == fixture.gpu && params.gpu_device == 0, "requested CPU/GPU reaches native setup");
    std::array<char, 4> value{};
    require(loader->read(loader->context, value.data(), value.size()) == value.size() &&
        std::string_view(value.data(), value.size()) == "stub", "selected fixture path reaches the native reader");
    loader->close(loader->context);
    fixture.events.push_back("load");
    if (fixture.stop_during_setup)
        fixture.stop_during_setup->request_stop();
    return new whisper_context;
}

void whisper_free(whisper_context* ctx) {
    fixture.events.push_back("unload");
    delete ctx;
}

whisper_state* whisper_init_state(whisper_context* ctx) {
    const int number = ++fixture.files;
    fixture.events.push_back("open-" + std::to_string(number));
    return new whisper_state{ctx, number};
}

void whisper_free_state(whisper_state* state) {
    fixture.events.push_back("close-" + std::to_string(state->number));
    delete state;
}

int whisper_lang_id(const char* language) { return std::string_view(language) == "fr" ? 1 : -1; }

whisper_full_params whisper_full_default_params(enum whisper_sampling_strategy strategy) {
    require(strategy == WHISPER_SAMPLING_GREEDY, "unexpected sampling strategy");
    whisper_full_params result{};
    result.translate = true;
    result.vad = true;
    result.no_timestamps = true;
    result.detect_language = true;
    result.offset_ms = 31;
    result.duration_ms = 42;
    return result;
}

int whisper_full_with_state(whisper_context* ctx, whisper_state* state, whisper_full_params params,
    const float* pcm, int samples) {
    require(state->owner == ctx, "native per-file state belongs to this batch");
    require(params.no_context && params.offset_ms == 0 && params.duration_ms == 0 &&
        !params.translate && !params.vad && !params.no_timestamps && !params.detect_language,
        "native settings must request transcribe-only independent timestamped windows");
    require(params.encoder_begin_callback(ctx, state, params.encoder_begin_callback_user_data) &&
        !params.abort_callback(params.abort_callback_user_data), "callbacks allow work before a stop");
    fixture.events.push_back("generate-" + std::to_string(state->number));
    fixture.pcm.assign(pcm, pcm + samples);
    fixture.language = params.language;
    if (fixture.stop_during_generate) {
        fixture.stop_during_generate->request_stop();
        require(!params.encoder_begin_callback(ctx, state, params.encoder_begin_callback_user_data) &&
            params.abort_callback(params.abort_callback_user_data), "both native abort paths see the same stop");
    }
    // A native call can return success even when callbacks cancelled it.
    return 0;
}

int whisper_full_n_segments_from_state(whisper_state*) {
    ++fixture.segment_reads;
    return 1;
}

std::int64_t whisper_full_get_segment_t0_from_state(whisper_state*, int) { return 25; }
std::int64_t whisper_full_get_segment_t1_from_state(whisper_state*, int) { return 75; }
const char* whisper_full_get_segment_text_from_state(whisper_state*, int) { return " Bonjour"; }

int main(int argc, char** argv) {
    try {
        require(argc == 2, "expected a fixture destination");
        const auto model = std::filesystem::path(argv[1]);
        std::ofstream(model, std::ios::binary) << "stub";
        const pb::WhisperCppOptions options{model};
        const float input[] = {0.25F};
        {
            auto batch = open_fixture(options);
            require(batch.identity().device == "CPU", "report actual CPU setup");
            {
                auto file = batch.open_file();
                require_error<std::invalid_argument>([&] { (void)file.transcribe({input, 2., 1.}, {"zz"}); },
                    "native language validation must refuse an unknown language");
                const auto words = file.transcribe({input, 2., 1.}, {"<|fr|>"});
                require(fixture.language == "fr" && fixture.pcm.size() == 1920 &&
                    fixture.pcm.front() == 0.25F && fixture.pcm.back() == 0.F,
                    "native ABI receives normalized language and the padded PCM without changing caller samples");
                require(words.cues.size() == 1 && words.cues.front().start_seconds == 2.25 &&
                    words.cues.front().end_seconds == 2.75 && words.text == " Bonjour ",
                    "convert native centiseconds once and preserve bounded text");
                const auto tail = file.transcribe({input, 3., 1. / pb::sample_rate});
                require(tail.cues.empty() && tail.source_end_seconds == 3. + 1. / pb::sample_rate,
                    "padded audio must not extend the source timeline");
            }
            auto next = batch.open_file();
            std::stop_source stop;
            fixture.stop_during_generate = &stop;
            const auto prior_reads = fixture.segment_reads;
            require_error<pb::Cancelled>([&] { (void)next.transcribe({input, 2., 1.}, {}, stop.get_token()); },
                "stop during native generation discards partial results");
            fixture.stop_during_generate = nullptr;
            require(prior_reads == fixture.segment_reads, "do not retrieve segments after native abort");
        }
        require(fixture.events == std::vector<std::string>{"load", "open-1", "generate-1", "generate-1",
            "close-1", "open-2", "generate-2", "close-2", "unload"}, "release file state before the batch model");

        std::stop_source setup_stop;
        fixture.stop_during_setup = &setup_stop;
        require_error<pb::Cancelled>([&] { (void)open_fixture(options, setup_stop.get_token()); },
            "stop during synchronous setup discards a late native context");
        fixture.stop_during_setup = nullptr;
        require(fixture.events.back() == "unload" && fixture.files == 2,
            "cancelled native context is released before allocating file state");

        fixture.gpu = true;
        {
            auto gpu = open_fixture({model, pb::WhisperCppDevice::vulkan});
            require(gpu.identity().device == "Vulkan:synthetic-gpu" && fixture.files == 3,
                "admit the requested GPU before returning the identity");
            auto file = gpu.open_file();
            require(fixture.files == 3, "use the validated unused state for the first file");
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
