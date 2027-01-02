// Copyright (C) 2027 Denis Roio, Plan B foundation
// SPDX-License-Identifier: GPL-3.0-or-later

#include "whisper_onnx.hpp"
#include "whisper_onnx_frontend.hpp"

#include <planb/onnx.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <fstream>
#include <iostream>

namespace {
namespace fs = std::filesystem;
namespace whisper = planb::whisper;
namespace detail = planb::whisper::detail;
using Token = std::int64_t;

void require(bool condition, const char* message) {
    if (!condition)
        throw std::runtime_error(message);
}

template<class Error, class Call>
void require_error(Call call, const char* message) {
    try {
        call();
    } catch (const Error&) {
        return;
    }
    throw std::runtime_error(message);
}

void write(const fs::path& path, std::string_view contents) {
    std::ofstream output(path, std::ios::binary);
    output.write(contents.data(), static_cast<std::streamsize>(contents.size()));
    output.close();
    require(static_cast<bool>(output), "Could not write an ONNX speech fixture");
}

// Protobuf fixtures use only standard ONNX operators and contain test constants.
std::string varint(std::uint64_t value) {
    std::string result;
    while (value > 127) {
        result += static_cast<char>((value & 127) | 128);
        value >>= 7;
    }
    return result + static_cast<char>(value);
}

std::string integer(unsigned field, std::uint64_t value) { return varint(field << 3) + varint(value); }

std::string bytes(unsigned field, std::string_view value) {
    return varint((field << 3) | 2) + varint(value.size()) + std::string(value);
}

std::string node(std::string_view operation, std::initializer_list<std::string_view> inputs,
    std::string_view output, std::string attributes = {}) {
    std::string fields;
    for (auto input : inputs)
        fields += bytes(1, input);
    return bytes(1, fields + bytes(2, output) + bytes(4, operation) + attributes);
}

std::string axis(std::string_view name, unsigned value) {
    return bytes(5, bytes(1, name) + integer(3, value) + integer(20, 2));
}

std::string value_info(unsigned field, std::string_view name, unsigned type, std::span<const Token> dimensions) {
    std::string shape;
    for (std::size_t i = 0; i < dimensions.size(); ++i)
        shape += bytes(1, dimensions[i] < 0 ? bytes(2, std::string(name) + "_" + std::to_string(i)) :
            integer(1, dimensions[i]));
    return bytes(field, bytes(1, name) + bytes(2, bytes(1, integer(1, type) + bytes(2, shape))));
}

std::string integers(std::string_view name, std::span<const Token> values, bool scalar = false) {
    std::string tensor = integer(2, 7) + bytes(8, name);
    if (!scalar)
        tensor += integer(1, values.size());
    for (const auto value : values)
        tensor += integer(7, value);
    return bytes(5, tensor);
}

std::string floats(std::string_view name, std::span<const float> values, bool scalar = false) {
    std::string tensor = integer(2, 1) + bytes(8, name);
    if (!scalar)
        tensor += integer(1, values.size());
    for (float value : values) {
        const auto bits = std::bit_cast<std::uint32_t>(value);
        tensor += varint((4 << 3) | 5);
        for (int i = 0; i < 32; i += 8)
            tensor += static_cast<char>((bits >> i) & 255);
    }
    return bytes(5, tensor);
}

std::string metadata(std::string_view key, std::string_view value) {
    return bytes(14, bytes(1, key) + bytes(2, value));
}

std::string model(const std::string& graph, const std::string& properties = {}) {
    return integer(1, 8) + bytes(7, bytes(2, "whisper-fixture") + graph) + bytes(8, integer(2, 13)) + properties;
}

constexpr Token eot = 50257;
constexpr Token sot = 50258;
constexpr Token english = 50259;
constexpr Token japanese = 50260;

std::string encoder(const detail::OnnxWhisperModelInfo& spec, bool english_only) {
    std::string language_codes = "en,ja";
    std::string language_tokens = "50259,50260";
    for (Token i = 2; i < spec.language_count; ++i) {
        language_codes += ',' + std::string{"z"} + static_cast<char>('a' + i / 26) +
            static_cast<char>('a' + i % 26);
        language_tokens += ',' + std::to_string(english + i);
    }
    const Token transcribe = english + spec.language_count + 1;
    const std::array<Token, 4> cross{4, 1, 1500, spec.decoder_width};
    return model(
        integers("cross_shape", cross) +
        value_info(11, "mel", 1, std::array<Token, 3>{-1, spec.mel_bins, -1}) +
        value_info(12, "n_layer_cross_k", 1, cross) +
        value_info(12, "n_layer_cross_v", 1, cross) +
        node("ConstantOfShape", {"cross_shape"}, "zeros") +
        node("ReduceMax", {"mel"}, "mel_peak", axis("keepdims", 0)) +
        node("Add", {"zeros", "mel_peak"}, "n_layer_cross_k") +
        node("Identity", {"n_layer_cross_k"}, "n_layer_cross_v"),
        metadata("model_type", spec.model_type) + metadata("version", spec.layout_version) +
        metadata("is_multilingual", english_only ? "0" : "1") +
        metadata("n_mels", std::to_string(spec.mel_bins)) +
        metadata("n_audio_ctx", "1500") + metadata("n_text_layer", "4") +
        metadata("n_text_ctx", "448") + metadata("n_text_state", std::to_string(spec.decoder_width)) +
        metadata("n_vocab", std::to_string(spec.vocabulary_size)) +
        metadata("sot", "50258") + metadata("eot", "50257") +
        metadata("transcribe", std::to_string(transcribe)) +
        metadata("no_speech", std::to_string(transcribe + 3)) +
        metadata("no_timestamps", std::to_string(transcribe + 4)) +
        metadata("all_language_codes", language_codes) + metadata("all_language_tokens", language_tokens) +
        metadata("non_speech_tokens", "4,5"));
}

std::string decoder(const detail::OnnxWhisperModelInfo& spec, std::string_view kind) {
    const Token first_timestamp = spec.vocabulary_size - 1501;
    const Token transcribe = first_timestamp - 5;
    std::vector<Token> emitted(448, eot);
    emitted[0] = first_timestamp;
    emitted[3] = 0;
    emitted[4] = 1;
    emitted[5] = 2;
    emitted[6] = 0;
    emitted[7] = first_timestamp + 3;
    emitted[8] = first_timestamp + 3;
    emitted[9] = 0;
    emitted[10] = first_timestamp + 5;
    if (kind == "limit")
        std::fill(emitted.begin() + 3, emitted.end(), 0);
    if (kind == "quiet") {
        emitted[3] = 0;
        emitted[4] = first_timestamp + 3;
        emitted[5] = eot;
    }

    const std::array<Token, 4> self_shape{4, -1, 448, spec.decoder_width};
    const std::array<Token, 4> cross_shape{4, -1, -1, spec.decoder_width};
    std::string fixtures =
        integers("script", emitted) +
        integers("vocab", std::array{spec.vocabulary_size}, true) +
        integers("japanese", std::array{kind == "quiet" ? transcribe + 3 : japanese}, true) +
        integers("prompt", std::array{sot + japanese + transcribe}, true) +
        integers("wrong_prompt_stamp", std::array{first_timestamp + 10}, true) +
        integers("zero", std::array<Token, 1>{0}, true) +
        integers("two", std::array<Token, 1>{2}, true) +
        integers("seq_axis", std::array<Token, 1>{1}) +
        floats("logit_levels", std::array{-100.F, 100.F}) +
        floats("language_levels", std::array{0.F, kind == "quiet" ? 300.F : 50.F}) +
        floats("increment", std::array{1.F}, true) +
        floats("mel_threshold", std::array{0.F}, true) +
        value_info(11, "tokens", 7, std::array<Token, 2>{-1, -1}) +
        value_info(11, "in_n_layer_self_k_cache", 1, self_shape) +
        value_info(11, "in_n_layer_self_v_cache", 1, self_shape) +
        value_info(11, "n_layer_cross_k", 1, cross_shape) +
        value_info(11, "n_layer_cross_v", 1, cross_shape) +
        value_info(11, "offset", 7, std::array<Token, 1>{1}) +
        value_info(12, "logits", 1, std::array<Token, 3>{-1, -1, kind == "malformed" ? -1 : spec.vocabulary_size}) +
        value_info(12, "out_n_layer_self_k_cache", 1, self_shape) +
        value_info(12, "out_n_layer_self_v_cache", 1, self_shape) +
        node("Shape", {"tokens"}, "tokens_shape") +
        node("Gather", {"script", "offset"}, "next") +
        node("Equal", {"offset", "zero"}, "prefill") +
        node("ReduceSum", {"tokens", "seq_axis"}, "prompt_sum", axis("keepdims", 0)) +
        node("Equal", {"prompt_sum", "prompt"}, "prompt_ok") +
        node("Not", {"prompt_ok"}, "wrong_prompt") +
        node("And", {"prefill", "wrong_prompt"}, "wrong_prefill") +
        node("Where", {"wrong_prefill", "wrong_prompt_stamp", "next"}, "prompt_checked") +
        // Cache at offset 0 must be fresh. On cached calls the value is offset-2.
        node("Sub", {"offset", "two"}, "cache_offset") +
        node("Where", {"prefill", "zero", "cache_offset"}, "expected_cache") +
        node("ReduceMax", {"in_n_layer_self_k_cache"}, "cache_max", axis("keepdims", 0)) +
        node("Cast", {"cache_max"}, "cache_int", axis("to", 7)) +
        node("Equal", {"cache_int", "expected_cache"}, "cache_ok") +
        node("ReduceMax", {"n_layer_cross_k"}, "cross_peak", axis("keepdims", 0)) +
        node(kind == "quiet" ? "Less" : "Greater", {"cross_peak", "mel_threshold"}, "mel_ok") +
        node("And", {"cache_ok", "mel_ok"}, "state_ok") +
        node("Where", {"state_ok", "prompt_checked", "wrong_prompt_stamp"}, "selected") +
        node("Expand", {"selected", "tokens_shape"}, "selected_indices") +
        node("Expand", {"japanese", "tokens_shape"}, "language_indices") +
        node("Add", {"in_n_layer_self_k_cache", "increment"}, "out_n_layer_self_k_cache") +
        node("Add", {"in_n_layer_self_v_cache", "increment"}, "out_n_layer_self_v_cache");
    const auto depth = kind == "malformed" ? "malformed_depth" : "vocab";
    if (kind == "malformed")
        fixtures += node("ReduceSum", {"offset"}, "offset_scalar", axis("keepdims", 0)) +
            node("Add", {"vocab", "offset_scalar"}, depth);
    fixtures += node("OneHot", {"selected_indices", depth, "logit_levels"}, "frozen_logits") +
        node("OneHot", {"language_indices", depth, "language_levels"}, "language_logits");
    const auto text_logits = kind == "quiet" ? "quiet_logits" : "frozen_logits";
    if (kind == "quiet") {
        // The first lexical token is low confidence. The remaining scripted
        // logits would complete "H" unless the initial no-speech score is used.
        fixtures += integers("three", std::array<Token, 1>{3}, true) +
            floats("quiet_levels", std::array{0.F, 1.F}) +
            node("Equal", {"offset", "three"}, "first_text") +
            node("OneHot", {"selected_indices", depth, "quiet_levels"}, "uncertain") +
            node("Where", {"first_text", "uncertain", "frozen_logits"}, text_logits);
    }
    fixtures += node("Add", {text_logits, "language_logits"}, "logits");
    return model(fixtures);
}

void generate(const fs::path& root) {
    for (const auto kind : {"turbo", "tiny", "malformed", "limit", "foreign", "quiet"}) {
        const auto tier = std::string_view(kind) == "turbo" ? whisper::OnnxTier::turbo : whisper::OnnxTier::tiny;
        const auto& spec = detail::onnx_whisper_profile(tier).model;
        const auto model_path = root / "model" / kind;
        fs::create_directories(model_path);
        write(model_path / "encoder.onnx", encoder(spec, std::string_view(kind) == "foreign"));
        write(model_path / "decoder.onnx", decoder(spec, kind));
        std::string tokens = "SA== 0\n4w== 1\ngYI= 2\n";
        for (Token i = 3; i < eot - 1; ++i)
            tokens += "IQ== " + std::to_string(i) + "\n";
        tokens += "= 50256\n";
        write(model_path / "tokens.txt", tokens);
    }
}

// Request stop after real ORT decoding while File still owns the
// unpublished result. The next call exercises the same runtime and cache reset.
class StopAfterWindow final : public whisper::FileBackend {
public:
    StopAfterWindow(std::unique_ptr<whisper::FileBackend> backend, std::stop_source& stop)
        : backend_(std::move(backend)), stop_(stop) {}

    whisper::Result transcribe(std::span<const float> pcm, double duration, const std::string& language,
        std::stop_token token) override {
        auto result = backend_->transcribe(pcm, duration, language, token);
        stop_.request_stop();
        return result;
    }

private:
    std::unique_ptr<whisper::FileBackend> backend_;
    std::stop_source& stop_;
};

class StopAfterWindowBatch final : public whisper::BatchBackend {
public:
    StopAfterWindowBatch(std::unique_ptr<whisper::BatchBackend> backend, std::stop_source& stop)
        : backend_(std::move(backend)), stop_(stop) {}

    whisper::Identity identity() const override { return backend_->identity(); }
    std::size_t minimum_samples() const noexcept override { return backend_->minimum_samples(); }
    std::unique_ptr<whisper::FileBackend> open_file(std::stop_token token) override {
        return std::make_unique<StopAfterWindow>(backend_->open_file(token), stop_);
    }

private:
    std::unique_ptr<whisper::BatchBackend> backend_;
    std::stop_source& stop_;
};

whisper::Batch open_fixture(const fs::path& runtime, const fs::path& root, std::string_view kind,
    const planb_llm_session_options* provider = nullptr,
    std::function<void(const planb_llm_selection&, const planb_llm_selection&)> observe = {},
    std::stop_token setup_stop = {}, std::stop_source* late_stop = nullptr) {
    const auto tier = kind == "turbo" ? whisper::OnnxTier::turbo : whisper::OnnxTier::tiny;
    auto profile = detail::onnx_whisper_profile(tier);
    const auto dir = root / "model" / std::string(kind);
    const whisper::OnnxOptions options{runtime, dir, tier, provider, std::move(observe)};
    profile.manifest.files.clear();
    for (const auto name : {"encoder.onnx", "decoder.onnx", "tokens.txt"}) {
        std::ifstream digest(dir / (std::string(name) + ".sha256"));
        std::string sha256;
        digest >> sha256;
        require(sha256.size() == 64, "Missing generated ONNX fixture digest");
        profile.manifest.files.push_back({name, fs::file_size(dir / name), std::move(sha256)});
    }
    return whisper::Batch([&](std::stop_token stop) -> std::unique_ptr<whisper::BatchBackend> {
        auto backend = detail::make_onnx_whisper(options, profile, stop);
        if (late_stop)
            return std::make_unique<StopAfterWindowBatch>(std::move(backend), *late_stop);
        return backend;
    }, setup_stop);
}

const std::array<float, 16> impulse{0.25F};
const whisper::Window window{impulse, 7.0, 0.1};
const whisper::Options japanese_options{"<|ja|>"};

void check_cues(const whisper::CueBatch& result) {
    require(result.text == "H\xe3\x81\x82HH", "UTF-8 reconstruction or repeated tokens changed");
    require(result.cues.size() == 2, "Expected two timestamped segments");
    require(result.cues[0].text == "H\xe3\x81\x82H" && result.cues[1].text == "H",
        "Segment text boundaries changed");
    require(result.cues[0].start_seconds == 7.0 && std::abs(result.cues[0].end_seconds - 7.06) < 1e-8 &&
        std::abs(result.cues[1].start_seconds - 7.06) < 1e-8 &&
        std::abs(result.cues[1].end_seconds - 7.1) < 1e-8 &&
        std::abs(result.source_end_seconds - 7.1) < 1e-8, "Absolute timestamp or source checkpoint changed");
}

void frontend() {
    for (const auto mel_bins : {80, 128}) {
        const detail::OnnxWhisperFrontend frontend(mel_bins);
        const auto silence = frontend.extract({}, {});
        require(silence.size() == static_cast<std::size_t>(mel_bins) * 3000 &&
            std::ranges::all_of(silence, [](float value) { return value == -1.5F; }),
            "Whisper silence log-Mel baseline changed");
        const auto impulse_mel = frontend.extract(impulse, {});
        const auto first_bin = mel_bins == 80 ? 0.29785661F : 0.22209741F;
        const auto second_frame = mel_bins == 80 ? -0.21216102F : -0.28792022F;
        require(std::abs(impulse_mel[0] - first_bin) < 1e-5F &&
            std::abs(impulse_mel[1] - second_frame) < 1e-5F, "Whisper Slaney impulse reference changed");
        require(impulse_mel[0] > impulse_mel[1] && impulse_mel[1] > impulse_mel[2],
            "Whisper centered Hann or hop behavior changed");
        require(impulse_mel[2] == impulse_mel[2999], "Expected right-padded Mel frames");
    }
}
} // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 3 && std::string_view(argv[1]) == "generate") {
            generate(argv[2]);
            return 0;
        }
        require(argc == 4, "Expected ONNX speech fixture case, runtime and root");
        const std::string_view test = argv[1];
        const fs::path runtime = argv[2], root = argv[3];
        require(whisper::available(whisper::Backend::onnx), "Missing ONNX Whisper backend");
        if (test == "turbo" || test == "tiny") {
            auto batch = open_fixture(runtime, root, test);
            require(batch.identity().backend == whisper::Backend::onnx && batch.identity().device == "CPU",
                "Unexpected admitted ONNX Whisper identity");
            auto file = batch.open_file();
            check_cues(file.transcribe(window, japanese_options));
            check_cues(file.transcribe(window)); // Auto language and a fresh cache for the repeated window.
            check_cues(batch.open_file().transcribe(window, japanese_options));
            require_error<std::invalid_argument>([&] { (void)file.transcribe(window, {"xx"}); },
                "Accepted an unsupported language");
        } else if (test == "limit") {
            auto file = open_fixture(runtime, root, "limit").open_file();
            const auto limited = file.transcribe(window, japanese_options);
            require(limited.text == std::string(223, 'H') && limited.cues.size() == 1,
                "Greedy ONNX Whisper token budget or tail handling changed");
        } else if (test == "silence") {
            auto file = open_fixture(runtime, root, "quiet").open_file();
            const auto gated = file.transcribe({{}, window.start_seconds, window.duration_seconds});
            require(gated.text.empty() && gated.cues.empty() && gated.source_end_seconds == 7.1,
                "Silent source window must advance without cues");
            const std::array<float, 1> silence{0.F};
            const auto decoded = file.transcribe({silence, window.start_seconds, window.duration_seconds},
                japanese_options);
            require(decoded.text.empty() && decoded.cues.empty(), "Silence generated text");
        } else if (test == "malformed") {
            require_error<whisper::OnnxInitializationError>([&] { (void)open_fixture(runtime, root, "foreign"); },
                "Accepted an incompatible ONNX Whisper language family");
            auto file = open_fixture(runtime, root, "malformed").open_file();
            try {
                (void)file.transcribe(window, japanese_options);
                throw std::runtime_error("Accepted malformed ONNX Whisper logits");
            } catch (const planb::onnx::Error& error) {
                require(error.status() == PLANB_LLM_INFERENCE_ERROR, "Incorrect inference error status");
            }
        } else if (test == "fallback") {
            auto provider = planb_llm_session_options{sizeof(planb_llm_session_options), PLANB_LLM_ONNX_HARDWARE,
                nullptr, 0, 0};
            bool observed = false;
            auto batch = open_fixture(runtime, root, "tiny", &provider, [&](const auto& encoder, const auto& decoder) {
                observed = true;
                for (const auto selection : {encoder, decoder})
                    require(selection.requested == PLANB_LLM_ONNX_HARDWARE && selection.device == PLANB_LLM_DEVICE_CPU &&
                        selection.reason != PLANB_LLM_CPU_REQUESTED && (selection.phases & PLANB_LLM_PHASE_READY),
                        "ONNX Whisper fallback did not report the admitted CPU session");
            });
            require(observed && batch.identity().device == "CPU", "Missing CPU fallback identity");
            check_cues(batch.open_file().transcribe(window, japanese_options));
            provider.mode = PLANB_LLM_ONNX_FORCE_GPU;
            require_error<whisper::OnnxInitializationError>([&] { (void)open_fixture(runtime, root, "tiny", &provider); },
                "A forced accelerator silently fell back");
        } else if (test == "cancellation") {
            std::stop_source setup_stop;
            require_error<whisper::Cancelled>([&] {
                (void)open_fixture(runtime, root, "tiny", nullptr,
                    [&](const auto&, const auto&) { setup_stop.request_stop(); }, setup_stop.get_token());
            }, "A stop after actual graph admission published the batch");
            std::stop_source late_stop;
            auto batch = open_fixture(runtime, root, "tiny", nullptr, {}, {}, &late_stop);
            auto file = batch.open_file();
            require_error<whisper::Cancelled>([&] { (void)file.transcribe(window, japanese_options, late_stop.get_token()); },
                "Cancelled window returned output");
            require(late_stop.stop_requested(), "Synthetic decoder did not reach the late-stop boundary");
            require_error<whisper::Cancelled>([&] { (void)whisper::open(whisper::OnnxOptions{}, late_stop.get_token()); },
                "Cancelled setup was not classified as cancellation");
            check_cues(file.transcribe(window, japanese_options));
        } else if (test == "frontend") {
            frontend();
        } else {
            throw std::runtime_error("Unknown ONNX speech fixture case");
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
