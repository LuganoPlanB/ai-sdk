// Copyright (C) 2026-2027 Denis Roio, Plan B foundation
// SPDX-License-Identifier: GPL-3.0-or-later

#include "whisper_openvino.hpp"

#include <nlohmann/json.hpp>
#include <openvino/genai/version.hpp>
#include <openvino/genai/whisper_pipeline.hpp>
#include <openvino/openvino.hpp>
#include <openvino/runtime/intel_npu/properties.hpp>

#include <algorithm>
#include <fstream>
#include <utility>

namespace planb::whisper::detail {
namespace {

constexpr std::string_view ir_files[] = {
    "openvino_encoder_model.xml", "openvino_encoder_model.bin",
    "openvino_decoder_model.xml", "openvino_decoder_model.bin",
    "openvino_tokenizer.xml", "openvino_tokenizer.bin",
    "openvino_detokenizer.xml", "openvino_detokenizer.bin", "config.json", "generation_config.json"
};

std::size_t minimum_fft_samples(const std::filesystem::path& model) {
    constexpr std::size_t default_fft = 400;
    constexpr std::size_t max_config_bytes = 64 * 1024;
    const auto config = model / "preprocessor_config.json";
    if (!std::filesystem::exists(config))
        return default_fft / 2 + 1;
    std::ifstream input(config, std::ios::binary);
    if (!input)
        throw std::runtime_error("Cannot open the Whisper preprocessor configuration");
    std::string bytes(max_config_bytes + 1, '\0');
    input.read(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    if (!input.eof() || input.bad())
        throw std::runtime_error("Cannot read the bounded Whisper preprocessor configuration");
    bytes.resize(static_cast<std::size_t>(input.gcount()));
    const auto json = nlohmann::json::parse(bytes);
    if (!json.is_object())
        throw std::invalid_argument("Invalid Whisper preprocessor configuration");
    const auto fft = json.find("n_fft");
    if (fft == json.end() || fft->is_null())
        return default_fft / 2 + 1;
    if (!fft->is_number())
        throw std::invalid_argument("Whisper n_fft must be numeric");
    const auto size = fft->get<double>();
    if (!(size >= 1 && size < 2 * max_window_samples))
        throw std::invalid_argument("Whisper n_fft exceeds the supported window");
    return static_cast<std::size_t>(size) / 2 + 1;
}

class GenAiFile final : public FileBackend {
    class CancellationStreamer final : public ov::genai::StreamerBase {
    public:
        explicit CancellationStreamer(std::stop_token stop) : stop_(stop) {}
        ov::genai::StreamingStatus write(std::int64_t) override { return status(); }
        ov::genai::StreamingStatus write(const std::vector<std::int64_t>&) override { return status(); }
        void end() override {}
    private:
        ov::genai::StreamingStatus status() const noexcept {
            return stop_.stop_requested() ? ov::genai::StreamingStatus::CANCEL : ov::genai::StreamingStatus::RUNNING;
        }
        std::stop_token stop_;
    };

public:
    explicit GenAiFile(ov::genai::WhisperPipeline& pipe) : pipe_(pipe) {}

    Result transcribe(std::span<const float> pcm, double source_duration,
        const std::string& language, std::stop_token stop) override {
        // Generate owns state for one window. Copy the model defaults and do
        // not propagate language detection or prompts across source windows.
        auto config = pipe_.get_generation_config();
        config.task = "transcribe";
        config.return_timestamps = true;
        config.word_timestamps = false;
        config.initial_prompt.reset();
        config.hotwords.reset();
        config.language.reset();
        if (language != "auto")
            config.language = "<|" + language + "|>";
        auto decoded = pipe_.generate(ov::genai::RawSpeechInput(pcm.begin(), pcm.end()), config,
            std::make_shared<CancellationStreamer>(stop));
        if (stop.stop_requested())
            throw Cancelled();
        Result result;
        if (!decoded.texts.empty()) {
            if (decoded.texts.size() != 1 || decoded.texts.front().size() > max_text_bytes)
                throw std::runtime_error("OpenVINO Whisper returned invalid window text");
            result.text = std::move(decoded.texts.front());
        }
        if (!decoded.chunks)
            return result;
        if (decoded.chunks->size() > max_segments)
            throw std::runtime_error("OpenVINO Whisper returned too many segments");
        std::size_t bytes = 0;
        for (auto& chunk : *decoded.chunks) {
            if (chunk.text.size() > max_text_bytes - bytes)
                throw std::runtime_error("OpenVINO Whisper returned too much segment text");
            bytes += chunk.text.size();
            result.segments.push_back({chunk.start_ts, genai_end_seconds(chunk.start_ts, chunk.end_ts,
                source_duration), std::move(chunk.text)});
        }
        return result;
    }

private:
    ov::genai::WhisperPipeline& pipe_;
};

class GenAiBatch final : public BatchBackend {
public:
    GenAiBatch(openvino::Runtime runtime, Identity identity, std::size_t minimum,
        std::unique_ptr<ov::genai::WhisperPipeline> pipe)
        : runtime_(std::move(runtime)), identity_(std::move(identity)), minimum_(minimum), pipe_(std::move(pipe)) {}

    Identity identity() const override { return identity_; }
    std::size_t minimum_samples() const noexcept override { return minimum_; }

    std::unique_ptr<FileBackend> open_file(std::stop_token) override {
        return std::make_unique<GenAiFile>(*pipe_);
    }

private:
    openvino::Runtime runtime_;
    Identity identity_;
    std::size_t minimum_;
    std::unique_ptr<ov::genai::WhisperPipeline> pipe_;
};

} // namespace

double genai_end_seconds(double start, double end, double source_duration) noexcept {
    // GenAI uses -1 when no ending timestamp was predicted. The padded
    // backend length cannot determine the end of that unfinished segment.
    return end == -1 ? std::max(start, source_duration) : end;
}

std::unique_ptr<BatchBackend> select_openvino(const OpenVinoOptions& options,
    const openvino::DeviceQuery& discover, const PipelineFactory& initialize, std::stop_token stop) {
    if (options.profile != OpenVinoProfile::driver && options.profile != OpenVinoProfile::legacy)
        throw std::invalid_argument("Invalid OpenVINO Whisper profile");
    if (!llm::complete_model_export(options.model, ir_files, stop))
        throw std::invalid_argument("OpenVINO Whisper requires a complete existing IR export");
    const auto minimum = minimum_fft_samples(options.model);
    const bool driver = options.profile == OpenVinoProfile::driver;
    std::vector<std::string_view> requested(options.devices.begin(), options.devices.end());
    std::unique_ptr<BatchBackend> batch;
    std::string errors;
    const auto selection = openvino::select({requested, {}, {}, driver, true, true, driver}, discover,
        [&](const openvino::Attempt& choice, std::stop_token token) -> openvino::AttemptResult {
            auto attempt = choice;
            if (!options.cache_root.empty()) {
                attempt.cache = options.cache_root / attempt.requested;
                if (attempt.npu_driver_compiler)
                    attempt.cache /= "driver";
                if (!attempt.static_pipeline && openvino::matches_device(attempt.target, "CPU"))
                    attempt.cache /= "fallback";
                std::filesystem::create_directories(attempt.cache);
            }
            if (options.observe)
                options.observe(attempt, {});
            try {
                batch = initialize(attempt, options.model, minimum, token);
                if (!batch)
                    throw std::runtime_error("no pipeline returned");
                return {openvino::AttemptStatus::selected, {}};
            } catch (const Cancelled&) {
                throw;
            } catch (const openvino::RuntimeError&) {
                throw;
            } catch (const std::filesystem::filesystem_error&) {
                throw;
            } catch (const llm::ModelError&) {
                throw;
            } catch (const std::exception& error) {
                if (token.stop_requested())
                    throw Cancelled();
                if (options.observe)
                    options.observe(attempt, error.what());
                errors += "\n" + attempt.target + (attempt.static_pipeline ? " (static): " : ": ") + error.what();
                return {openvino::AttemptStatus::initialization_failed, {}};
            }
        }, stop);
    if (selection.selected.empty())
        throw std::runtime_error("OpenVINO Whisper could not initialize any requested device" + errors);
    return batch;
}

std::unique_ptr<BatchBackend> make_openvino(const OpenVinoOptions& options, std::stop_token stop) {
    if (!options.runtime)
        throw std::invalid_argument("OpenVINO Whisper requires verified runtime pins");
    openvino::Runtime runtime(*options.runtime, stop);
    runtime.verify_loaded(true);
    runtime.verify_build(ov::get_openvino_version().buildNumber);
    const auto* version = ov::genai::get_version().buildNumber;
    constexpr std::string_view expected = "2026.5.1.0";
    if (!version || !(std::string_view(version) == expected ||
            (std::string_view(version).starts_with(expected) && version[expected.size()] == '-')))
        throw std::runtime_error("OpenVINO Whisper requires the matched GenAI build");
    return select_openvino(options, [&](std::stop_token token) {
        ov::Core core;
        std::vector<openvino::Device> devices;
        for (const auto& id : core.get_available_devices()) {
            if (token.stop_requested())
                throw Cancelled();
            float gops = 0;
            if (options.profile == OpenVinoProfile::driver && openvino::matches_device(id, "GPU")) {
                try {
                    const auto rates = core.get_property(id, ov::device::gops);
                    if (const auto score = rates.find(ov::element::i8); score != rates.end())
                        gops = score->second;
                } catch (const ov::Exception&) {
                    // This optional metric only ranks otherwise visible GPUs.
                }
            }
            devices.push_back({id, gops});
        }
        runtime.verify_loaded(true);
        return devices;
    }, [&](const openvino::Attempt& attempt, const std::filesystem::path& model,
            std::size_t minimum, std::stop_token token) {
        ov::AnyMap properties;
        if (!attempt.cache.empty()) {
            const auto path = attempt.cache.u8string();
            properties.emplace("CACHE_DIR", std::string(path.begin(), path.end()));
        }
        if (attempt.static_pipeline)
            properties.emplace("STATIC_PIPELINE", true);
        if (attempt.npu_driver_compiler)
            properties.emplace(ov::intel_npu::compiler_type(ov::intel_npu::CompilerType::DRIVER));
        if (token.stop_requested())
            throw Cancelled();
        std::unique_ptr<ov::genai::WhisperPipeline> pipe;
        try {
            pipe = std::make_unique<ov::genai::WhisperPipeline>(model, attempt.target, properties);
        } catch (...) {
            runtime.verify_loaded(true);
            throw;
        }
        runtime.verify_loaded(true);
        return std::make_unique<GenAiBatch>(runtime, Identity{Backend::openvino, attempt.target, model},
            minimum, std::move(pipe));
    }, stop);
}

} // namespace planb::whisper::detail
