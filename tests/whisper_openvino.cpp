// Copyright (C) 2026-2027 Denis Roio, Plan B foundation
// SPDX-License-Identifier: GPL-3.0-or-later

#include "whisper_openvino.hpp"

#include <fstream>
#include <iostream>
#include <utility>

namespace {
namespace fs = std::filesystem;
namespace ov = planb::openvino;
namespace pb = planb::whisper;
namespace detail = planb::whisper::detail;

void require(bool condition, const char* message) {
    if (!condition)
        throw std::logic_error(message);
}

class FixtureFile final : public pb::FileBackend {
public:
    explicit FixtureFile(std::vector<int>& lifetime) : lifetime_(lifetime) {
        lifetime_.push_back(1);
    }
    ~FixtureFile() override { lifetime_.push_back(2); }

    pb::Result transcribe(std::span<const float> pcm, double source_duration,
        const std::string& language, std::stop_token) override {
        require(pcm.size() == 257 && pcm[0] == 0.25F && pcm[256] == 0.F,
            "non-default FFT minimum pads only at the API boundary");
        require(language == "fr", "language code reaches the adapter");
        return {{{0., detail::genai_end_seconds(0., -1., source_duration), " bonjour"},
                 {0.01, detail::genai_end_seconds(0.01, -1., source_duration), " padding"}},
                " bonjour padding"};
    }
private:
    std::vector<int>& lifetime_;
};

class FixtureBatch final : public pb::BatchBackend {
public:
    FixtureBatch(pb::Identity identity, std::size_t minimum, std::vector<int>& lifetime)
        : identity_(std::move(identity)), minimum_(minimum), lifetime_(lifetime) {}
    ~FixtureBatch() override { lifetime_.push_back(3); }

    pb::Identity identity() const override { return identity_; }
    std::size_t minimum_samples() const noexcept override { return minimum_; }
    std::unique_ptr<pb::FileBackend> open_file(std::stop_token) override {
        return std::make_unique<FixtureFile>(lifetime_);
    }
private:
    pb::Identity identity_;
    std::size_t minimum_;
    std::vector<int>& lifetime_;
};

void write_fixture(const fs::path& path, std::string_view text = "fixture") {
    std::ofstream out(path);
    out << text;
    if (!out)
        throw std::runtime_error("Cannot write synthetic model fixture");
}

void verify_contract(const fs::path& root) {
    const auto model = root / "models--OpenVINO--whisper-tiny-fp16-ov" / "snapshots" / std::string(40, 'b');
    const auto cache = root / "cache" / "openvino";
    fs::create_directories(model);
    fs::create_directories(cache / "CPU");
    const auto prior = cache / "CPU" / "prior.blob";
    write_fixture(prior, "old-cache");
    for (const char* name : {"openvino_encoder_model.xml", "openvino_encoder_model.bin",
            "openvino_decoder_model.xml", "openvino_decoder_model.bin", "openvino_tokenizer.xml",
            "openvino_tokenizer.bin", "openvino_detokenizer.xml", "openvino_detokenizer.bin",
            "config.json", "generation_config.json"})
        write_fixture(model / name);
    const auto fft = model / "preprocessor_config.json";
    write_fixture(fft, R"({"n_fft": 512})");

    pb::OpenVinoOptions options{model, cache, {"NPU", "GPU", "CPU"}};
    const auto discover = [](std::stop_token) {
        return std::vector<ov::Device>{{"GPU.0", 10}, {"GPU.1", 50}, {"NPU", 0}, {"CPU", 0}};
    };
    std::vector<ov::Attempt> attempts;
    std::vector<std::string> observed_attempts;
    options.observe = [&](const ov::Attempt& attempt, std::string_view failure) {
        observed_attempts.push_back(failure.empty() ? attempt.target : std::string(failure));
    };
    std::vector<int> lifetime;
    const auto initialize = [&](const ov::Attempt& attempt, const fs::path& candidate, std::size_t minimum,
            std::stop_token) -> std::unique_ptr<pb::BatchBackend> {
        require(candidate == model && minimum == 257, "the exact export and FFT are reused across device attempts");
        attempts.push_back(attempt);
        if (attempt.target != "CPU" || attempt.static_pipeline)
            throw std::runtime_error("synthetic setup refusal");
        return std::make_unique<FixtureBatch>(pb::Identity{pb::Backend::openvino, attempt.target, candidate},
            minimum, lifetime);
    };
    {
        pb::Batch batch([&](std::stop_token stop) { return detail::select_openvino(options, discover, initialize, stop); });
        require(batch.identity().device == "CPU", "report the admitted device after retry");
        require(attempts.size() == 5 && attempts[0].target == "NPU" && attempts[0].npu_driver_compiler &&
            attempts[0].cache == cache / "NPU" / "driver", "NPU driver cache must be separate");
        require(attempts[1].target == "GPU.1" && attempts[2].target == "GPU.0" &&
            attempts[1].cache == cache / "GPU" && !attempts[1].static_pipeline,
            "GPU IDs ranked by INT8 GOPS with the established cache path");
        require(attempts[3].cache == cache / "CPU" && attempts[3].static_pipeline &&
            attempts[4].cache == cache / "CPU" / "fallback" && !attempts[4].static_pipeline,
            "CPU static-property retry must stay in the fallback cache");
        const std::string failed = "synthetic setup refusal";
        require(observed_attempts == std::vector<std::string>{
            "NPU", failed, "GPU.1", failed, "GPU.0", failed, "CPU", failed, "CPU"},
            "report initialization attempts and their failures in order");
        for (int i = 0; i < 2; ++i) {
            auto file = batch.open_file();
            const float audio[] = {0.25F};
            const double duration = 1. / pb::sample_rate;
            const auto result = file.transcribe({audio, 2., duration}, {"<|fr|>"});
            require(result.cues.size() == 1 && result.cues.front().end_seconds == 2. + duration &&
                result.text == " bonjour padding", "GenAI unknown end uses the source boundary and retains text");
        }
    }
    require(lifetime == std::vector<int>{1, 2, 1, 2, 3}, "per-file teardown must precede model release");
    std::string prior_text;
    std::ifstream(prior) >> prior_text;
    require(prior_text == "old-cache", "existing compiled cache must remain intact");

    options.profile = pb::OpenVinoProfile::legacy;
    options.devices = {"NPU"};
    auto legacy = detail::select_openvino(options, discover,
        [&](const ov::Attempt& attempt, const fs::path& candidate, std::size_t minimum, std::stop_token) {
            require(attempt.cache == cache / "NPU" && attempt.static_pipeline &&
                !attempt.npu_driver_compiler, "legacy NPU keeps static pipeline and original cache");
            return std::make_unique<FixtureBatch>(pb::Identity{pb::Backend::openvino, attempt.target, candidate},
                minimum, lifetime);
        }, {});
    require(legacy->identity().device == "NPU", "legacy target selection must preserve requested device");
    legacy.reset();

    std::stop_source stop;
    bool cancelled = false;
    try {
        pb::Batch batch([&](std::stop_token token) {
            return detail::select_openvino(options, discover,
                [&](const ov::Attempt&, const fs::path&, std::size_t, std::stop_token) -> std::unique_ptr<pb::BatchBackend> {
                    stop.request_stop();
                    throw std::runtime_error("abort during setup");
                }, token);
        }, stop.get_token());
    } catch (const pb::Cancelled&) {
        cancelled = true;
    }
    require(cancelled, "stop interrupts native setup without trying another target");
    options.devices = {"NPU", "CPU"};
    int attempted = 0;
    bool origin_refused = false;
    try {
        (void)detail::select_openvino(options, discover,
            [&](const ov::Attempt&, const fs::path&, std::size_t, std::stop_token) -> std::unique_ptr<pb::BatchBackend> {
                ++attempted;
                throw ov::RuntimeError(ov::RuntimeFailure::origin_conflict, "origin conflict");
            }, {});
    } catch (const ov::RuntimeError&) {
        origin_refused = true;
    }
    require(origin_refused && attempted == 1, "origin conflict must not retry another device");
    bool cache_refused = false;
    options.cache_root = prior;
    try {
        (void)detail::select_openvino(options, discover, initialize, {});
    } catch (const fs::filesystem_error&) {
        cache_refused = true;
    }
    require(cache_refused, "cache errors must escape without initialization retry");
    options.cache_root = cache;
    write_fixture(fft, R"({"n_fft": 960000})");
    bool refused = false;
    try {
        (void)detail::select_openvino(options, discover, initialize, {});
    } catch (const std::invalid_argument&) {
        refused = true;
    }
    require(refused, "invalid FFT must fail during setup");
}
} // namespace

int main(int argc, char** argv) {
    try {
        require(argc == 2, "expected a fixture destination");
        verify_contract(argv[1]);
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
