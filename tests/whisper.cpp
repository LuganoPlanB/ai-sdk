// Copyright (C) 2026-2027 Denis Roio, Plan B foundation
// SPDX-License-Identifier: GPL-3.0-or-later

#include <planb/whisper.hpp>

#include <cmath>
#include <iostream>
#include <limits>
#include <utility>

namespace {
namespace whisper = planb::whisper;

void require(bool condition, const char* message) {
    if (!condition)
        throw std::logic_error(message);
}

template<class Error, class Call>
void require_error(Call call, const char* message) {
    try {
        call();
    } catch (const Error&) {
        return;
    }
    throw std::logic_error(message);
}

struct Recorder {
    std::size_t minimum = 0;
    std::vector<whisper::Segment> result;
    std::string text;
    std::vector<std::string> events;
    std::vector<float> pcm;
    std::string language;
    std::stop_source* stop = nullptr;
    std::string_view cancel_at;
    bool throw_after_cancel = false;
    int files_opened = 0;
    int generations = 0;

    void cancel(std::string_view operation, std::stop_token token) const {
        if (cancel_at != operation)
            return;
        require(stop && token == stop->get_token(), "backend must receive the caller's token");
        stop->request_stop();
        if (throw_after_cancel)
            throw std::runtime_error("injected abort");
    }
};

class FixtureFile final : public whisper::FileBackend {
public:
    FixtureFile(Recorder& record, int serial) : record_(record), serial_(std::to_string(serial)) {}
    ~FixtureFile() override { record_.events.push_back("close-file-" + serial_); }

    whisper::Result transcribe(std::span<const float> pcm, double,
        const std::string& language, std::stop_token stop) override {
        ++record_.generations;
        record_.events.push_back("generate-" + serial_);
        record_.pcm.assign(pcm.begin(), pcm.end());
        record_.language = language;
        record_.cancel("generate", stop);
        return {record_.result, record_.text};
    }

private:
    Recorder& record_;
    std::string serial_;
};

class FixtureBatch final : public whisper::BatchBackend {
public:
    explicit FixtureBatch(Recorder& record) : record_(record) { record_.events.push_back("load"); }
    ~FixtureBatch() override { record_.events.push_back("unload"); }

    whisper::Identity identity() const override {
        return {whisper::Backend::openvino, "GPU.1", "fixture-snapshot"};
    }

    std::size_t minimum_samples() const noexcept override { return record_.minimum; }

    std::unique_ptr<whisper::FileBackend> open_file(std::stop_token stop) override {
        ++record_.files_opened;
        record_.events.push_back("open-file-" + std::to_string(record_.files_opened));
        auto file = std::make_unique<FixtureFile>(record_, record_.files_opened);
        record_.cancel("open", stop);
        return file;
    }

private:
    Recorder& record_;
};

whisper::BackendFactory factory(Recorder& record) {
    return [&](std::stop_token stop) {
        auto batch = std::make_unique<FixtureBatch>(record);
        record.cancel("setup", stop);
        return batch;
    };
}

void check_windows() {
    Recorder record;
    record.minimum = 1'920;
    whisper::Batch batch(factory(record));
    require(batch.identity().backend == whisper::Backend::openvino &&
        batch.identity().device == "GPU.1" && batch.identity().model == "fixture-snapshot",
        "expose the runtime's actual identity");
    auto file = batch.open_file();
    auto cues = file.transcribe({{}, 6.0, 3.0});
    require(cues.cues.empty() && cues.source_end_seconds == 9.0 && record.generations == 0,
        "gated silence advances the source without inference");
    std::vector<float> silence(whisper::max_window_samples);
    cues = file.transcribe({silence, 9.0, 30.0});
    require(cues.cues.empty() && cues.source_end_seconds == 39.0 &&
        record.pcm == silence && record.language == "auto", "full 30-second silence reaches the backend");

    const std::string japanese = "\xe6\x97\xa5\xe6\x9c\xac\xe8\xaa\x9e";
    record.result = {{0., 0.02, japanese}, {0.02, 0.10, "padding"}};
    record.text = japanese + " padding";
    const std::vector<float> short_tail{0.25F};
    const double duration = 1. / whisper::sample_rate;
    cues = file.transcribe({short_tail, 41.0, duration}, {"<|ja|>"});
    require(record.pcm == [] {
        std::vector<float> padded(1'920, 0.F);
        padded[0] = 0.25F;
        return padded;
    }() && record.language == "ja", "pad a short tail at the backend boundary");
    require(cues.cues.size() == 1 && cues.cues[0].text == japanese &&
        cues.cues[0].start_seconds == 41.0 && cues.cues[0].end_seconds == 41.0 + duration &&
        cues.source_end_seconds == 41.0 + duration, "preserve UTF-8 and clip at the unpadded source end");
    require(cues.text == japanese + " padding", "preserve full window text independently of clipped cues");
    record.result = {{0.02, 0.1, "padding only"}};
    record.text = " padding only";
    cues = file.transcribe({short_tail, 41.0, duration});
    require(cues.cues.empty() && cues.text == " padding only",
        "preserve full window text when every cue lies outside the source");

    record.result = {{0.0, 0.01, "pre-roll"}, {0.01, 0.05, "partly before zero"}, {0.06, 0.09, "next"}};
    cues = file.transcribe({std::span(silence).first(1600), -0.02, 0.1}, {"de"});
    require(cues.cues.size() == 2 && cues.cues.front().start_seconds == 0.0 &&
        std::abs(cues.cues.front().end_seconds - 0.03) < 1e-12 && record.language == "de",
        "preserve signed source offsets and clip at media time zero");
}

void check_malformed() {
    Recorder record;
    whisper::Batch batch(factory(record));
    auto file = batch.open_file();
    std::vector<float> pcm(48, 0.1F);
    whisper::Window window{pcm, 0.0, 0.003};
    const auto invalid = [&](whisper::Window input, whisper::Options options = {}) {
        require_error<std::invalid_argument>([&] { (void)file.transcribe(input, options); },
            "malformed request must fail before inference");
    };
    invalid(window, {"en", static_cast<whisper::Task>(1)});
    invalid(window, {"<||>"});
    invalid(window, {"en;translate"});
    invalid({pcm, std::numeric_limits<double>::infinity(), 0.003});
    invalid({pcm, 0.0, 0.0});
    invalid({pcm, 0.0, 0.001});
    invalid({pcm, 0.0, 30.01});
    std::vector<float> oversized(whisper::max_window_samples + 1);
    invalid({oversized, 0.0, 30.0});
    pcm.front() = std::numeric_limits<float>::quiet_NaN();
    invalid(window);
    pcm.front() = 1.01F;
    invalid(window);
    require(record.generations == 0, "invalid windows must not reach the engine");
    pcm.front() = 0.1F;

    const auto malformed = [&](std::vector<whisper::Segment> segments) {
        record.result = std::move(segments);
        require_error<std::runtime_error>([&] { (void)file.transcribe(window); },
            "malformed segments must fail the whole window");
    };
    malformed({{0.0, 0.001, "valid"}, {0.002, 0.001, "inverted"}});
    malformed({{-0.001, 0.002, "negative"}});
    malformed({{0.001, std::numeric_limits<double>::quiet_NaN(), "non-finite"}});
    malformed({{0.001, 0.002, "valid"}, {0.0, 0.001, "out of order"}});
    malformed(std::vector<whisper::Segment>(whisper::max_segments + 1));
    malformed({{0.0, 0.001, std::string(whisper::max_text_bytes, 'x')}, {0.001, 0.002, "overflow"}});
    malformed({{0.0, 0.001, std::string("invalid\0segment", 15)}});
    record.result.clear();
    record.text = "text without timestamps";
    malformed({});
    record.text.assign(whisper::max_text_bytes + 1, 'x');
    malformed({{0.0, 0.001, "valid"}});
    record.result.clear();
    record.text = " \t\n";
    require(file.transcribe(window).cues.empty(), "a malformed batch does not poison later windows");
}

void check_cancellation() {
    Recorder record;
    std::stop_source already_stopped;
    already_stopped.request_stop();
    require_error<whisper::Cancelled>([&] { whisper::Batch batch(factory(record), already_stopped.get_token()); },
        "an already stopped batch must not initialize");
    require(record.events.empty(), "no setup with a pre-requested stop");

    std::stop_source setup_stop;
    record.stop = &setup_stop;
    record.cancel_at = "setup";
    require_error<whisper::Cancelled>([&] { whisper::Batch batch(factory(record), setup_stop.get_token()); },
        "stop during setup discards a late model");
    require(record.events == std::vector<std::string>{"load", "unload"}, "stopped model setup releases resources");

    std::stop_source file_stop;
    record.stop = &file_stop;
    record.cancel_at = "open";
    whisper::Batch batch(factory(record));
    require_error<whisper::Cancelled>([&] { (void)batch.open_file(file_stop.get_token()); },
        "stop during file setup discards late state");
    require(record.events.back() == "close-file-1", "stopped file setup releases state");

    record.cancel_at = "generate";
    auto file = batch.open_file();
    std::vector<float> pcm(160, 0.25F);
    record.result = {{0.0, 0.01, "partial"}};
    record.text = "partial text";
    std::stop_source generation_stop;
    record.stop = &generation_stop;
    require_error<whisper::Cancelled>([&] { (void)file.transcribe({pcm, 0.0, 0.01}, {}, generation_stop.get_token()); },
        "stop during generation discards even successful partial results");
    require(record.generations == 1, "cancellation reached a generation in progress");
    std::stop_source thrown_stop;
    record.stop = &thrown_stop;
    record.throw_after_cancel = true;
    require_error<whisper::Cancelled>([&] { (void)file.transcribe({pcm, 0.0, 0.01}, {}, thrown_stop.get_token()); },
        "an engine exception during stop is classified as cancellation");

    record.cancel_at = {};
    record.result = {{0.0, 0.01, "retried"}};
    record.text = "retried text";
    const auto result = file.transcribe({pcm, 0.0, 0.01});
    require(result.cues.size() == 1 && result.cues.front().text == "retried" && result.text == "retried text",
        "retry a stopped window with a fresh token");
}

void check_lifecycle() {
    Recorder record;
    {
        auto last_file = [&] {
            whisper::Batch batch(factory(record));
            const std::vector<float> audio(160);
            {
                auto first = batch.open_file();
                (void)first.transcribe({audio, 0.0, 0.01});
                (void)first.transcribe({audio, 1.0, 0.01});
            }
            auto second = batch.open_file();
            (void)second.transcribe({audio, 0.0, 0.01});
            return second;
        }();
        require(record.events.back() == "generate-2", "file state keeps its batch model alive");
    }
    const std::vector<std::string> expected{"load", "open-file-1", "generate-1", "generate-1",
        "close-file-1", "open-file-2", "generate-2", "close-file-2", "unload"};
    require(record.events == expected, "load one model, reset per file, destroy state before the model");
}
} // namespace

int main(int argc, char** argv) {
    try {
        require(argc == 2, "expected one test case");
        const std::string_view selected(argv[1]);
        if (selected == "windows") check_windows();
        else if (selected == "malformed") check_malformed();
        else if (selected == "cancellation") check_cancellation();
        else if (selected == "lifecycle") check_lifecycle();
        else throw std::logic_error("unknown test case");
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
