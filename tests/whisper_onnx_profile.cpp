// Copyright (C) 2027 Denis Roio, Plan B foundation
// SPDX-License-Identifier: GPL-3.0-or-later

#include "whisper_onnx_profile.hpp"

#include <fstream>
#include <iostream>
#include <random>

namespace {
namespace fs = std::filesystem;
namespace llm = planb::llm;
using namespace planb::whisper::detail;

const std::string pinned(40, '1');
const std::string older(40, '2');
const llm::ModelManifest fixture_manifest{"fixtures/onnx-whisper-tiny", pinned,
    {{"encoder.onnx", 3, "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"},
     {"decoder.onnx", 5, "2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824"},
     {"tokens.txt", 3, "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"},
     {"encoder.data", 5, "2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824"}}, {}};
using Element = OnnxWhisperElement;
using TensorInfo = OnnxWhisperTensorInfo;

void require(bool condition, const char* message) {
    if (!condition)
        throw std::runtime_error(message);
}

template<class Call>
void require_model_error(llm::ModelErrorCode expected, Call call) {
    try {
        call();
    } catch (const llm::ModelError& error) {
        require(error.code() == expected, error.what());
        return;
    }
    throw std::runtime_error("Expected ONNX export resolution to fail");
}

template<class Call>
void require_layout_error(std::string_view expected, Call call) {
    try {
        call();
    } catch (const std::runtime_error& error) {
        require(std::string_view(error.what()).find(expected) != std::string_view::npos, error.what());
        return;
    }
    throw std::runtime_error("Expected ONNX layout validation to fail");
}

class Fixture {
public:
    Fixture() {
        std::random_device random;
        const auto temporary = fs::temp_directory_path();
        for (int attempt = 0; attempt < 20; ++attempt) {
            const auto directory = temporary / ("planb-onnx-whisper-" + std::to_string(random()));
            if (fs::create_directory(directory)) {
                root = directory;
                return;
            }
        }
        throw std::runtime_error("Could not allocate an ONNX export fixture");
    }

    Fixture(const Fixture&) = delete;
    Fixture& operator=(const Fixture&) = delete;
    ~Fixture() {
        std::error_code error;
        fs::remove_all(root, error);
    }

    llm::ModelStorage storage() const { return {root / "registry", root / "hub", root / "compiled"}; }
    fs::path hub_snapshot(const std::string& revision) const {
        return storage().hub / "models--fixtures--onnx-whisper-tiny" / "snapshots" / revision;
    }

private:
    fs::path root;
};

void write(const fs::path& path, const char* content) {
    fs::create_directories(path.parent_path());
    std::ofstream file(path, std::ios::binary);
    file << content;
    file.close();
    require(static_cast<bool>(file), "Could not write an ONNX export fixture");
}

void write_export(const fs::path& directory) {
    write(directory / "encoder.onnx", "abc");
    write(directory / "decoder.onnx", "hello");
    write(directory / "tokens.txt", "abc");
    write(directory / "encoder.data", "hello");
}

struct Layout {
    std::vector<TensorInfo> encoder_inputs;
    std::vector<TensorInfo> encoder_outputs;
    std::vector<TensorInfo> decoder_inputs;
    std::vector<TensorInfo> decoder_outputs;

    void verify(const OnnxWhisperProfile& profile, const OnnxWhisperModelInfo& metadata) const {
        validate_onnx_whisper_layout(profile, metadata, {encoder_inputs, encoder_outputs},
            {decoder_inputs, decoder_outputs});
    }
};

Layout layout(std::int64_t mel_bins, std::int64_t width, std::int64_t vocabulary) {
    return {
        {{"mel", Element::float32, {-1, mel_bins, -1}}},
        {{"n_layer_cross_v", Element::float32, {4, -1, -1, width}},
         {"n_layer_cross_k", Element::float32, {4, -1, -1, width}}},
        {{"tokens", Element::int64, {-1, -1}}, {"offset", Element::int64, {1}},
         {"in_n_layer_self_k_cache", Element::float32, {4, -1, 448, width}},
         {"in_n_layer_self_v_cache", Element::float32, {4, -1, 448, width}},
         {"n_layer_cross_k", Element::float32, {4, -1, -1, width}},
         {"n_layer_cross_v", Element::float32, {4, -1, -1, width}}},
        {{"logits", Element::float32, {-1, -1, vocabulary}},
         {"out_n_layer_self_k_cache", Element::float32, {4, -1, 448, width}},
         {"out_n_layer_self_v_cache", Element::float32, {4, -1, 448, width}}}
    };
}

void profiles() {
    const auto& turbo = onnx_whisper_profile(OnnxWhisperTier::turbo);
    const auto& tiny = onnx_whisper_profile(OnnxWhisperTier::tiny);
    require(turbo.manifest.repository != tiny.manifest.repository &&
        turbo.manifest.revision != tiny.manifest.revision, "Tiers must use distinct cache identities");
    for (const auto* profile : {&turbo, &tiny}) {
        require(profile->manifest.files.size() == 3 && !profile->manifest.notice.empty(),
            "Expected encoder, decoder and tokenizer with attribution");
        require_model_error(llm::ModelErrorCode::cache_miss,
            [&] { (void)resolve_onnx_whisper_export(profile->manifest, {}); });
    }
}

void validate_layouts() {
    const auto& turbo = onnx_whisper_profile(OnnxWhisperTier::turbo);
    const auto& tiny = onnx_whisper_profile(OnnxWhisperTier::tiny);
    auto info = layout(128, 1280, 51866);
    info.verify(turbo, {"whisper-turbo", "1", true, 128, 1500, 4, 448, 1280, 51866, 100});
    info.encoder_outputs[0].shape = {4, 1, 1500, 1280};
    info.verify(turbo, turbo.model);
    auto wrong = info;
    wrong.decoder_inputs[2].shape[2] = 447;
    require_layout_error("in_n_layer_self_k_cache", [&] { wrong.verify(turbo, turbo.model); });
    wrong = info;
    wrong.decoder_inputs[1].element = Element::float32;
    require_layout_error("offset", [&] { wrong.verify(turbo, turbo.model); });
    wrong = info;
    wrong.decoder_outputs[0].shape.back() = 51865;
    require_layout_error("logits", [&] { wrong.verify(turbo, turbo.model); });
    wrong = info;
    wrong.encoder_outputs[1].name = "n_layer_cross_v";
    require_layout_error("n_layer_cross_k", [&] { wrong.verify(turbo, turbo.model); });
    info = layout(80, 384, 51865);
    info.verify(tiny, {"whisper-tiny", "1", true, 80, 1500, 4, 448, 384, 51865, 99});
    require_layout_error("mel", [&] { info.verify(turbo, turbo.model); });
}

void validate_family() {
    const auto& tiny = onnx_whisper_profile(OnnxWhisperTier::tiny);
    const auto info = layout(80, 384, 51865);
    auto metadata = tiny.model;
    metadata.multilingual = false;
    require_layout_error("model metadata", [&] { info.verify(tiny, metadata); });
    metadata = tiny.model;
    metadata.language_count = 100;
    require_layout_error("model metadata", [&] { info.verify(tiny, metadata); });
    metadata = tiny.model;
    metadata.layout_version = "2";
    require_layout_error("model metadata", [&] { info.verify(tiny, metadata); });
}

void missing_shard() {
    Fixture fixture;
    const auto snapshot = fixture.hub_snapshot(pinned);
    write_export(snapshot);
    fs::remove(snapshot / "encoder.data");
    require_model_error(llm::ModelErrorCode::cache_miss,
        [&] { (void)resolve_onnx_whisper_export(fixture_manifest, fixture.storage()); });
}

void mixed_revisions() {
    Fixture fixture;
    const auto snapshot = fixture.hub_snapshot(pinned);
    const auto old_snapshot = fixture.hub_snapshot(older);
    write_export(snapshot);
    write_export(old_snapshot);
    fs::remove(snapshot / "decoder.onnx");
    require_model_error(llm::ModelErrorCode::cache_miss,
        [&] { (void)resolve_onnx_whisper_export(fixture_manifest, fixture.storage()); });

    write(old_snapshot / "decoder.onnx", "world");
    fs::copy_file(old_snapshot / "decoder.onnx", snapshot / "decoder.onnx");
    require_model_error(llm::ModelErrorCode::integrity,
        [&] { (void)resolve_onnx_whisper_export(fixture_manifest, fixture.storage()); });
}

void offline() {
    Fixture fixture;
    const auto storage = fixture.storage();
    const auto snapshot = fixture.hub_snapshot(pinned);
    require_model_error(llm::ModelErrorCode::cache_miss,
        [&] { (void)resolve_onnx_whisper_export(fixture_manifest, storage); });
    require(!fs::exists(storage.registry) && !fs::exists(storage.hub) && !fs::exists(storage.compiled),
        "Offline miss must not write cache directories");
    write_export(snapshot);
    const auto hub = resolve_onnx_whisper_export(fixture_manifest, storage);
    require(hub.source == llm::ModelSource::hub_snapshot && hub.snapshot_revision == pinned &&
        hub.files.size() == fixture_manifest.files.size() &&
        hub.files.front() == fs::canonical(snapshot / "encoder.onnx"), "Expected the exact Hub snapshot in place");
    require(!fs::exists(storage.registry), "Offline lookup must not copy the files");

    require_model_error(llm::ModelErrorCode::cache_miss,
        [&] { (void)resolve_onnx_whisper_export(fixture_manifest, storage, snapshot / "missing"); });
    const auto registry = storage.registry / "models--fixtures--onnx-whisper-tiny" / "snapshots" / pinned;
    write_export(registry);
    require(resolve_onnx_whisper_export(fixture_manifest, storage).source == llm::ModelSource::registry,
        "Expected the registry to retain lookup precedence");
}
} // namespace

int main(int argc, char** argv) {
    try {
        require(argc == 2, "Select an ONNX Whisper profile test");
        const std::string_view test = argv[1];
        if (test == "profiles") profiles();
        else if (test == "layout") validate_layouts();
        else if (test == "family") validate_family();
        else if (test == "shards") missing_shard();
        else if (test == "revisions") mixed_revisions();
        else if (test == "offline") offline();
        else throw std::runtime_error("Unknown ONNX Whisper profile test");
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
