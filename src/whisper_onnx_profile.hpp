// Copyright (C) 2027 Denis Roio, Plan B foundation
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <planb/models.hpp>
#include <planb/whisper.hpp>

namespace planb::whisper::detail {

using OnnxWhisperTier = OnnxTier;

struct OnnxWhisperModelInfo {
    std::string_view model_type;
    std::string_view layout_version;
    bool multilingual;
    std::int64_t mel_bins;
    std::int64_t audio_positions;
    std::int64_t decoder_layers;
    std::int64_t decoder_positions;
    std::int64_t decoder_width;
    std::int64_t vocabulary_size;
    std::int64_t language_count;

    bool operator==(const OnnxWhisperModelInfo&) const = default;
};

struct OnnxWhisperProfile {
    // Files in encoder, decoder, tokenizer order. Both pinned graphs inline
    // the initializers, so this selection has no external data files.
    llm::ModelManifest manifest;
    OnnxWhisperModelInfo model;
};

[[nodiscard]] const OnnxWhisperProfile& onnx_whisper_profile(OnnxWhisperTier tier);

// An explicit path is authoritative. Automatic lookup verifies a single set
// in the registry or the exact Hub snapshot, without transfer or conversion.
[[nodiscard]] llm::ResolvedModel resolve_onnx_whisper_export(const llm::ModelManifest& manifest,
    const llm::ModelStorage& storage, const std::filesystem::path& path = {},
    std::stop_token stop = {});

enum class OnnxWhisperElement { float32, int64 };

struct OnnxWhisperTensorInfo {
    std::string_view name;
    OnnxWhisperElement element;
    std::vector<std::int64_t> shape; // Use -1 for a symbolic dimension.
};

struct OnnxWhisperGraphInfo {
    std::span<const OnnxWhisperTensorInfo> inputs;
    std::span<const OnnxWhisperTensorInfo> outputs;
};

// Check the model family and named tensor declarations against the pinned
// adapter contract. Concrete output extents also need checking on every run.
void validate_onnx_whisper_layout(const OnnxWhisperProfile& profile,
    const OnnxWhisperModelInfo& model, const OnnxWhisperGraphInfo& encoder,
    const OnnxWhisperGraphInfo& decoder);

} // namespace planb::whisper::detail
