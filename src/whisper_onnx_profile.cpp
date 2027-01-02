// Copyright (C) 2027 Denis Roio, Plan B foundation
// SPDX-License-Identifier: GPL-3.0-or-later

#include "whisper_onnx_profile.hpp"

#include <algorithm>
#include <initializer_list>

namespace planb::whisper::detail {
namespace {

constexpr auto model_notice =
    "OpenAI Whisper model weights, Copyright (c) 2022 OpenAI, MIT License. "
    "ONNX conversion and INT8 export by Fangjun Kuang (k2-fsa/sherpa-onnx). "
    "Upstream license: https://github.com/openai/whisper/blob/v20240930/LICENSE";
constexpr auto tokenizer_digest = "b34b360dbb493e781e479794586d661700670d65564001f23024971d1f2fa126";

using Element = OnnxWhisperElement;
using TensorInfo = OnnxWhisperTensorInfo;

void check_tensors(std::span<const TensorInfo> actual,
    std::initializer_list<TensorInfo> expected, bool allow_symbolic_extents) {
    if (actual.size() != expected.size())
        throw std::runtime_error("Unexpected ONNX Whisper graph tensor count");
    for (const auto& spec : expected) {
        const auto tensor = std::ranges::find(actual, spec.name, &TensorInfo::name);
        if (tensor == actual.end() || tensor->element != spec.element ||
            !std::ranges::equal(tensor->shape, spec.shape,
                [allow_symbolic_extents](auto observed, auto required) {
                    return observed == required || (allow_symbolic_extents && observed == -1);
                }))
            throw std::runtime_error("Incompatible ONNX Whisper tensor: " + std::string(spec.name));
    }
}

} // namespace

const OnnxWhisperProfile& onnx_whisper_profile(OnnxWhisperTier tier) {
    // Hugging Face LFS and tokenizer pins from the immutable publisher
    // snapshots described in docs/whisper.md.
    static const OnnxWhisperProfile turbo{
        {"csukuangfj/sherpa-onnx-whisper-turbo", "2ca6ff69fc878651b770880507669577ac41c2ff",
         {{"turbo-encoder.int8.onnx", 674716297, "b02dcdf54f348741e93fe732b67d933c8dcb6735655f710640143081db38878b"},
          {"turbo-decoder.int8.onnx", 361080764, "20accd02388482eb3a46bd615631adfdc85e1eb2c7db9ea3f02a40ffe6b81547"},
          {"turbo-tokens.txt", 816730, tokenizer_digest}},
         model_notice},
        {.model_type = "whisper-turbo", .layout_version = "1", .multilingual = true,
         .mel_bins = 128, .audio_positions = 1500, .decoder_layers = 4,
         .decoder_positions = 448, .decoder_width = 1280, .vocabulary_size = 51866, .language_count = 100}};
    static const OnnxWhisperProfile tiny{
        {"csukuangfj/sherpa-onnx-whisper-tiny", "65176e2deb88badc814a94058666cadccc29b61c",
         {{"tiny-encoder.int8.onnx", 12937772, "d24fb083ae3b1041fc24e97971d60e280c9342201fbb67b0ab428a8b4a51a434"},
          {"tiny-decoder.int8.onnx", 89855401, "d2fece8dd42771f1df975c6c0445770d0c292bf7547c2cae04a6c0cc57540925"},
          {"tiny-tokens.txt", 816730, tokenizer_digest}},
         model_notice},
        {.model_type = "whisper-tiny", .layout_version = "1", .multilingual = true,
         .mel_bins = 80, .audio_positions = 1500, .decoder_layers = 4,
         .decoder_positions = 448, .decoder_width = 384, .vocabulary_size = 51865, .language_count = 99}};
    switch (tier) {
    case OnnxWhisperTier::turbo: return turbo;
    case OnnxWhisperTier::tiny: return tiny;
    }
    throw std::invalid_argument("Unknown ONNX Whisper tier");
}

llm::ResolvedModel resolve_onnx_whisper_export(const llm::ModelManifest& manifest,
    const llm::ModelStorage& storage, const std::filesystem::path& path, std::stop_token stop) {
    try {
        return llm::resolve_model(manifest, {storage.registry, {}, {}}, path, stop);
    } catch (const llm::ModelError& error) {
        if (!path.empty() || error.code() != llm::ModelErrorCode::cache_miss)
            throw;
    }
    return llm::resolve_hub_model(manifest, storage.hub, llm::HubSnapshotPolicy::pinned_only, stop);
}

void validate_onnx_whisper_layout(const OnnxWhisperProfile& profile,
    const OnnxWhisperModelInfo& model, const OnnxWhisperGraphInfo& encoder,
    const OnnxWhisperGraphInfo& decoder) {
    if (model != profile.model)
        throw std::runtime_error("Incompatible multilingual ONNX Whisper model metadata");

    const std::vector<std::int64_t> cross{model.decoder_layers, -1, -1, model.decoder_width};
    const std::vector<std::int64_t> self{model.decoder_layers, -1, model.decoder_positions, model.decoder_width};
    const std::vector<std::int64_t> cross_output{model.decoder_layers, 1, model.audio_positions, model.decoder_width};
    const std::vector<std::int64_t> self_output{model.decoder_layers, 1, model.decoder_positions, model.decoder_width};
    check_tensors(encoder.inputs, {{"mel", Element::float32, {-1, model.mel_bins, -1}}}, false);
    check_tensors(encoder.outputs,
        {{"n_layer_cross_k", Element::float32, cross_output},
         {"n_layer_cross_v", Element::float32, cross_output}}, true);
    check_tensors(decoder.inputs,
        {{"tokens", Element::int64, {-1, -1}}, {"in_n_layer_self_k_cache", Element::float32, self},
         {"in_n_layer_self_v_cache", Element::float32, self}, {"n_layer_cross_k", Element::float32, cross},
         {"n_layer_cross_v", Element::float32, cross}, {"offset", Element::int64, {1}}}, false);
    check_tensors(decoder.outputs,
        {{"logits", Element::float32, {1, -1, model.vocabulary_size}},
         {"out_n_layer_self_k_cache", Element::float32, self_output},
         {"out_n_layer_self_v_cache", Element::float32, self_output}}, true);
}

} // namespace planb::whisper::detail
