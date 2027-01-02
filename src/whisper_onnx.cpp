// Copyright (C) 2027 Denis Roio, Plan B foundation
// SPDX-License-Identifier: GPL-3.0-or-later

#include "whisper_onnx.hpp"
#include "models_internal.hpp"
#include "utf8.hpp"
#include "whisper_onnx_frontend.hpp"

#include <planb/onnx.hpp>

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <limits>
#include <map>
#include <set>

namespace planb::whisper::detail {
namespace {

using Token = std::int64_t;
constexpr Token text_tokens = 50'257;
constexpr Token end_token = text_tokens;
constexpr Token start_token = end_token + 1;
constexpr Token first_language = start_token + 1;
constexpr Token num_timestamps = 1'501;
constexpr Token generation_limit = 224;
constexpr double timestamp_interval = 0.02;
constexpr Token max_initial_timestamp = 50;
constexpr std::array<std::string_view, 2> encoder_names{"n_layer_cross_k", "n_layer_cross_v"};
constexpr std::array<std::string_view, 3> decoder_names{
    "logits", "out_n_layer_self_k_cache", "out_n_layer_self_v_cache"};

[[noreturn]] void malformed(std::string_view message) {
    throw onnx::Error(PLANB_LLM_INFERENCE_ERROR, std::string(message).c_str());
}

void check_stop(std::stop_token stop) {
    if (stop.stop_requested())
        throw Cancelled();
}

std::string required_metadata(const onnx::Session& graph, std::string_view key) {
    const auto value = graph.model_metadata(key);
    if (!value || value->empty() || value->size() > 4096)
        throw OnnxInitializationError("Invalid ONNX Whisper metadata: " + std::string(key));
    return *value;
}

Token number(std::string_view text) {
    Token value = 0;
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
    if (error != std::errc{} || end != text.data() + text.size() || value < 0)
        throw OnnxInitializationError("Invalid ONNX Whisper integer");
    return value;
}

std::vector<std::string_view> split(std::string_view value, char separator) {
    std::vector<std::string_view> entries;
    for (auto next = value.find(separator); next != value.npos; next = value.find(separator)) {
        entries.push_back(value.substr(0, next));
        value.remove_prefix(next + 1);
    }
    entries.push_back(value);
    return entries;
}

std::vector<OnnxWhisperTensorInfo> tensor_layout(const std::vector<onnx::TensorInfo>& tensors) {
    std::vector<OnnxWhisperTensorInfo> layout;
    layout.reserve(tensors.size());
    for (const auto& tensor : tensors) {
        if (tensor.element != onnx::ElementType::float32 && tensor.element != onnx::ElementType::int64)
            throw OnnxInitializationError("Unsupported ONNX Whisper tensor type: " + tensor.name);
        const auto element = tensor.element == onnx::ElementType::float32 ?
            OnnxWhisperElement::float32 : OnnxWhisperElement::int64;
        layout.push_back({tensor.name, element, tensor.shape});
    }
    return layout;
}

void validate_graphs(const OnnxWhisperProfile& profile, const onnx::Session& encoder, const onnx::Session& decoder) {
    const auto model_type = required_metadata(encoder, "model_type");
    const auto version = required_metadata(encoder, "version");
    const auto languages = required_metadata(encoder, "all_language_codes");
    const auto get_number = [&](std::string_view key) { return number(required_metadata(encoder, key)); };
    const OnnxWhisperModelInfo model{model_type, version, get_number("is_multilingual") == 1,
        get_number("n_mels"), get_number("n_audio_ctx"), get_number("n_text_layer"), get_number("n_text_ctx"),
        get_number("n_text_state"), get_number("n_vocab"), static_cast<Token>(split(languages, ',').size())};
    const auto encoder_inputs = encoder.inputs();
    const auto encoder_outputs = encoder.outputs();
    const auto decoder_inputs = decoder.inputs();
    const auto decoder_outputs = decoder.outputs();
    const auto encoder_in = tensor_layout(encoder_inputs);
    const auto encoder_out = tensor_layout(encoder_outputs);
    const auto decoder_in = tensor_layout(decoder_inputs);
    const auto decoder_out = tensor_layout(decoder_outputs);
    validate_onnx_whisper_layout(profile, model, {encoder_in, encoder_out}, {decoder_in, decoder_out});
}

constexpr std::string_view base64_alphabet =
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

std::string decode_base64(std::string_view encoded) {
    if (encoded.empty() || encoded.size() > 256 || encoded.size() % 4 != 0)
        throw OnnxInitializationError("Invalid ONNX Whisper token encoding");
    const auto padding = encoded.ends_with("==") ? 2 : encoded.ends_with('=') ? 1 : 0;
    encoded.remove_suffix(padding);
    std::string result;
    unsigned value = 0, bits = 0;
    for (const auto ch : encoded) {
        const auto index = base64_alphabet.find(ch);
        if (index == base64_alphabet.npos)
            throw OnnxInitializationError("Invalid ONNX Whisper token encoding");
        value = (value << 6) | static_cast<unsigned>(index);
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            result.push_back(static_cast<char>((value >> bits) & 255));
        }
    }
    if ((value & ((1U << bits) - 1)) != 0)
        throw OnnxInitializationError("Invalid ONNX Whisper token padding");
    return result;
}

std::vector<std::string> load_tokens(const std::filesystem::path& path, const llm::ModelFile& pin,
    std::stop_token stop) {
    const auto bytes = llm::detail::read_verified_file(path, pin, stop);
    if (bytes.empty() || bytes.back() != '\n')
        throw OnnxInitializationError("Incomplete ONNX Whisper token table");
    std::string_view lines(reinterpret_cast<const char*>(bytes.data()), bytes.size() - 1);
    std::vector<std::string> tokens;
    tokens.reserve(text_tokens);
    for (const auto line : split(lines, '\n')) {
        check_stop(stop);
        const auto separator = line.find(' ');
        if (separator == line.npos || number(line.substr(separator + 1)) != static_cast<Token>(tokens.size()) ||
            tokens.size() >= text_tokens)
            throw OnnxInitializationError("Unexpected ONNX Whisper token ID");
        if (line == "= 50256")
            tokens.emplace_back();
        else
            tokens.push_back(decode_base64(line.substr(0, separator)));
    }
    if (tokens.size() != text_tokens)
        throw OnnxInitializationError("Incomplete ONNX Whisper token table");
    return tokens;
}

struct Controls {
    Token transcribe;
    Token no_speech;
    Token first_timestamp;
    std::map<std::string, Token, std::less<>> languages;
    std::array<bool, text_tokens> suppressed{};

    Controls(const onnx::Session& encoder, const OnnxWhisperModelInfo& model)
        : transcribe(first_language + model.language_count + 1), no_speech(transcribe + 3),
          first_timestamp(transcribe + 5) {
        const auto get = [&](std::string_view key) { return number(required_metadata(encoder, key)); };
        if (get("sot") != start_token || get("eot") != end_token || get("transcribe") != transcribe ||
            get("no_speech") != no_speech || get("no_timestamps") != first_timestamp - 1 ||
            first_timestamp + num_timestamps != model.vocabulary_size)
            throw OnnxInitializationError("Incompatible ONNX Whisper control token metadata");
        const auto raw_languages = required_metadata(encoder, "all_language_codes");
        const auto raw_ids = required_metadata(encoder, "all_language_tokens");
        const auto codes = split(raw_languages, ',');
        const auto ids = split(raw_ids, ',');
        if (codes.size() != ids.size() || static_cast<Token>(codes.size()) != model.language_count)
            throw OnnxInitializationError("Incompatible ONNX Whisper language tokens");
        std::set<Token> used;
        for (std::size_t i = 0; i < codes.size(); ++i) {
            const auto code = codes[i];
            const auto id = number(ids[i]);
            if (code.empty() || code.size() > 3 ||
                !std::ranges::all_of(code, [](char ch) { return ch >= 'a' && ch <= 'z'; }) ||
                id < first_language || id >= first_language + model.language_count ||
                !used.insert(id).second || !languages.emplace(code, id).second)
                throw OnnxInitializationError("Incompatible ONNX Whisper language token");
        }
        const auto raw_suppressed = required_metadata(encoder, "non_speech_tokens");
        for (const auto item : split(raw_suppressed, ',')) {
            const auto id = number(item);
            if (id >= text_tokens)
                throw OnnxInitializationError("Invalid ONNX Whisper suppression token");
            suppressed[id] = true;
        }
        suppressed.back() = true; // The empty-byte rank is never spoken text.
    }
};

struct SegmentText {
    std::string bytes;

    std::string utf8() const {
        std::string text;
        for (std::size_t pos = 0; pos < bytes.size();) {
            const auto begin = pos;
            std::uint32_t codepoint = 0;
            if (planb::text::utf8_next(bytes, pos, codepoint)) {
                text.append(bytes, begin, pos - begin);
            } else {
                text += "\xef\xbf\xbd";
                pos = begin + 1;
            }
        }
        return text;
    }
};

template<class Shape>
std::span<const float> float_tensor(const onnx::Tensor& tensor, const Shape& expected) {
    const auto view = tensor.view();
    const auto* data = std::get_if<std::span<const float>>(&view.data);
    if (!data || !std::ranges::equal(view.shape, expected))
        malformed("Invalid concrete ONNX Whisper output tensor");
    return *data;
}

std::span<const float> logits_for(const onnx::Tensor& tensor, Token count, Token vocab) {
    const auto logits = float_tensor(tensor, std::array<Token, 3>{1, count, vocab});
    if (!std::ranges::all_of(logits, [](float value) { return std::isfinite(value); }))
        malformed("Nonfinite ONNX Whisper logits");
    return logits;
}

double probability(std::span<const float> logits, Token token) {
    const double peak = *std::ranges::max_element(logits);
    double sum = 0;
    for (const double value : logits)
        sum += std::exp(value - peak);
    return std::exp(logits[token] - peak) / sum;
}

struct Segments {
    Result result;
    SegmentText text;
    Token last = 0;
    bool open = false;
    bool started = false;

    void timestamp(Token value) {
        if (open)
            finish(value * timestamp_interval);
        open = !open;
        started = true;
        last = value;
    }

    void finish(double end) {
        auto decoded = text.utf8();
        text.bytes.clear();
        if (decoded.empty())
            return;
        if (decoded.size() > max_text_bytes - result.text.size())
            malformed("ONNX Whisper window text exceeds its size limit");
        result.text += decoded;
        result.segments.push_back({last * timestamp_interval, end, std::move(decoded)});
    }
};

struct Prediction {
    Token id;
    double log_probability;
};

Prediction predict(std::span<const float> logits, const Controls& controls, const Segments& segments) {
    const auto allowed_text = [&](Token token) {
        return token == end_token ? segments.started :
            segments.open && token < text_tokens && !controls.suppressed[token];
    };
    const auto first = controls.first_timestamp + (segments.open ? segments.last + 1 : segments.last);
    const auto last = segments.started ? static_cast<Token>(logits.size()) - 1 :
        controls.first_timestamp + max_initial_timestamp;
    const bool stamps_allowed = !segments.open || !segments.text.bytes.empty();
    Token best_text = -1;
    Token best_stamp = -1;
    for (Token id = 0; id <= end_token; ++id) {
        if (allowed_text(id) && (best_text < 0 || logits[id] > logits[best_text]))
            best_text = id;
    }
    if (stamps_allowed) {
        for (auto id = first; id <= last; ++id) {
            if (best_stamp < 0 || logits[id] > logits[best_stamp])
                best_stamp = id;
        }
    }
    if (best_stamp < 0 && best_text < 0)
        malformed("ONNX Whisper has no legal next token");

    const double peak = best_text < 0 ? logits[best_stamp] : best_stamp < 0 ? logits[best_text] :
        std::max(logits[best_text], logits[best_stamp]);
    double stamp_mass = 0;
    if (best_stamp >= 0) {
        for (auto id = first; id <= last; ++id)
            stamp_mass += std::exp(logits[id] - peak);
    }
    if (best_text < 0 || stamp_mass > std::exp(logits[best_text] - peak))
        return {best_stamp, logits[best_stamp] - peak - std::log(stamp_mass)};
    double total = stamp_mass;
    for (Token id = 0; id <= end_token; ++id) {
        if (allowed_text(id))
            total += std::exp(logits[id] - peak);
    }
    return {best_text, logits[best_text] - peak - std::log(total)};
}

std::string selected_device(const onnx::Session& session) {
    if (session.selection().device == PLANB_LLM_DEVICE_CPU)
        return "CPU";
    return std::string(session.provider());
}

class OnnxFile final : public FileBackend {
public:
    OnnxFile(const onnx::Session& encoder, const onnx::Session& decoder, const OnnxWhisperModelInfo& model,
        const OnnxWhisperFrontend& frontend, const Controls& controls, const std::vector<std::string>& text)
        : encoder_(encoder), decoder_(decoder), model_(model), frontend_(frontend), controls_(controls), text_(text) {}

    Result transcribe(std::span<const float> pcm, double duration, const std::string& language,
        std::stop_token stop) override;

private:
    const onnx::Session& encoder_;
    const onnx::Session& decoder_;
    const OnnxWhisperModelInfo& model_;
    const OnnxWhisperFrontend& frontend_;
    const Controls& controls_;
    const std::vector<std::string>& text_;
};

Result OnnxFile::transcribe(std::span<const float> pcm, double duration, const std::string& language,
    std::stop_token stop) {
    const auto requested = controls_.languages.find(language);
    if (language != "auto" && requested == controls_.languages.end())
        throw std::invalid_argument("Unsupported ONNX Whisper language");
    const auto mel = frontend_.extract(pcm, stop);
    const std::array<Token, 3> mel_shape{1, model_.mel_bins, onnx_whisper_frames};
    const std::array encoder_inputs{onnx::Input{"mel", {mel_shape, std::span<const float>(mel)}}};
    const auto cross = encoder_.run(encoder_inputs, encoder_names, stop);
    const std::array<Token, 4> cross_shape{model_.decoder_layers, 1, model_.audio_positions, model_.decoder_width};
    const std::array<Token, 4> self_shape{model_.decoder_layers, 1, model_.decoder_positions, model_.decoder_width};
    (void)float_tensor(cross[0], cross_shape);
    (void)float_tensor(cross[1], cross_shape);

    const std::vector<float> zeros(static_cast<std::size_t>(model_.decoder_layers * model_.decoder_positions *
        model_.decoder_width));
    const onnx::TensorView zero_cache{self_shape, std::span<const float>(zeros)};
    const auto run = [&](std::span<const Token> tokens, Token offset, onnx::TensorView key, onnx::TensorView value) {
        check_stop(stop);
        const std::array<Token, 2> token_shape{1, static_cast<Token>(tokens.size())};
        const std::array<Token, 1> offset_shape{1};
        const std::array input{
            onnx::Input{"tokens", {token_shape, tokens}},
            onnx::Input{"in_n_layer_self_k_cache", key},
            onnx::Input{"in_n_layer_self_v_cache", value},
            onnx::Input{encoder_names[0], cross[0].view()},
            onnx::Input{encoder_names[1], cross[1].view()},
            onnx::Input{"offset", {offset_shape, std::span<const Token>(&offset, 1)}}};
        auto output = decoder_.run(input, decoder_names, stop);
        (void)float_tensor(output[1], self_shape);
        (void)float_tensor(output[2], self_shape);
        return output;
    };

    Token language_token;
    if (language == "auto") {
        const auto output = run(std::array{start_token}, 0, zero_cache, zero_cache);
        const auto scores = logits_for(output[0], 1, model_.vocabulary_size);
        const auto highest = std::ranges::max_element(controls_.languages, {},
            [&](const auto& entry) { return scores[entry.second]; });
        language_token = highest->second;
    } else {
        language_token = requested->second;
    }

    const std::array prompt{start_token, language_token, controls_.transcribe};
    auto output = run(prompt, 0, zero_cache, zero_cache);
    auto scores = logits_for(output[0], static_cast<Token>(prompt.size()), model_.vocabulary_size);
    const auto vocabulary = static_cast<std::size_t>(model_.vocabulary_size);
    const bool potential_silence = probability(scores.first(vocabulary), controls_.no_speech) > 0.6;
    auto offset = static_cast<Token>(prompt.size());
    double confidence = 0;
    Token sampled = 0;
    Segments segments;
    while (sampled < generation_limit && offset < model_.decoder_positions) {
        check_stop(stop);
        const auto next = predict(scores.last(vocabulary), controls_, segments);
        confidence += next.log_probability;
        ++sampled;
        if (next.id == end_token)
            break;
        if (next.id >= controls_.first_timestamp)
            segments.timestamp(next.id - controls_.first_timestamp);
        else
            segments.text.bytes += text_[next.id];
        if (sampled == generation_limit)
            break;
        output = run(std::array{next.id}, offset++, output[1].view(), output[2].view());
        scores = logits_for(output[0], 1, model_.vocabulary_size);
    }
    if (potential_silence && confidence / static_cast<double>(sampled) < -1)
        return {};
    if (segments.open)
        segments.finish(std::max(duration, segments.last * timestamp_interval));
    check_stop(stop);
    return std::move(segments.result);
}

class OnnxBatch final : public BatchBackend {
public:
    OnnxBatch(const OnnxOptions& options, const OnnxWhisperProfile& profile, const llm::ResolvedModel& files,
        std::stop_token stop)
        : model_(profile.model), frontend_(model_.mel_bins),
          tokens_(load_tokens(files.files.at(2), profile.manifest.files.at(2), stop)),
          encoder_(options.runtime, {files.files.at(0), profile.manifest.files.at(0)}, options.provider, stop),
          decoder_(options.runtime, {files.files.at(1), profile.manifest.files.at(1)}, options.provider, stop),
          controls_(encoder_, model_), path_(files.files.front()) {
        check_stop(stop);
        validate_graphs(profile, encoder_, decoder_);
        check_stop(stop);
        if (options.observe)
            options.observe(encoder_.selection(), decoder_.selection());
    }

    Identity identity() const override {
        const auto encoder = selected_device(encoder_);
        const auto decoder = selected_device(decoder_);
        return {Backend::onnx, encoder == decoder ? encoder : "Encoder " + encoder + ", decoder " + decoder, path_};
    }
    std::size_t minimum_samples() const noexcept override { return 0; }
    std::unique_ptr<FileBackend> open_file(std::stop_token stop) override {
        check_stop(stop);
        return std::make_unique<OnnxFile>(encoder_, decoder_, model_, frontend_, controls_, tokens_);
    }

private:
    OnnxWhisperModelInfo model_;
    OnnxWhisperFrontend frontend_;
    std::vector<std::string> tokens_;
    onnx::Session encoder_;
    onnx::Session decoder_;
    Controls controls_;
    std::filesystem::path path_;
};

} // namespace

std::unique_ptr<BatchBackend> make_onnx_whisper(const OnnxOptions& options, const OnnxWhisperProfile& profile,
    std::stop_token stop) {
    const auto files = resolve_onnx_whisper_export(profile.manifest, llm::model_storage(), options.model, stop);
    try {
        return std::make_unique<OnnxBatch>(options, profile, files, stop);
    } catch (const Cancelled&) {
        throw;
    } catch (const llm::ModelError&) {
        throw;
    } catch (const OnnxInitializationError&) {
        throw;
    } catch (const std::runtime_error& error) {
        check_stop(stop);
        throw OnnxInitializationError(error.what());
    }
}

} // namespace planb::whisper::detail
