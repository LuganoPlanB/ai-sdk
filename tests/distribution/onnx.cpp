// Copyright (C) 2026-2027 Denis Roio, Plan B foundation
// SPDX-License-Identifier: GPL-3.0-or-later

#include <planb/onnx.hpp>

#ifdef PLANB_TEST_ONNX_TEXT
#include "ort_cpu.hpp"
#endif

#include <algorithm>
#include <array>
#include <fstream>
#include <iostream>

namespace {

namespace fs = std::filesystem;
using namespace planb::onnx;
using planb::llm::ModelError;
using planb::llm::ModelErrorCode;
using planb::llm::ModelFile;

void require(bool condition, const char* message) {
    if (!condition)
        throw std::runtime_error(message);
}

void write(const fs::path& path, std::string_view bytes) {
    std::ofstream file(path, std::ios::binary);
    file.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    file.close();
    require(static_cast<bool>(file), "Could not write synthetic ONNX fixture.");
}

// Generate small ONNX protobuf fixtures from the published field definitions.
std::string varint(std::uint64_t value) {
    std::string result;
    while (value > 127) {
        result += static_cast<char>((value & 127) | 128);
        value >>= 7;
    }
    return result + static_cast<char>(value);
}

std::string integer(unsigned field, std::uint64_t value) {
    return varint(field << 3) + varint(value);
}

std::string bytes(unsigned field, std::string_view value) {
    return varint((field << 3) | 2) + varint(value.size()) + std::string(value);
}

std::string node(std::string_view op, std::initializer_list<std::string_view> inputs,
    std::string_view output, std::string attributes = {}) {
    std::string fields;
    for (auto input : inputs)
        fields += bytes(1, input);
    return bytes(1, fields + bytes(2, output) + bytes(4, op) + attributes);
}

std::string value_info(unsigned field, std::string_view name, unsigned type, unsigned rank = 1) {
    std::string dimensions = bytes(1, bytes(2, "items"));
    if (rank == 2)
        dimensions += bytes(1, bytes(2, "length"));
    return bytes(field, bytes(1, name) + bytes(2, bytes(1, integer(1, type) + bytes(2, dimensions))));
}

std::string model(const std::string& graph) {
    return integer(1, 8) + bytes(7, bytes(2, "synthetic") + graph) + bytes(8, integer(2, 13));
}

std::string initializer(std::string_view location, std::string_view length = "4") {
    return integer(1, 1) + integer(2, 1) + bytes(8, "bias") + integer(14, 1) +
        bytes(13, bytes(1, "location") + bytes(2, location)) +
        bytes(13, bytes(1, "offset") + bytes(2, "4")) +
        bytes(13, bytes(1, "length") + bytes(2, length));
}

void generate(const fs::path& root) {
    fs::create_directories(root / "model/weights");
    const auto directory = root / "model";
    write(directory / "mixed.onnx", model(
        node("Identity", {"audio"}, "audio_out") + node("Identity", {"tokens"}, "tokens_out") +
        value_info(11, "audio", 1) + value_info(11, "tokens", 7) +
        value_info(12, "audio_out", 1) + value_info(12, "tokens_out", 7)));
    write(directory / "forward.onnx", model(value_info(11, "audio", 1) + value_info(12, "audio", 1)));
    const auto external = [&](std::string_view location, std::string_view length = "4") {
        return model(node("Add", {"audio", "bias"}, "output") + bytes(5, initializer(location, length)) +
            value_info(11, "audio", 1) + value_info(12, "output", 1));
    };
    write(directory / "external.onnx", external("weights/data.bin"));
    write(directory / "escape.onnx", external("../outside.bin"));
    write(directory / "range.onnx", external("weights/data.bin", "5"));
    write(directory / "attribute.onnx", model(node("Constant", {}, "output",
        bytes(5, bytes(1, "value") + bytes(5, initializer("weights/data.bin")) + integer(20, 4))) +
        value_info(12, "output", 1)));
    const std::string_view shard("\0\0\0\0\0\0\0\x40", 8); // Float32 2.0 begins at byte four.
    write(directory / "weights/data.bin", shard);
    write(root / "outside.bin", shard);

    const auto cast = bytes(5, bytes(1, "to") + integer(3, 1) + integer(20, 2));
    for (const bool types : {false, true}) {
        auto graph = node("Cast", {"input_ids"}, "ids", cast) +
            node("Cast", {"attention_mask"}, "mask", cast) +
            value_info(11, "input_ids", 7, 2) + value_info(11, "attention_mask", 7, 2);
        if (types) {
            graph += node("Cast", {"token_type_ids"}, "types", cast) + value_info(11, "token_type_ids", 7, 2);
            graph += node("Sum", {"ids", "mask", "types"}, "last_hidden_state");
        } else {
            graph += node("Sum", {"ids", "mask"}, "logits");
        }
        graph += value_info(12, types ? "last_hidden_state" : "logits", 1, 2);
        write(directory / (types ? "types.onnx" : "tokens.onnx"), model(graph));
    }
}

ModelFile pin(const fs::path& root, std::string_view name) {
    const auto file = root / "model" / name;
    std::string digest;
    std::ifstream input(file.string() + ".sha256");
    input >> digest;
    require(digest.size() == 64, "No synthetic fixture digest.");
    return {std::string(name), fs::file_size(file), std::move(digest)};
}

Graph graph(const fs::path& root, std::string_view name, std::span<const ExternalFile> shards = {}) {
    return {root / "model" / name, pin(root, name), shards};
}

template<typename Run>
void require_ort_error(planb_llm_status status, Run run) {
    try {
        run();
    } catch (const Error& error) {
        require(error.status() == status, error.what());
        return;
    }
    throw std::runtime_error("Expected an ONNX error.");
}

template<typename Run>
void require_model_error(ModelErrorCode code, Run run) {
    try {
        run();
    } catch (const ModelError& error) {
        require(error.code() == code, error.what());
        return;
    }
    throw std::runtime_error("Expected a model error.");
}

void tensors(const fs::path& runtime, const fs::path& root) {
    constexpr std::array<int64_t, 1> shape{3};
    constexpr std::array<float, 3> audio{0.25f, -0.5f, 0.125f};
    constexpr std::array<int64_t, 3> tokens{9, 4, 17};
    const std::array<Input, 2> inputs{{
        {"audio", {shape, std::span<const float>(audio)}},
        {"tokens", {shape, std::span<const int64_t>(tokens)}}
    }};
    constexpr std::array<std::string_view, 2> outputs{"tokens_out", "audio_out"};
    const auto model_graph = graph(root, "mixed.onnx");
    std::vector<Tensor> surviving;
    {
        Session session(runtime, model_graph);
        require(session.runtime().origin == fs::canonical(runtime) && session.runtime().version == "1.32.0",
            "The verified runtime origin or version differs.");
        const auto providers = session.available_providers();
        require(std::ranges::find(providers, "CPUExecutionProvider") != providers.end() &&
                session.provider() == "CPUExecutionProvider" && session.selection().phases == PLANB_LLM_PHASE_READY &&
                !session.selection().run_succeeded, "Missing CPU discovery or incorrect selection.");
        surviving = session.run(inputs, outputs);
        require(session.selection().run_succeeded, "Run was not recorded.");
        const std::array<Input, 2> feedback{{
            {"audio", surviving[1].view()}, {"tokens", surviving[0].view()}
        }};
        require(std::ranges::equal(std::get<std::span<const int64_t>>(session.run(feedback, outputs)[0].view().data),
            tokens), "Previous outputs could not feed a later run.");
        constexpr std::array<int64_t, 1> shorter{1};
        const std::array<Input, 2> short_inputs{{
            {"audio", {shorter, std::span<const float>(audio).first(1)}},
            {"tokens", {shorter, std::span<const int64_t>(tokens).first(1)}}
        }};
        auto dynamic = session.run(short_inputs, outputs);
        require(std::ranges::equal(dynamic[0].view().shape, shorter), "Dynamic dimension was not retained.");
        for (const auto invalid : {4, -1}) {
            const std::array<int64_t, 1> wrong{invalid};
            auto bad = inputs;
            bad[0].tensor.shape = wrong;
            require_ort_error(PLANB_LLM_INVALID_ARGUMENT, [&] { (void)session.run(bad, outputs); });
        }
        constexpr std::array<std::string_view, 2> duplicate{"tokens_out", "tokens_out"};
        require_ort_error(PLANB_LLM_INVALID_ARGUMENT, [&] { (void)session.run(inputs, duplicate); });
        constexpr std::array<std::string_view, 2> missing{"tokens_out", "missing"};
        require_ort_error(PLANB_LLM_INFERENCE_ERROR, [&] { (void)session.run(inputs, missing); });
        const auto bad_type = std::array<Input, 2>{{inputs[0], {"tokens", inputs[0].tensor}}};
        require_ort_error(PLANB_LLM_INFERENCE_ERROR, [&] { (void)session.run(bad_type, outputs); });
        std::stop_source cancelled;
        cancelled.request_stop();
        require_model_error(ModelErrorCode::cancelled, [&] { (void)session.run(inputs, outputs, cancelled.get_token()); });
    }
    require(std::ranges::equal(surviving[0].view().shape, shape) &&
            std::ranges::equal(std::get<std::span<const int64_t>>(surviving[0].view().data), tokens) &&
            std::ranges::equal(std::get<std::span<const float>>(surviving[1].view().data), audio),
            "Named output type, order, value or lifetime differs.");
    {
        std::array<float, 3> borrowed = audio;
        const std::array<Input, 1> forwarded{{{"audio", {shape, std::span<const float>(borrowed)}}}};
        const Session forward(runtime, graph(root, "forward.onnx"));
        surviving = forward.run(forwarded, std::array<std::string_view, 1>{"audio"});
        borrowed.fill(0.0f);
        require(std::ranges::equal(std::get<std::span<const float>>(surviving[0].view().data), audio),
            "A forwarded output still aliases the caller's input storage.");
    }
    std::stop_source cancelled;
    cancelled.request_stop();
    require_model_error(ModelErrorCode::cancelled, [&] { Session open(runtime, model_graph, nullptr, cancelled.get_token()); });
    write(root / "wrong-runtime", "unverified runtime bytes");
    require_model_error(ModelErrorCode::integrity, [&] { Session open(root / "wrong-runtime", model_graph); });

    const auto missing_provider = (root / "missing.dll").string();
    const auto digest = pin(root, "weights/data.bin").sha256;
    const planb_llm_installed_provider installed{missing_provider.c_str(), 8, digest.c_str()};
    planb_llm_session_options options{sizeof(options), PLANB_LLM_ONNX_HARDWARE, &installed, 1, 5000};
    const Session fallback(runtime, model_graph, &options);
    require(fallback.provider() == "CPUExecutionProvider" &&
        fallback.selection().requested == PLANB_LLM_ONNX_HARDWARE &&
        fallback.selection().reason != PLANB_LLM_SELECTED, "Unavailable hardware did not retain the CPU session.");
    options.mode = PLANB_LLM_ONNX_FORCE_NPU;
    require_ort_error(PLANB_LLM_PROVIDER_UNAVAILABLE, [&] { Session open(runtime, model_graph, &options); });
}

void external(const fs::path& runtime, const fs::path& root) {
    const std::array<ExternalFile, 1> pins{{{pin(root, "weights/data.bin"), {}}}};
    const auto model_graph = graph(root, "external.onnx", pins);
    Session session(runtime, model_graph);
    constexpr std::array<int64_t, 1> shape{2};
    constexpr std::array<float, 2> audio{1.5f, -3.0f};
    const std::array<Input, 1> inputs{{{"audio", {shape, std::span<const float>(audio)}}}};
    constexpr std::array<std::string_view, 1> outputs{"output"};
    const auto result = session.run(inputs, outputs);
    require(std::ranges::equal(std::get<std::span<const float>>(result[0].view().data),
        std::array{3.5f, -1.0f}), "Verified external tensor bytes were not used at the pinned offset.");

    require_model_error(ModelErrorCode::integrity, [&] { Session open(runtime, graph(root, "external.onnx")); });
    require_model_error(ModelErrorCode::integrity, [&] { Session open(runtime, graph(root, "attribute.onnx", pins)); });
    require_model_error(ModelErrorCode::integrity, [&] { Session open(runtime, graph(root, "range.onnx", pins)); });
    auto other = pins;
    other[0].pin.name = "../outside.bin";
    require_model_error(ModelErrorCode::integrity, [&] { Session open(runtime, graph(root, "escape.onnx", other)); });
    other = pins;
    other[0].pin.sha256.assign(64, '0');
    require_model_error(ModelErrorCode::integrity, [&] { Session open(runtime, graph(root, "external.onnx", other)); });
    other = pins;
    other[0].path = root / "outside.bin";
    require_model_error(ModelErrorCode::integrity, [&] { Session open(runtime, graph(root, "external.onnx", other)); });
    auto trusted = graph(root, "external.onnx", other);
    trusted.external_root = root;
    require(Session(runtime, trusted).provider() == "CPUExecutionProvider",
        "An explicitly contained and pinned shared blob was rejected.");
#ifndef _WIN32
    // Existing Hub symlinks are supported when their canonical blobs stay inside the trusted root.
    fs::remove(root / "model/weights/data.bin");
    fs::create_symlink(root / "outside.bin", root / "model/weights/data.bin");
    require_model_error(ModelErrorCode::integrity, [&] { Session open(runtime, model_graph); });
    auto in_root = model_graph;
    in_root.external_root = root;
    require(Session(runtime, in_root).provider() == "CPUExecutionProvider", "Contained link was rejected.");
#endif
}

#ifdef PLANB_TEST_ONNX_TEXT
void text_adapter(const fs::path& runtime, const fs::path& root) {
    using namespace planb::llm::detail;
    for (const bool types : {false, true}) {
        const auto model_graph = graph(root, types ? "types.onnx" : "tokens.onnx");
        const OrtCpuSession session(runtime, model_graph.path, model_graph.pin, nullptr, {});
        TokenBatch batch{{2, 2}, {4, 2, 8, 3}, {1, 1, 1, 0}, {}};
        if (types)
            batch.types = {0, 0, 1, 1};
        const auto prediction = session.run(batch, types ? "last_hidden_state" : "logits", {});
        const std::array expected{5.0f, 3.0f, types ? 10.0f : 9.0f, types ? 4.0f : 3.0f};
        require(std::ranges::equal(session.output(prediction, batch.shape), expected),
            "The text adapter changed input names, padding data or float output.");
        require(session.selection().run_succeeded, "The text adapter lost successful run status.");
    }
}
#endif

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 3 && std::string_view(argv[1]) == "generate") {
            generate(fs::path(argv[2]));
            return 0;
        }
        require(argc == 4, "Expected fixture case, verified runtime and work directory.");
        const std::string_view test(argv[1]);
        const fs::path runtime(argv[2]), root(argv[3]);
        if (test == "tensors")
            tensors(runtime, root);
        else if (test == "external")
            external(runtime, root);
#ifdef PLANB_TEST_ONNX_TEXT
        else if (test == "text")
            text_adapter(runtime, root);
#endif
        else
            throw std::runtime_error("Unknown ONNX fixture case.");
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
