// Copyright (C) 2026-2027 Denis Roio, Plan B foundation
// SPDX-License-Identifier: GPL-3.0-or-later

#include "onnx_graph.hpp"
#include "models_internal.hpp"

#include <charconv>
#include <limits>
#include <map>
#include <set>

namespace planb::onnx::detail {
namespace {

using llm::detail::check_stop;
using llm::detail::inside;
using llm::detail::portable_model_path;
using llm::detail::read_verified_file;
using Bytes = std::span<const unsigned char>;

[[noreturn]] void reject(const char* message) {
    throw llm::ModelError(llm::ModelErrorCode::integrity, message);
}

class ProtoReader {
public:
    struct Field {
        std::uint64_t number;
        unsigned wire;
        std::uint64_t integer = 0;
        Bytes bytes;

        [[nodiscard]] std::string_view text() const {
            return {reinterpret_cast<const char*>(bytes.data()), bytes.size()};
        }
    };

    explicit ProtoReader(Bytes input) : input_(input) {}
    [[nodiscard]] bool empty() const { return input_.empty(); }

    Field next() {
        const auto key = varint();
        Field field{key >> 3, static_cast<unsigned>(key & 7), 0, {}};
        if (field.number == 0 || field.number >= (1u << 29))
            reject("Invalid ONNX protobuf field.");
        switch (field.wire) {
        case 0: field.integer = varint(); break;
        case 1: take(8); break;
        case 2: field.bytes = take(varint()); break;
        case 5: take(4); break;
        default: reject("Unsupported ONNX protobuf field encoding.");
        }
        return field;
    }

private:
    Bytes take(std::uint64_t size) {
        if (size > input_.size())
            reject("Truncated ONNX protobuf field.");
        const auto result = input_.first(static_cast<std::size_t>(size));
        input_ = input_.subspan(result.size());
        return result;
    }

    std::uint64_t varint() {
        std::uint64_t value = 0;
        for (unsigned shift = 0; shift < 64; shift += 7) {
            const auto byte = take(1).front();
            if (shift == 63 && byte > 1)
                break;
            value |= static_cast<std::uint64_t>(byte & 127) << shift;
            if (!(byte & 128))
                return value;
        }
        reject("Invalid ONNX protobuf integer.");
    }

    Bytes input_;
};

std::uint64_t decimal(std::string_view value) {
    std::uint64_t result = 0;
    const auto [end, error] = std::from_chars(value.data(), value.data() + value.size(), result);
    if (error != std::errc{} || end != value.data() + value.size())
        reject("Invalid ONNX external data byte range.");
    return result;
}

using Shards = std::map<std::string_view, const ExternalFile*>;

class ExternalReferences {
public:
    explicit ExternalReferences(const Shards& shards, std::stop_token stop) : shards_(shards), stop_(stop) {}

    void verify(Bytes model) {
        inspect(model, Message::model, 0);
        if (!saw_graph_)
            reject("ONNX model has no main graph.");
        if (used_.size() != shards_.size())
            reject("ONNX external data pins include an unreferenced file.");
    }

private:
    enum class Message { model, main_graph, graph, training, function, node, attribute, sparse, initializer, tensor };

    void inspect(Bytes bytes, Message message, unsigned depth) {
        check_stop(stop_);
        if (depth > 64)
            reject("ONNX protobuf nesting exceeds the supported depth.");
        if (message == Message::tensor || message == Message::initializer) {
            tensor(bytes, message == Message::initializer);
            return;
        }
        for (ProtoReader fields(bytes); !fields.empty();) {
            const auto field = fields.next();
            if (field.wire != 2)
                continue;
            const auto visit = [&](Message child) { inspect(field.bytes, child, depth + 1); };
            const auto number = field.number;
            // Message and field numbers from ONNX onnx.proto. Skip raw tensor
            // bytes and visit every message that can contain a TensorProto.
            switch (message) {
            case Message::model:
                if (number == 7) {
                    if (saw_graph_)
                        reject("ONNX model contains multiple main graph fields.");
                    saw_graph_ = true;
                    visit(Message::main_graph);
                } else if (number == 20) {
                    visit(Message::training);
                } else if (number == 25) {
                    visit(Message::function);
                }
                break;
            case Message::main_graph:
            case Message::graph:
                if (number == 1) visit(Message::node);
                if (number == 5) visit(message == Message::main_graph ? Message::initializer : Message::tensor);
                if (number == 15) visit(Message::sparse);
                break;
            case Message::training:
                if (number == 1 || number == 2) visit(Message::graph);
                break;
            case Message::function:
                if (number == 7) visit(Message::node);
                if (number == 11) visit(Message::attribute);
                break;
            case Message::node:
                if (number == 4 && field.text() == "EPContext")
                    reject("Compiled ONNX provider context graphs are unsupported.");
                if (number == 5) visit(Message::attribute);
                break;
            case Message::attribute:
                if (number == 5 || number == 10) visit(Message::tensor);
                if (number == 6 || number == 11) visit(Message::graph);
                if (number == 22 || number == 23) visit(Message::sparse);
                break;
            case Message::sparse:
                if (number == 1 || number == 2) visit(Message::tensor);
                break;
            default: break;
            }
        }
    }

    void tensor(Bytes bytes, bool main_initializer) {
        bool external = false;
        std::map<std::string_view, std::string_view> properties;
        for (ProtoReader fields(bytes); !fields.empty();) {
            const auto field = fields.next();
            if (field.number == 14 && field.wire == 0)
                external |= field.integer != 0;
            if (field.number != 13 || field.wire != 2)
                continue;
            if (!main_initializer)
                reject("Only main graph dense initializers may use external data.");
            std::string_view key, value;
            for (ProtoReader entry(field.bytes); !entry.empty();) {
                const auto part = entry.next();
                if (part.wire != 2)
                    continue;
                if (part.number == 1) key = part.text();
                if (part.number == 2) value = part.text();
            }
            if (key != "location" && key != "offset" && key != "length" && key != "checksum")
                reject("Unsupported ONNX external data property.");
            if (!properties.emplace(key, value).second)
                reject("Duplicate ONNX external data property.");
        }
        if (!external && properties.empty())
            return;
        if (!main_initializer || !external || !properties.contains("location"))
            reject("Invalid ONNX external tensor reference.");
        const auto shard = shards_.find(properties.at("location"));
        if (shard == shards_.end())
            reject("ONNX external data has no matching portable file pin.");
        const auto offset = properties.contains("offset") ? decimal(properties.at("offset")) : 0;
        const auto length = properties.contains("length") ? decimal(properties.at("length")) : 0;
        const auto size = shard->second->pin.bytes;
        if (offset > size || length > size - offset)
            reject("ONNX external data byte range exceeds the pinned file.");
        used_.insert(shard->first);
    }

    const Shards& shards_;
    std::stop_token stop_;
    std::set<std::string_view> used_;
    bool saw_graph_ = false;
};

} // namespace

VerifiedGraph verify_graph(const Graph& graph, std::stop_token stop) {
    check_stop(stop);
    // The pinned runtime's protobuf array loader takes an int byte length.
    if (graph.pin.bytes > static_cast<std::uint64_t>(std::numeric_limits<int>::max()))
        throw llm::ModelError(llm::ModelErrorCode::storage, "ONNX graph exceeds the runtime's protobuf size limit.");
    // Without external files only the graph pin is needed. Keep the text
    // loader's file verification and error behavior for that common path.
    const auto model_path = graph.external_files.empty() ? graph.path : std::filesystem::canonical(graph.path);
    const auto directory = std::filesystem::absolute(graph.path).parent_path();
    const auto root = graph.external_files.empty() ? std::filesystem::path{} :
        std::filesystem::canonical(graph.external_root.empty() ? directory : graph.external_root);

    Shards pins;
    for (const auto& file : graph.external_files) {
        check_stop(stop);
        if (!portable_model_path(file.pin.name) || !pins.emplace(file.pin.name, &file).second)
            reject("ONNX external data requires unique portable file names.");
    }
    VerifiedGraph verified{read_verified_file(model_path, graph.pin, stop), {}};
    ExternalReferences(pins, stop).verify(verified.model);
    if (!pins.empty() && !inside(root, model_path))
        reject("ONNX graph escapes the external data root.");
    for (const auto& [name, file] : pins) {
        const std::filesystem::path location(name);
        const auto path = std::filesystem::canonical(file->path.empty() ? directory / location : file->path);
        if (!inside(root, path))
            reject("ONNX external data escapes the configured root.");
        verified.shards.push_back({location, read_verified_file(path, file->pin, stop)});
    }
    return verified;
}

} // namespace planb::onnx::detail
