// Copyright (C) 2026-2027 Denis Roio, Plan B foundation
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <planb/onnx.hpp>

namespace planb::onnx::detail {

struct VerifiedGraph {
    std::vector<unsigned char> model;
    struct Shard {
        std::filesystem::path location;
        std::vector<unsigned char> bytes;
    };
    std::vector<Shard> shards;
};

[[nodiscard]] VerifiedGraph verify_graph(const Graph& graph, std::stop_token stop);

} // namespace planb::onnx::detail
