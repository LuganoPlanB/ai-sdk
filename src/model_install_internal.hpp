// Copyright (C) 2026-2027 Denis Roio, Plan B foundation
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include "models_internal.hpp"

#include <chrono>
#include <span>

namespace planb::llm::detail {

using ModelSink = std::function<void(std::span<const char>)>;
using TransferDeadline = std::chrono::steady_clock::time_point;
using ModelTransfer = std::function<void(const ModelManifest&, const ModelFile&, std::string_view,
                                         const ModelSink&, std::stop_token, TransferDeadline)>;

inline constexpr auto download_budget = std::chrono::minutes(30);
[[nodiscard]] constexpr auto lock_wait_budget(ModelDestination destination) {
    return destination == ModelDestination::hub ?
        std::chrono::duration_cast<std::chrono::seconds>(download_budget) : std::chrono::seconds(30);
}

// A false result means the server ignored Range. It delivers no body to the sink.
using HubTransfer = std::function<bool(const ModelManifest&, const ModelFile&, std::string_view,
                                       std::uint64_t, const ModelSink&, std::stop_token, TransferDeadline)>;

class RetryableModelTransfer : public ModelError {
public:
    explicit RetryableModelTransfer(const char* message) : ModelError(ModelErrorCode::network, message) {}
};

struct LoopbackModelOrigins {
    std::uint16_t initial_port;
    std::uint16_t redirect_port;
};

bool transfer_model_http(const ModelManifest&, const ModelFile&, std::string_view token,
                         std::uint64_t offset, const ModelSink&, std::stop_token, TransferDeadline,
                         std::optional<LoopbackModelOrigins> = {});

[[nodiscard]] ResolvedModel acquire_with_transport(const ModelManifest& manifest,
                                                   const ModelStorage& storage,
                                                   const ModelAcquisitionOptions& options,
                                                   const ModelTransfer& transfer);

[[nodiscard]] ResolvedModel acquire_hub_with_transport(const ModelManifest&, const ModelStorage&,
                                                       const ModelAcquisitionOptions&, const HubTransfer&,
                                                       const HashProgress& hash_progress = {});

} // namespace planb::llm::detail
