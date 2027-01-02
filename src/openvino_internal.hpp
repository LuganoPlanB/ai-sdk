// Copyright (C) 2026-2027 Denis Roio, Plan B foundation
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <planb/openvino.hpp>

namespace planb::openvino::detail {

void check_loaded_origins(const std::filesystem::path& root, const std::filesystem::path& core,
    std::span<const std::filesystem::path> pins, std::span<const std::filesystem::path> loaded, bool require_core);

} // namespace planb::openvino::detail
