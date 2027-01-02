// Copyright (C) 2026-2027 Denis Roio, Plan B foundation
// SPDX-License-Identifier: GPL-3.0-or-later

#include <planb/detail/llm_internal.hpp>
#include <planb/detail/models_internal.hpp>

int main() {
    planb_llm_cancel cancel;
    const auto token = planb::llm::detail::stop_token(&cancel);
    planb::llm::detail::check_stop(token);
    cancel.source.request_stop();
    return token.stop_requested() ? 0 : 1;
}
