// Copyright (C) 2026-2027 Denis Roio, Plan B foundation
// SPDX-License-Identifier: GPL-3.0-or-later

#include <planb/openvino.hpp>
#include "models_internal.hpp"

#include <algorithm>
#include <cmath>
#include <set>
#include <utility>

namespace planb::openvino {
namespace {

using llm::detail::check_stop;

std::string_view kind(std::string_view id) {
    const auto dot = id.find('.');
    const auto group = id.substr(0, dot);
    if (group != "CPU" && group != "NPU" && group != "GPU")
        return {};
    if (dot == id.npos)
        return group;
    id.remove_prefix(dot + 1);
    while (true) {
        const auto next = id.find('.');
        const auto component = id.substr(0, next);
        if (component.empty() || component.find_first_not_of("0123456789") != component.npos)
            return {};
        if (next == id.npos)
            return group;
        id.remove_prefix(next + 1);
    }
}

std::vector<Device> possible_targets(std::string_view request, std::span<const Device> visible, bool rank_gpu) {
    std::vector<Device> targets;
    std::set<std::string_view> used;
    for (const auto& device : visible) {
        if (matches_device(device.id, request) && used.insert(device.id).second)
            targets.push_back(device);
    }
    if (targets.empty())
        return targets;
    if (request == "GPU" && rank_gpu) {
        if (targets.size() > 1)
            std::erase_if(targets, [](const Device& device) { return device.id == "GPU"; });
        const auto score = [](const Device& device) { return std::isfinite(device.int8_gops) ?
            std::max(0.0f, device.int8_gops) : 0.0f; };
        std::ranges::stable_sort(targets, [&](const Device& a, const Device& b) { return score(a) > score(b); });
    } else {
        targets = {{std::string(request), 0}};
    }
    return targets;
}

Attempt make_attempt(const SetupOptions& options, std::string_view requested, const std::string& target) {
    const auto device = kind(target);
    const bool driver = device == "NPU" && options.npu_driver_compiler;
    const bool static_pipeline = options.static_pipeline && (device != "GPU" || !options.rank_gpu_adapters);
    auto cache = options.cache_root;
    if (!cache.empty()) {
        cache /= target;
        if (driver)
            cache /= "driver";
        if (!options.model_cache_key.empty())
            cache /= options.model_cache_key;
    }
    return {std::string(requested), target, std::move(cache), static_pipeline, driver};
}

} // namespace

bool matches_device(std::string_view visible, std::string_view requested) {
    if (kind(visible).empty() || kind(requested).empty())
        return false;
    return visible == requested || (kind(requested) == requested && kind(visible) == requested);
}

Selection select(const SetupOptions& options, const DeviceQuery& discover, const Initialize& initialize,
    std::stop_token stop) {
    check_stop(stop);
    if (options.requested.empty() || !discover || !initialize ||
        (!options.model_cache_key.empty() && (!llm::detail::portable_model_path(options.model_cache_key) ||
        options.model_cache_key.find('/') != options.model_cache_key.npos)))
        throw std::invalid_argument("OpenVINO needs device preferences and a portable cache key.");
    Selection report;
    for (const auto request : options.requested) {
        if (kind(request).empty())
            throw std::invalid_argument("Invalid OpenVINO device preference.");
        if (std::ranges::find(report.requested, request) == report.requested.end())
            report.requested.emplace_back(request);
    }
    report.visible = discover(stop);
    check_stop(stop);

    const auto try_device = [&](const Attempt& attempt) {
        check_stop(stop);
        auto result = initialize(attempt, stop);
        check_stop(stop);
        report.attempts.push_back({attempt, result.status});
        if (result.status == AttemptStatus::selected) {
            report.selected = attempt.target;
            report.execution_devices = std::move(result.execution_devices);
        }
        return result.status;
    };

    std::set<std::string> attempted;
    for (const auto& request : report.requested) {
        check_stop(stop);
        const auto targets = possible_targets(request, report.visible, options.rank_gpu_adapters);
        if (targets.empty()) {
            report.attempts.push_back({make_attempt(options, request, request), AttemptStatus::not_visible});
            continue;
        }
        for (const auto& device : targets) {
            if (!attempted.insert(device.id).second)
                continue;
            auto attempt = make_attempt(options, request, device.id);
            const auto result = try_device(attempt);
            if (result == AttemptStatus::selected)
                return report;
            if (result == AttemptStatus::initialization_failed && kind(device.id) == "CPU" &&
                attempt.static_pipeline && options.retry_cpu_without_static) {
                attempt.static_pipeline = false;
                if (!attempt.cache.empty())
                    attempt.cache /= "fallback";
                if (try_device(attempt) == AttemptStatus::selected)
                    return report;
            }
        }
    }
    return report;
}

} // namespace planb::openvino
