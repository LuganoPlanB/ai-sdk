// Copyright (C) 2026-2027 Denis Roio, Plan B foundation
// SPDX-License-Identifier: GPL-3.0-or-later

#include <planb/openvino.hpp>

#ifdef PLANB_TEST_OPENVINO_ORIGINS
#include "openvino_internal.hpp"
#endif

#include <array>
#include <fstream>
#include <iostream>
#include <random>

namespace {

namespace fs = std::filesystem;
using namespace planb::openvino;

void require(bool condition, const char* message) {
    if (!condition)
        throw std::runtime_error(message);
}

void selection() {
    constexpr std::array<std::string_view, 3> wanted{"NPU", "GPU", "CPU"};
    const SetupOptions options{.requested = wanted, .cache_root = "cache", .model_cache_key = "whisper-fixture"};
    const std::vector<Device> devices{{"GPU.2", 12}, {"GPU.1", 45}, {"GPU.0", 45},
        {"GPU", 0}, {"GPU.1", 12}, {"CPU", 0}, {"GPU.fake", 99}};
    unsigned attempts = 0;
    const auto selected = select(options, [&](std::stop_token) { return devices; },
        [&](const Attempt& attempt, std::stop_token) {
            ++attempts;
            if (attempt.target.starts_with("GPU")) {
                require(!attempt.static_pipeline && !attempt.npu_driver_compiler &&
                    attempt.cache == fs::path("cache") / attempt.target / "whisper-fixture",
                    "GPU adapter setup or cache namespace differs.");
                return AttemptResult{AttemptStatus::plugin_unavailable, {}};
            }
            require(attempt.target == "CPU", "Unexpected device fallback.");
            auto path = fs::path("cache") / "CPU" / "whisper-fixture";
            if (attempt.static_pipeline) {
                require(attempt.cache == path, "Static CPU cache differs.");
                return AttemptResult{AttemptStatus::initialization_failed, {}};
            }
            require(attempt.cache == path / "fallback", "CPU fallback cache is not separate.");
            return AttemptResult{AttemptStatus::selected, {"CPU"}};
        });
    require(selected.requested == std::vector<std::string>{"NPU", "GPU", "CPU"} &&
        selected.selected == "CPU" && selected.execution_devices == std::vector<std::string>{"CPU"} &&
        attempts == 5 && selected.attempts.size() == 6, "Requested, visible and selected targets disagreed.");
    require(selected.attempts[0].status == AttemptStatus::not_visible &&
        selected.attempts[1].attempt.target == "GPU.1" &&
        selected.attempts[2].attempt.target == "GPU.0" &&
        selected.attempts[3].attempt.target == "GPU.2", "Invisible NPU or stable GPU ranking differs.");
    constexpr std::array<std::string_view, 1> forced{"GPU.2"};
    const auto explicit_gpu = select({.requested = forced}, [&](std::stop_token) { return devices; },
        [&](const Attempt& attempt, std::stop_token) {
            require(attempt.target == "GPU.2", "Exact OpenVINO request tried another adapter.");
            return AttemptResult{AttemptStatus::initialization_failed, {}};
        });
    require(explicit_gpu.selected.empty() && explicit_gpu.attempts.size() == 1, "Explicit failure silently fell back.");
    constexpr std::array<std::string_view, 1> pinned_npu{"NPU"};
    const auto npu = select({.requested = pinned_npu, .cache_root = "cache", .model_cache_key = "model"},
        [](std::stop_token) { return std::vector<Device>{{"NPU.0"}}; },
        [](const Attempt& attempt, std::stop_token) {
            require(attempt.npu_driver_compiler && attempt.cache == fs::path("cache/NPU/driver/model"),
                "Driver-compiled NPU namespace differs.");
            return AttemptResult{AttemptStatus::selected, {"NPU.0"}};
        });
    require(npu.selected == "NPU" && npu.execution_devices.front() == "NPU.0",
        "Requested NPU and runtime execution-device identity were conflated.");
}

void cancellation() {
    constexpr std::array<std::string_view, 2> wanted{"CPU", "GPU"};
    const auto devices = [](std::stop_token) { return std::vector<Device>{{"CPU"}, {"GPU.0"}}; };
    for (const bool during_discovery : {false, true}) {
        std::stop_source stop;
        size_t attempts = 0;
        try {
            (void)select({.requested = wanted},
                [&](std::stop_token token) {
                    if (during_discovery)
                        stop.request_stop();
                    return devices(token);
                },
                [&](const Attempt&, std::stop_token) {
                    ++attempts;
                    stop.request_stop();
                    return AttemptResult{AttemptStatus::initialization_failed, {}};
                }, stop.get_token());
            throw std::runtime_error("Stopped OpenVINO setup continued.");
        } catch (const planb::llm::ModelError& error) {
            require(error.code() == planb::llm::ModelErrorCode::cancelled &&
                attempts == (during_discovery ? 0u : 1u), "Cancellation entered another OpenVINO attempt.");
        }
    }
    size_t calls = 0;
    try {
        (void)select({.requested = wanted}, devices,
            [&](const Attempt&, std::stop_token) -> AttemptResult {
                ++calls;
                throw std::logic_error("model or cache failure");
            });
        throw std::runtime_error("Fatal setup error was swallowed.");
    } catch (const std::logic_error&) {
        require(calls == 1, "Fatal setup error permitted another attempt.");
    }
}

#ifdef PLANB_TEST_OPENVINO_ORIGINS
template<class Work>
void expect_runtime_error(RuntimeFailure failure, Work work) {
    try {
        work();
    } catch (const RuntimeError& error) {
        require(error.failure() == failure, error.what());
        return;
    }
    throw std::runtime_error("Expected OpenVINO runtime error.");
}

void origins() {
    struct Scratch {
        fs::path root;
        ~Scratch() {
            std::error_code error;
            fs::remove_all(root, error);
        }
    } scratch;
    std::random_device random;
    for (int attempt = 0; attempt < 20; ++attempt) {
        const auto candidate = fs::temp_directory_path() / ("planb-openvino-" + std::to_string(random()));
        if (fs::create_directory(candidate)) {
            scratch.root = fs::canonical(candidate);
            break;
        }
    }
    require(!scratch.root.empty(), "Could not create an OpenVINO fixture directory.");
    const auto primary = scratch.root / "primary";
    const auto other = scratch.root / "other";
    fs::create_directory(primary);
    fs::create_directory(other);
    const auto file = primary / "openvino.dll";
    const auto wrong = other / "openvino.dll";
    std::ofstream(file, std::ios::binary) << "abc";
    std::ofstream(wrong, std::ios::binary) << "abc";
    const std::array<planb::llm::ModelFile, 1> pins{{
        {"openvino.dll", 3, "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"}
    }};
    const Runtime runtime({primary, "openvino.dll", "2026.5.1", pins});
    const Runtime shared({primary, "openvino.dll", "2026.5.1", pins});
    require(runtime.origin() == shared.origin(), "Same runtime origin did not share its lease.");
    runtime.verify_build("2026.5.1-23908-test");
    for (const auto version : {"2026.5.10", "2026.5.0-23908", "2026.5.1inline"})
        expect_runtime_error(RuntimeFailure::version_mismatch, [&] { runtime.verify_build(version); });
    expect_runtime_error(RuntimeFailure::origin_conflict,
        [&] { const Runtime competing({other, "openvino.dll", "2026.5.1", pins}); });
    const std::array loaded{file};
    detail::check_loaded_origins(primary, file, loaded, loaded, true);
    const std::array competing{file, wrong};
    expect_runtime_error(RuntimeFailure::origin_conflict,
        [&] { detail::check_loaded_origins(primary, file, loaded, competing, true); });
    expect_runtime_error(RuntimeFailure::unavailable,
        [&] { detail::check_loaded_origins(primary, file, loaded, {}, true); });
    const auto sub = primary / "another";
    fs::create_directory(sub);
    const auto unexpected = sub / "openvino_intel_gpu_plugin.dll";
    const auto expected = primary / unexpected.filename();
    std::ofstream(unexpected) << "abc";
    const std::array expected_paths{file, expected};
    const std::array actual_paths{file, unexpected};
    expect_runtime_error(RuntimeFailure::origin_conflict,
        [&] { detail::check_loaded_origins(primary, file, expected_paths, actual_paths, true); });
    expect_runtime_error(RuntimeFailure::unavailable,
        [&] { const Runtime missing({primary, "openvino.dll", "2026.5.1",
            std::array{pins[0], planb::llm::ModelFile{expected.filename().string(), 3, pins[0].sha256}}}); });
    std::ofstream(file, std::ios::binary | std::ios::trunc) << "def";
    try {
        const Runtime tampered({primary, "openvino.dll", "2026.5.1", pins});
        throw std::runtime_error("Unexpected acceptance of modified pinned library.");
    } catch (const planb::llm::ModelError& error) {
        require(error.code() == planb::llm::ModelErrorCode::integrity, "Wrong failure for modified pin.");
    }
}
#endif

} // namespace

int main(int argc, char** argv) {
    try {
        require(argc == 2, "Expected an OpenVINO fixture case.");
        const std::string_view test(argv[1]);
        if (test == "selection")
            selection();
        else if (test == "cancellation")
            cancellation();
#ifdef PLANB_TEST_OPENVINO_ORIGINS
        else if (test == "origins")
            origins();
#endif
        else
            throw std::invalid_argument("Unknown OpenVINO fixture case.");
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
