// Copyright (C) 2026-2027 Denis Roio, Plan B foundation
// SPDX-License-Identifier: GPL-3.0-or-later

#include <planb/openvino.hpp>
#include "genai_probe_pins.hpp"

#include <openvino/genai/version.hpp>
#include <openvino/genai/whisper_pipeline.hpp>
#include <openvino/openvino.hpp>
#include <openvino/op/relu.hpp>

#include <array>
#include <iostream>
#include <type_traits>
#include <utility>

namespace {

namespace pb = planb::openvino;
namespace fs = std::filesystem;
static_assert(std::is_constructible_v<ov::genai::WhisperPipeline, const fs::path&, const std::string&, const ov::AnyMap&>);

void require(bool condition, const char* message) {
    if (!condition)
        throw std::runtime_error(message);
}

bool matches_version(std::string_view build, std::string_view version) {
    return build.starts_with(version) && (build.size() == version.size() || build[version.size()] == '-');
}

} // namespace

int main() {
    try {
        const pb::Runtime runtime({fs::path(probe_root), probe_core, probe_runtime_version, probe_pins});
        runtime.verify_loaded(true);
        const auto runtime_build = ov::get_openvino_version().buildNumber;
        const auto genai_build = ov::genai::get_version().buildNumber;
        require(runtime_build && genai_build && matches_version(genai_build, probe_genai_version),
            "GenAI runtime version differs from the verified bundle.");
        runtime.verify_build(runtime_build);
        ov::Core core;
        core.add_extension((fs::path(probe_root) / probe_tokenizers).string());
        runtime.verify_loaded(true);
        const auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{2});
        const auto relu = std::make_shared<ov::op::v0::Relu>(input);
        const auto model = std::make_shared<ov::Model>(ov::OutputVector{relu}, ov::ParameterVector{input});
        const std::array<std::string_view, 1> requested{"CPU"};
        ov::CompiledModel compiled;
        const auto report = pb::select({.requested = requested, .static_pipeline = false},
            [&](std::stop_token) {
                std::vector<pb::Device> devices;
                for (auto& device : core.get_available_devices())
                    devices.push_back({std::move(device)});
                runtime.verify_loaded(true);
                return devices;
            },
            [&](const pb::Attempt& attempt, std::stop_token) {
                compiled = core.compile_model(model, attempt.target);
                runtime.verify_loaded(true);
                return pb::AttemptResult{pb::AttemptStatus::selected, compiled.get_property(ov::execution_devices)};
            });
        require(report.selected == "CPU" && !report.execution_devices.empty(), "CPU graph did not initialize.");
        const auto versions = core.get_versions(report.selected);
        for (const auto& [device, version] : versions) {
            require(version.buildNumber != nullptr, "Plugin version is unavailable.");
            runtime.verify_build(version.buildNumber);
            std::cout << "plugin " << device << ' ' << version.buildNumber << '\n';
        }
        require(!versions.empty(), "CPU plugin version was not reported.");
        auto request = compiled.create_infer_request();
        auto input_tensor = request.get_input_tensor();
        auto* audio = input_tensor.data<float>();
        audio[0] = -1.5f;
        audio[1] = 2.0f;
        request.infer();
        auto output = request.get_output_tensor();
        const auto* values = output.data<const float>();
        require(values[0] == 0.0f && values[1] == 2.0f, "Synthetic OpenVINO tensor values differ.");
        std::cout << "runtime " << runtime_build << '\n' << "genai " << genai_build << '\n'
                  << "origin " << runtime.origin() << '\n' << "tokenizers " << probe_tokenizers << '\n'
                  << "requested " << report.requested.front() << "\nselected " << report.selected << '\n'
                  << "reported execution device " << report.execution_devices.front() << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
