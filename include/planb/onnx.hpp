// Copyright (C) 2026-2027 Denis Roio, Plan B foundation
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <planb/llm.h>
#include <planb/models.hpp>

#include <memory>
#include <variant>

namespace planb::onnx {

class Error : public std::runtime_error {
public:
    Error(planb_llm_status status, const char* message) : std::runtime_error(message), status_(status) {}
    [[nodiscard]] planb_llm_status status() const noexcept { return status_; }

private:
    planb_llm_status status_;
};

struct ExternalFile {
    llm::ModelFile pin;             // name is the exact graph-relative ONNX location.
    std::filesystem::path path;     // Empty uses graph.path.parent_path() / pin.name.
};

struct Graph {
    std::filesystem::path path;
    llm::ModelFile pin;
    std::span<const ExternalFile> external_files = {};
    // Defaults to the graph's directory. An explicitly trusted Hub repository
    // root can also contain verified snapshot links into its blob directory.
    std::filesystem::path external_root = {};
};

// The uint16_t alternative carries IEEE 754 binary16 bits (ONNX FLOAT16).
using TensorData = std::variant<std::span<const float>, std::span<const std::int64_t>,
    std::span<const std::int32_t>, std::span<const std::uint16_t>>;

struct TensorView {
    std::span<const std::int64_t> shape; // Concrete dimensions. An empty shape represents a scalar.
    TensorData data;
};

struct Input {
    std::string_view name;
    TensorView tensor;
};

class Tensor {
public:
    ~Tensor();
    Tensor(Tensor&&) noexcept;
    Tensor& operator=(Tensor&&) noexcept;

    // Valid while this tensor owns its storage. The view can feed a later run.
    [[nodiscard]] TensorView view() const;

private:
    friend class Session;
    struct Impl;
    explicit Tensor(std::unique_ptr<Impl> impl) noexcept;
    std::unique_ptr<Impl> impl_;
};

struct RuntimeInfo {
    std::filesystem::path origin;
    std::string version;
};

enum class ElementType { float32, float16, int64, int32, unsupported };

struct TensorInfo {
    std::string name;
    ElementType element;
    std::vector<std::int64_t> shape; // Symbolic dimensions are reported as -1.
};

class Session {
public:
    // The absolute runtime path must point to the exact SDK-pinned library in
    // a trusted installation. Errors during verification can also be llm::ModelError.
    Session(const std::filesystem::path& runtime, const Graph& graph,
        const planb_llm_session_options* options = nullptr, std::stop_token stop = {});

    [[nodiscard]] RuntimeInfo runtime() const;
    // Providers built into the verified runtime. Device discovery and admission
    // for installed plugins are reported separately by selection().
    [[nodiscard]] std::vector<std::string> available_providers() const;
    [[nodiscard]] std::string_view provider() const noexcept;
    [[nodiscard]] planb_llm_selection selection() const noexcept;
    [[nodiscard]] std::vector<TensorInfo> inputs() const;
    [[nodiscard]] std::vector<TensorInfo> outputs() const;
    [[nodiscard]] std::optional<std::string> model_metadata(std::string_view key) const;

    // Borrows inputs for this call. Results own host tensors in the requested
    // output order and remain valid after the session is destroyed.
    [[nodiscard]] std::vector<Tensor> run(std::span<const Input> inputs,
        std::span<const std::string_view> outputs, std::stop_token stop = {}) const;

private:
    struct Impl;
    std::shared_ptr<Impl> impl_;
};

} // namespace planb::onnx
