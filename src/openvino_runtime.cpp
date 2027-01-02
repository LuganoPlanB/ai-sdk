// Copyright (C) 2026-2027 Denis Roio, Plan B foundation
// SPDX-License-Identifier: GPL-3.0-or-later

#include "openvino_internal.hpp"
#include "models_internal.hpp"

#include <algorithm>
#include <exception>
#include <mutex>
#include <utility>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <tlhelp32.h>
#elif defined(__linux__)
#include <link.h>
#endif

namespace planb::openvino {
namespace {

namespace fs = std::filesystem;
using llm::detail::check_stop;
using llm::detail::inside;
using llm::detail::portable_model_path;
using llm::detail::verify_file;

bool same_path(const fs::path& first, const fs::path& second) {
    return inside(first, second) && inside(second, first);
}

std::string library_name(const fs::path& path) {
    auto encoded = path.filename().u8string();
    std::string name(encoded.begin(), encoded.end());
#ifdef _WIN32
    for (auto& ch : name) {
        if (ch >= 'A' && ch <= 'Z')
            ch += 'a' - 'A';
    }
#endif
    return name;
}

bool is_core(const std::string& name) {
    return name == "openvino.dll" || name == "openvinod.dll" ||
        name == "libopenvino.so" || name.starts_with("libopenvino.so.");
}

bool is_runtime(const std::string& name) {
    return is_core(name) || name.starts_with("openvino_") || name.starts_with("libopenvino_") ||
        name.starts_with("tbb") || name.starts_with("libtbb");
}

fs::path canonical(const fs::path& path, RuntimeFailure failure) {
    std::error_code error;
    auto result = fs::canonical(path, error);
    if (error)
        throw RuntimeError(failure, "Cannot resolve an OpenVINO library origin.");
    return result;
}

std::vector<fs::path> loaded_libraries() {
    std::vector<fs::path> found;
#ifdef _WIN32
    HANDLE snapshot = INVALID_HANDLE_VALUE;
    for (int attempt = 0; attempt < 3; ++attempt) {
        snapshot = CreateToolhelp32Snapshot(TH32CS_SNAPMODULE, GetCurrentProcessId());
        if (snapshot != INVALID_HANDLE_VALUE || GetLastError() != ERROR_BAD_LENGTH)
            break;
    }
    if (snapshot == INVALID_HANDLE_VALUE)
        throw RuntimeError(RuntimeFailure::unavailable, "Cannot enumerate loaded OpenVINO libraries.");
    const std::unique_ptr<void, decltype(&CloseHandle)> snapshot_owner(snapshot, CloseHandle);
    MODULEENTRY32W entry{};
    entry.dwSize = sizeof(entry);
    if (!Module32FirstW(snapshot, &entry))
        throw RuntimeError(RuntimeFailure::unavailable, "Cannot enumerate loaded OpenVINO libraries.");
    do {
        if (!is_runtime(library_name(entry.szModule)))
            continue;
        std::wstring name(32768, L'\0');
        const auto size = GetModuleFileNameW(entry.hModule, name.data(), static_cast<DWORD>(name.size()));
        if (size == 0 || size == name.size())
            throw RuntimeError(RuntimeFailure::origin_conflict, "Cannot establish loaded OpenVINO library origin.");
        name.resize(size);
        found.emplace_back(name);
    } while (Module32NextW(snapshot, &entry));
    if (GetLastError() != ERROR_NO_MORE_FILES)
        throw RuntimeError(RuntimeFailure::unavailable, "OpenVINO library enumeration was interrupted.");
#elif defined(__linux__)
    struct State {
        std::vector<fs::path>& found;
        std::exception_ptr error;
    } state{found, {}};
    dl_iterate_phdr([](dl_phdr_info* info, size_t, void* context) {
        auto& current = *static_cast<State*>(context);
        try {
            if (info->dlpi_name && *info->dlpi_name && is_runtime(library_name(info->dlpi_name)))
                current.found.emplace_back(info->dlpi_name);
            return 0;
        } catch (...) {
            current.error = std::current_exception();
            return 1;
        }
    }, &state);
    if (state.error)
        std::rethrow_exception(state.error);
#else
    throw RuntimeError(RuntimeFailure::unavailable, "OpenVINO module verification is unavailable on this platform.");
#endif
    return found;
}

std::shared_ptr<const fs::path> pin_origin(const fs::path& core) {
    static std::mutex mutex;
    static std::weak_ptr<const fs::path> live;
    const std::lock_guard lock(mutex);
    if (auto lease = live.lock()) {
        if (!same_path(*lease, core))
            throw RuntimeError(RuntimeFailure::origin_conflict, "Another OpenVINO runtime origin is active.");
        return lease;
    }
    auto lease = std::make_shared<const fs::path>(core);
    live = lease;
    return lease;
}

} // namespace

void detail::check_loaded_origins(const fs::path& root, const fs::path& core, std::span<const fs::path> pins,
    std::span<const fs::path> loaded, bool require_core) {
    bool core_loaded = false;
    for (const auto& module : loaded) {
        if (!is_runtime(library_name(module)))
            continue;
        const auto path = canonical(module, RuntimeFailure::origin_conflict);
        if (!inside(root, path))
            throw RuntimeError(RuntimeFailure::origin_conflict, "OpenVINO library is loaded outside its trusted root.");
        const auto name = library_name(path);
        if (is_core(name)) {
            if (!same_path(core, path))
                throw RuntimeError(RuntimeFailure::origin_conflict, "A competing OpenVINO core is loaded.");
            core_loaded = true;
        }
        for (const auto& pin : pins) {
            if (library_name(pin) == name && !same_path(pin, path))
                throw RuntimeError(RuntimeFailure::origin_conflict, "An OpenVINO dependency is loaded from another location.");
        }
    }
    if (require_core && !core_loaded)
        throw RuntimeError(RuntimeFailure::unavailable, "The verified OpenVINO core is not loaded.");
}

struct Runtime::Impl {
    fs::path root;
    std::shared_ptr<const fs::path> core;
    std::string version;
    std::vector<fs::path> libraries;
};

Runtime::Runtime(const RuntimePins& pins, std::stop_token stop) {
    check_stop(stop);
    if (!pins.root.is_absolute() || !portable_model_path(pins.core_library) || pins.version.empty() ||
        pins.version.find_first_not_of("0123456789.") != pins.version.npos)
        throw RuntimeError(RuntimeFailure::invalid_pin, "OpenVINO requires an absolute root and pinned core version.");
    auto impl = std::make_shared<Impl>();
    impl->root = canonical(pins.root, RuntimeFailure::unavailable);
    impl->version = pins.version;
    const auto core_path = canonical(impl->root / pins.core_library, RuntimeFailure::unavailable);
    if (!is_core(library_name(core_path)) || !inside(impl->root, core_path))
        throw RuntimeError(RuntimeFailure::integrity, "OpenVINO core escapes the trusted root or has an invalid name.");
    impl->core = pin_origin(core_path);
    bool pinned_core = false;
    for (const auto& file : pins.libraries) {
        if (!portable_model_path(file.name) || !file.bytes)
            throw RuntimeError(RuntimeFailure::invalid_pin, "Invalid OpenVINO library pin.");
        const auto path = canonical(impl->root / file.name, RuntimeFailure::unavailable);
        if (!inside(impl->root, path))
            throw RuntimeError(RuntimeFailure::integrity, "OpenVINO dependency escapes the trusted root.");
        if (std::ranges::any_of(impl->libraries, [&](const fs::path& old) { return same_path(old, path); }))
            throw RuntimeError(RuntimeFailure::invalid_pin, "Duplicate OpenVINO library pin.");
        verify_file(path, file, stop);
        pinned_core |= same_path(core_path, path);
        impl->libraries.push_back(path);
    }
    if (!pinned_core)
        throw RuntimeError(RuntimeFailure::invalid_pin, "OpenVINO core has no integrity pin.");
    impl_ = std::move(impl);
    verify_loaded();
    check_stop(stop);
}

const fs::path& Runtime::origin() const noexcept { return *impl_->core; }
std::string_view Runtime::version() const noexcept { return impl_->version; }

void Runtime::verify_loaded(bool require_core) const {
    detail::check_loaded_origins(impl_->root, origin(), impl_->libraries, loaded_libraries(), require_core);
}

void Runtime::verify_build(std::string_view reported) const {
    const auto expected = version();
    if (!reported.starts_with(expected) || (reported.size() > expected.size() && reported[expected.size()] != '-'))
        throw RuntimeError(RuntimeFailure::version_mismatch, "OpenVINO reports a different runtime version.");
}

} // namespace planb::openvino
