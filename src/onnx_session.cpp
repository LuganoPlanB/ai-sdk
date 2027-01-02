// Copyright (C) 2026-2027 Denis Roio, Plan B foundation
// SPDX-License-Identifier: GPL-3.0-or-later

#include "onnx_graph.hpp"
#include "onnx_internal.hpp"
#include "provider_selection.hpp"
#include "models_internal.hpp"
#include "ort_runtime_pin.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <limits>
#include <map>
#include <mutex>
#include <unordered_map>
#include <utility>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#else
#include <dlfcn.h>
#endif

#if defined(_M_X64) && defined(_MSC_VER)
#include <intrin.h>
#elif defined(__x86_64__)
#include <cpuid.h>
#endif

namespace planb::onnx {
namespace detail {

using llm::ModelError;
using llm::ModelFile;
using llm::detail::check_stop;
using llm::detail::bounded_provider_setup;
using llm::detail::forced_device;
using llm::detail::ProviderDevice;
using llm::detail::ProviderSelection;
using llm::detail::ProviderSetup;
using llm::detail::select_device;
using llm::detail::utf8_path;
using llm::detail::verify_file;
using llm::detail::ort_runtime_version;
using llm::detail::ort_runtime_bytes;
using llm::detail::ort_runtime_digest;
using llm::detail::ort_shared_runtime_name;
using llm::detail::ort_shared_runtime_bytes;
using llm::detail::ort_shared_runtime_digest;

namespace {

template<class T, auto Release>
struct OrtRelease {
    const OrtApi* api;
    void operator()(T* resource) const noexcept { (api->*Release)(resource); }
};

template<class T, auto Release>
using OrtPtr = std::unique_ptr<T, OrtRelease<T, Release>>;

using GetApiBase = const OrtApiBase* (ORT_API_CALL*)();
using SessionHandle = OrtPtr<OrtSession, &OrtApi::ReleaseSession>;
#ifdef _WIN32
constexpr bool native_hardware_supported = true;
#else
constexpr bool native_hardware_supported = false;
#endif

bool cpu_baseline_available() noexcept {
#if defined(_M_X64) && defined(_MSC_VER)
    int registers[4]{};
    __cpuid(registers, 1);
    const auto features = static_cast<unsigned>(registers[2]);
#elif defined(__x86_64__)
    unsigned eax = 0, ebx = 0, features = 0, edx = 0;
    if (!__get_cpuid(1, &eax, &ebx, &features, &edx))
        return false;
#endif
#if defined(_M_X64) || defined(__x86_64__)
    // SSSE3, SSE4.1, SSE4.2 and POPCNT are the SDK's x64 provider baseline.
    constexpr unsigned required = (1u << 9) | (1u << 19) | (1u << 20) | (1u << 23);
    return (features & required) == required;
#else
    return true; // Windows and Linux ARM64 use the architecture's baseline SIMD.
#endif
}

void free_module(void* module) noexcept {
#ifdef _WIN32
    FreeLibrary(static_cast<HMODULE>(module));
#else
    dlclose(module);
#endif
}

#ifdef _WIN32
bool originates_from(HMODULE module, const std::filesystem::path& expected) {
    std::wstring loaded(32768, L'\0');
    const auto size = GetModuleFileNameW(module, loaded.data(), static_cast<DWORD>(loaded.size()));
    if (size == 0 || size == loaded.size())
        return false;
    loaded.resize(size);
    std::error_code error;
    const auto canonical = std::filesystem::canonical(loaded, error);
    return !error && CompareStringOrdinal(canonical.c_str(), -1, expected.c_str(), -1, TRUE) == CSTR_EQUAL;
}
#endif

void check_ort(const OrtApi& api, OrtStatus* status, planb_llm_status error) {
    if (status) {
        api.ReleaseStatus(status);
        throw Error(error, "ONNX Runtime operation failed.");
    }
}

OrtPtr<OrtEnv, &OrtApi::ReleaseEnv> make_cpu_environment(const OrtApi& api) {
    static_assert(ORT_API_VERSION == 32 && std::string_view(ort_runtime_version) == "1.32.0",
                  "Recheck pre-environment telemetry suppression for a new ONNX Runtime pin.");
    // The verified 1.32.0 binary ignores the env argument and disables the default platform provider.
    check_ort(api, api.DisableTelemetryEvents(nullptr), PLANB_LLM_PROVIDER_UNAVAILABLE);
    OrtEnv* environment = nullptr;
    auto* status = api.CreateEnv(ORT_LOGGING_LEVEL_FATAL, "PlanB", &environment);
    OrtPtr<OrtEnv, &OrtApi::ReleaseEnv> owned(environment, {&api});
    check_ort(api, status, PLANB_LLM_PROVIDER_UNAVAILABLE);
    if (!environment)
        throw Error(PLANB_LLM_PROVIDER_UNAVAILABLE, "Could not open a compatible ONNX Runtime provider.");

    // Confirm suppression with the new environment before configuring a session.
    check_ort(api, api.DisableTelemetryEvents(owned.get()), PLANB_LLM_PROVIDER_UNAVAILABLE);
    return owned;
}

} // namespace

struct OrtEnvironment {
    OrtPtr<OrtEnv, &OrtApi::ReleaseEnv> value;
    std::map<std::pair<std::filesystem::path, std::string>, std::vector<const OrtEpDevice*>> registered;
    unsigned next_registration = 0;

    explicit OrtEnvironment(OrtPtr<OrtEnv, &OrtApi::ReleaseEnv> environment) : value(std::move(environment)) {}
};

namespace {

std::shared_ptr<OrtEnvironment> acquire_environment(const OrtApi& api) {
    static std::mutex mutex;
    static std::unordered_map<const OrtApi*, std::weak_ptr<OrtEnvironment>> environments;
    const std::lock_guard lock(mutex);
    // The pinned Windows telemetry flag is global. Apply the controls once
    // while a runtime has active SDK sessions that might read that flag.
    std::erase_if(environments, [](const auto& entry) { return entry.second.expired(); });
    if (const auto found = environments.find(&api); found != environments.end()) {
        if (auto existing = found->second.lock())
            return existing;
    }
    auto environment = std::make_shared<OrtEnvironment>(make_cpu_environment(api));
    environments.insert_or_assign(&api, environment);
    return environment;
}

} // namespace

std::shared_ptr<OrtEnv> acquire_cpu_environment(const OrtApi& api) {
    const auto environment = acquire_environment(api);
    return {environment, environment->value.get()};
}

class OrtModule {
public:
    OrtModule(const std::filesystem::path& path, std::stop_token stop);
    ~OrtModule();
    OrtModule(const OrtModule&) = delete;
    OrtModule& operator=(const OrtModule&) = delete;

    [[nodiscard]] const OrtApi& api() const noexcept { return *api_; }
    [[nodiscard]] const std::filesystem::path& origin() const noexcept { return origin_; }
    void verify_provider_support(std::stop_token stop) const;

private:
    void* module_ = nullptr;
    const OrtApi* api_ = nullptr;
    std::filesystem::path origin_;
};

struct OrtRuntime {
    OrtModule module;
    const OrtApi& api;
    std::shared_ptr<OrtEnvironment> environment;

    OrtRuntime(const std::filesystem::path& path, std::stop_token stop)
        : module(path, stop), api(module.api()) {
        check_stop(stop);
        environment = acquire_environment(api);
    }
};

OrtModule::OrtModule(const std::filesystem::path& path, std::stop_token stop) {
    if (!path.is_absolute())
        throw Error(PLANB_LLM_INVALID_ARGUMENT, "ONNX Runtime requires an absolute library path.");
    if (!cpu_baseline_available())
        throw Error(PLANB_LLM_PROVIDER_UNAVAILABLE, "Could not open a compatible ONNX Runtime provider.");
    std::error_code error;
    origin_ = std::filesystem::canonical(path, error);
    if (error)
        throw Error(PLANB_LLM_PROVIDER_UNAVAILABLE, "Could not open a compatible ONNX Runtime provider.");
    verify_file(origin_, {"ONNX Runtime", ort_runtime_bytes, ort_runtime_digest}, stop);

#ifdef _WIN32
    const auto handle = LoadLibraryExW(origin_.c_str(), nullptr,
        LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32);
    const auto get_api_base = handle ? reinterpret_cast<GetApiBase>(GetProcAddress(handle, "OrtGetApiBase")) : nullptr;
#else
    const auto handle = dlopen(origin_.c_str(), RTLD_NOW | RTLD_LOCAL);
    const auto get_api_base = handle ? reinterpret_cast<GetApiBase>(dlsym(handle, "OrtGetApiBase")) : nullptr;
#endif
    std::unique_ptr<void, decltype(&free_module)> module(handle, free_module);
#ifdef _WIN32
    HMODULE api_module = nullptr;
    const bool verified = get_api_base && GetModuleHandleExW(
        GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
        reinterpret_cast<LPCWSTR>(get_api_base), &api_module) && api_module == handle &&
        originates_from(api_module, origin_);
#else
    Dl_info address{};
    const bool verified = get_api_base && dladdr(reinterpret_cast<const void*>(get_api_base), &address) &&
        address.dli_fname && std::filesystem::canonical(address.dli_fname, error) == origin_ && !error;
#endif
    if (!verified)
        throw Error(PLANB_LLM_PROVIDER_UNAVAILABLE, "ONNX Runtime loaded from an unexpected library.");
    const auto* base = get_api_base();
    const auto* version = base ? base->GetVersionString() : nullptr;
    if (version && std::string_view(version) == ort_runtime_version)
        api_ = base->GetApi(ORT_API_VERSION);
    if (!api_)
        throw Error(PLANB_LLM_PROVIDER_UNAVAILABLE, "Could not open a compatible ONNX Runtime provider.");
    check_stop(stop);
    // Keep the module loaded for all objects that borrow its function table.
    module_ = module.release();
}

OrtModule::~OrtModule() {
    free_module(module_);
}

void OrtModule::verify_provider_support(std::stop_token stop) const {
    const auto support = std::filesystem::canonical(origin_.parent_path() / ort_shared_runtime_name);
    verify_file(support, {"ONNX Runtime provider support", ort_shared_runtime_bytes,
        ort_shared_runtime_digest}, stop);
#ifdef _WIN32
    if (const auto loaded = GetModuleHandleW(support.filename().c_str()); loaded && !originates_from(loaded, support))
        throw Error(PLANB_LLM_PROVIDER_UNAVAILABLE, "Conflicting ONNX Runtime provider support library.");
#endif
}

OrtSession* load_ort(const OrtApi& api, OrtEnv* environment, std::span<const unsigned char> graph,
    OrtSessionOptions* options, std::stop_token stop) {
    const std::stop_callback cancel_load(stop, [&] {
        if (auto* status = api.SessionOptionsSetLoadCancellationFlag(options, true))
            api.ReleaseStatus(status);
    });
    check_stop(stop);
    OrtSession* handle = nullptr;
    auto* status = api.CreateSessionFromArray(environment, graph.data(), graph.size(), options, &handle);
    SessionHandle session(handle, {&api});
    if (stop.stop_requested()) {
        if (status)
            api.ReleaseStatus(status);
        check_stop(stop);
    }
    check_ort(api, status, PLANB_LLM_INFERENCE_ERROR);
    if (!session)
        throw Error(PLANB_LLM_INFERENCE_ERROR, "ONNX Runtime returned no session.");
    return session.release();
}

void run_ort(const OrtApi& api, OrtSession* session, OrtRunOptions* options,
    std::span<const char* const> input_names, std::span<const OrtValue* const> inputs,
    std::span<const char* const> output_names, std::span<OrtValue*> outputs, std::stop_token stop) {
    const std::stop_callback terminate(stop, [&] {
        if (auto* status = api.RunOptionsSetTerminate(options))
            api.ReleaseStatus(status);
    });
    check_stop(stop);
    auto* status = api.Run(session, options, input_names.data(), inputs.data(), inputs.size(),
        output_names.data(), outputs.size(), outputs.data());
    if (stop.stop_requested()) {
        if (status)
            api.ReleaseStatus(status);
        check_stop(stop);
    }
    check_ort(api, status, PLANB_LLM_INFERENCE_ERROR);
}

namespace {

auto make_session_options(const OrtApi& api) {
    const auto check = [&](OrtStatus* status) { check_ort(api, status, PLANB_LLM_INFERENCE_ERROR); };
    if (llm::detail::environment_value({}, "ORT_LOAD_CONFIG_FROM_MODEL") == "1")
        throw Error(PLANB_LLM_INFERENCE_ERROR, "ONNX model metadata cannot override SDK session settings.");
    OrtSessionOptions* options = nullptr;
    auto* status = api.CreateSessionOptions(&options);
    OrtPtr<OrtSessionOptions, &OrtApi::ReleaseSessionOptions> owner(options, {&api});
    check(status);
    check(api.SetIntraOpNumThreads(options, 2));
    check(api.SetInterOpNumThreads(options, 1));
    check(api.SetSessionExecutionMode(options, ORT_SEQUENTIAL));
    check(api.SetSessionGraphOptimizationLevel(options, ORT_ENABLE_EXTENDED));
    check(api.AddSessionConfigEntry(options, "session.load_model_format", "ONNX"));
    return owner;
}

SessionHandle make_session(const OrtRuntime& runtime, const VerifiedGraph& graph, OrtSessionOptions& options,
    std::stop_token stop) {
    const auto& api = runtime.api;
    if (!graph.shards.empty()) {
        std::vector<const ORTCHAR_T*> names;
        std::vector<char*> buffers;
        std::vector<size_t> sizes;
        for (const auto& shard : graph.shards) {
            names.push_back(shard.location.c_str());
            // ORT copies these verified bytes during creation, with direct buffer use off.
            buffers.push_back(reinterpret_cast<char*>(const_cast<unsigned char*>(shard.bytes.data())));
            sizes.push_back(shard.bytes.size());
        }
        check_ort(api, api.AddExternalInitializersFromFilesInMemory(&options, names.data(), buffers.data(),
            sizes.data(), sizes.size()), PLANB_LLM_INFERENCE_ERROR);
    }
    return {load_ort(api, runtime.environment->value.get(), graph.model, &options, stop), {&api}};
}

struct InstalledLibrary {
    std::filesystem::path path;
    ModelFile pin;
};

struct DiscoveredDevice {
    ProviderDevice device;
    const OrtEpDevice* ep;
};

std::span<const OrtEpDevice* const> ep_devices(OrtRuntime& runtime) {
    const OrtEpDevice* const* list = nullptr;
    size_t count = 0;
    check_ort(runtime.api, runtime.api.GetEpDevices(runtime.environment->value.get(), &list, &count),
        PLANB_LLM_PROVIDER_UNAVAILABLE);
    return {list, count};
}

bool native_hardware_setup() noexcept {
#ifdef _WIN32
    // A timed-out driver can still be executing this module after the caller
    // releases the SDK handle. Keep the host module mapped for that lifetime.
    static int module_address;
    HMODULE host = nullptr;
    return GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_PIN,
        reinterpret_cast<LPCWSTR>(&module_address), &host) != 0;
#else
    return false;
#endif
}

bool local_library_path(const std::filesystem::path& path) {
#ifdef _WIN32
    return path.is_absolute() && path.root_name().native().size() == 2 &&
        path.root_name().native().back() == L':' && GetDriveTypeW(path.root_path().c_str()) == DRIVE_FIXED;
#else
    return path.is_absolute();
#endif
}

std::vector<const OrtEpDevice*> register_devices(OrtRuntime& runtime, const InstalledLibrary& library,
                                                std::stop_token stop) {
    const auto path = std::filesystem::canonical(library.path);
    if (!local_library_path(path))
        throw Error(PLANB_LLM_PROVIDER_UNAVAILABLE, "Could not open a compatible ONNX Runtime provider.");
    verify_file(path, library.pin, stop);
    check_stop(stop);
    auto& environment = *runtime.environment;
    auto& registered = environment.registered;
    const auto key = std::pair{path, library.pin.sha256};
    if (const auto found = registered.find(key); found != registered.end())
        return found->second;
    const auto before = ep_devices(runtime).size();
#ifdef _WIN32
    // Load dependencies from the qualified library's directory and System32.
    // ORT takes its own reference to this exact module when it registers it.
    const auto module = LoadLibraryExW(path.c_str(), nullptr,
        LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32);
    const std::unique_ptr<void, decltype(&free_module)> loaded(module, free_module);
    if (!module || !originates_from(module, path))
        throw Error(PLANB_LLM_PROVIDER_UNAVAILABLE, "ONNX Runtime provider loaded from an unexpected library.");
#endif
    const auto& api = runtime.api;
    const auto name = "planb-installed-" + std::to_string(++environment.next_registration);
    check_ort(api, api.RegisterExecutionProviderLibrary(environment.value.get(), name.c_str(),
        path.c_str()), PLANB_LLM_PROVIDER_UNAVAILABLE);
    const auto added = ep_devices(runtime).subspan(before);
    return registered.emplace(key, std::vector(added.begin(), added.end())).first->second;
}

ProviderSetup<SessionHandle> try_hardware(OrtRuntime& runtime, const VerifiedGraph& graph,
    const std::vector<InstalledLibrary>& libraries, planb_llm_mode mode, std::stop_token stop,
    std::atomic_uint32_t& phases) {
    ProviderSetup<SessionHandle> result;
    auto& info = result.selection.info;
    info.requested = mode;
    info.reason = PLANB_LLM_NO_INSTALLED_PROVIDER;
    info.phases = PLANB_LLM_PHASE_DISCOVERY;
    phases.store(info.phases, std::memory_order_relaxed);
#ifdef _WIN32
    if (!SetThreadErrorMode(SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX | SEM_NOOPENFILEERRORBOX, nullptr)) {
        info.reason = PLANB_LLM_PROVIDER_REGISTRATION_FAILED;
        return result;
    }
#endif
    const auto& api = runtime.api;
    std::vector<DiscoveredDevice> candidates;
    bool provider_support_verified = false;
    for (const auto& library : libraries) {
        if (stop.stop_requested())
            return result;
        if (!local_library_path(library.path))
            continue;
        std::error_code error;
        if (!std::filesystem::is_regular_file(library.path, error))
            continue;
        info.phases |= PLANB_LLM_PHASE_REGISTRATION;
        phases.store(info.phases, std::memory_order_relaxed);
        std::vector<const OrtEpDevice*> devices;
        try {
            if (!provider_support_verified) {
                runtime.module.verify_provider_support(stop);
                provider_support_verified = true;
            }
            devices = register_devices(runtime, library, stop);
        } catch (const Error&) {
            info.reason = PLANB_LLM_PROVIDER_REGISTRATION_FAILED;
            continue;
        } catch (const ModelError&) {
            info.reason = PLANB_LLM_PROVIDER_REGISTRATION_FAILED;
            continue;
        } catch (const std::filesystem::filesystem_error&) {
            info.reason = PLANB_LLM_PROVIDER_REGISTRATION_FAILED;
            continue;
        }
        for (const auto* ep : devices) {
            const auto* device = api.EpDevice_Device(ep);
            const auto type = api.HardwareDevice_Type(device);
            if (type != OrtHardwareDeviceType_NPU && type != OrtHardwareDeviceType_GPU)
                continue;
            const auto kind = type == OrtHardwareDeviceType_NPU ? PLANB_LLM_DEVICE_NPU : PLANB_LLM_DEVICE_GPU;
            const auto* name = api.EpDevice_EpName(ep);
            if (name && *name)
                candidates.push_back({{kind, api.HardwareDevice_VendorId(device), api.HardwareDevice_DeviceId(device),
                    name}, ep});
        }
    }
    select_device(result, std::span<const DiscoveredDevice>(candidates),
        [&](const DiscoveredDevice& candidate, std::optional<SessionHandle>& selected) {
            phases.store(info.phases, std::memory_order_relaxed);
            try {
                const auto options = make_session_options(api);
                check_ort(api, api.SessionOptionsAppendExecutionProvider_V2(options.get(),
                    runtime.environment->value.get(), &candidate.ep, 1, nullptr, nullptr, 0),
                    PLANB_LLM_PROVIDER_UNAVAILABLE);
                // Session input devices do not establish operator placement.
                // Require every executable node to work without CPU EP fallback.
                check_ort(api, api.AddSessionConfigEntry(options.get(), "session.disable_cpu_ep_fallback", "1"),
                    PLANB_LLM_PROVIDER_UNAVAILABLE);
                selected.emplace(make_session(runtime, graph, *options, stop));
                return std::pair{PLANB_LLM_SELECTED, PLANB_LLM_PLACEMENT_HARDWARE};
            } catch (const Error&) {
                return std::pair{PLANB_LLM_GRAPH_REJECTED, PLANB_LLM_PLACEMENT_UNKNOWN};
            }
        }, stop);
    return result;
}

} // namespace

} // namespace detail

namespace {

using namespace detail;
using Value = OrtPtr<OrtValue, &OrtApi::ReleaseValue>;
using MemoryInfo = OrtPtr<OrtMemoryInfo, &OrtApi::ReleaseMemoryInfo>;

void check(const OrtApi& api, OrtStatus* status) {
    check_ort(api, status, PLANB_LLM_INFERENCE_ERROR);
}

void validate_options(const planb_llm_session_options* options) {
    if (!options)
        return;
    const Error invalid(PLANB_LLM_INVALID_ARGUMENT, "Invalid ONNX session options.");
    if (options->size < sizeof(*options))
        throw invalid;
    if (options->mode == PLANB_LLM_CPU)
        return;
    if ((options->mode != PLANB_LLM_ONNX_HARDWARE && !forced_device(options->mode)) ||
        options->setup_timeout_ms > 60000 || options->installed_provider_count > 8 ||
        (options->installed_provider_count && !options->installed_providers))
        throw invalid;
    for (size_t i = 0; i < options->installed_provider_count; ++i) {
        const auto& file = options->installed_providers[i];
        if (!file.library_path || !*file.library_path || !file.bytes || !file.sha256 ||
            std::string_view(file.sha256).size() != 64 ||
            std::string_view(file.sha256).find_first_not_of("0123456789abcdef") != std::string_view::npos)
            throw invalid;
    }
}

size_t tensor_elements(std::span<const int64_t> shape, planb_llm_status error) {
    const Error invalid(error, "Invalid ONNX tensor shape.");
    if (std::ranges::any_of(shape, [](int64_t dim) { return dim < 0; }))
        throw invalid;
    if (std::ranges::find(shape, 0) != shape.end())
        return 0;
    size_t count = 1;
    for (const auto dim : shape) {
        if (static_cast<uint64_t>(dim) > std::numeric_limits<size_t>::max() / count)
            throw invalid;
        count *= static_cast<size_t>(dim);
    }
    return count;
}

template<class T>
constexpr ONNXTensorElementDataType element_type();

template<>
constexpr ONNXTensorElementDataType element_type<float>() { return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT; }
template<>
constexpr ONNXTensorElementDataType element_type<int64_t>() { return ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64; }
template<>
constexpr ONNXTensorElementDataType element_type<int32_t>() { return ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32; }
template<>
constexpr ONNXTensorElementDataType element_type<uint16_t>() { return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16; }

Value make_tensor(const OrtApi& api, const OrtMemoryInfo& memory, const TensorView& tensor) {
    const auto elements = tensor_elements(tensor.shape, PLANB_LLM_INVALID_ARGUMENT);
    return std::visit([&](auto data) {
        using Element = typename decltype(data)::value_type;
        if (data.size() != elements || elements > std::numeric_limits<size_t>::max() / sizeof(Element))
            throw Error(PLANB_LLM_INVALID_ARGUMENT, "ONNX tensor shape and storage size differ.");
        // Run borrows its inputs. Keep a non-null address even for an empty tensor.
        static const Element empty{};
        auto* storage = const_cast<Element*>(elements ? data.data() : &empty);
        OrtValue* value = nullptr;
        auto* status = api.CreateTensorWithDataAsOrtValue(&memory, storage, data.size_bytes(),
            tensor.shape.data(), tensor.shape.size(), element_type<Element>(), &value);
        Value owned(value, {&api});
        check(api, status);
        return owned;
    }, tensor.data);
}

TensorData tensor_data(const OrtApi& api, OrtValue& value, ONNXTensorElementDataType type, size_t count) {
    const OrtMemoryInfo* memory = nullptr;
    check(api, api.GetTensorMemoryInfo(&value, &memory));
    OrtMemoryInfoDeviceType device{};
    api.MemoryInfoGetDeviceType(memory, &device);
    if (device != OrtMemoryInfoDeviceType_CPU)
        throw Error(PLANB_LLM_INFERENCE_ERROR, "ONNX result is not in host memory.");
    void* data = nullptr;
    check(api, api.GetTensorMutableData(&value, &data));
    if (!data && count)
        throw Error(PLANB_LLM_INFERENCE_ERROR, "ONNX result has no tensor storage.");
    switch (type) {
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT: return std::span(static_cast<const float*>(data), count);
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64: return std::span(static_cast<const int64_t*>(data), count);
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32: return std::span(static_cast<const int32_t*>(data), count);
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16: return std::span(static_cast<const uint16_t*>(data), count);
    default: throw Error(PLANB_LLM_INFERENCE_ERROR, "Unsupported ONNX result tensor element type.");
    }
}

void add_name(std::string_view name, std::vector<std::string>& names) {
    if (name.empty() || name.find('\0') != name.npos || std::ranges::find(names, name) != names.end())
        throw Error(PLANB_LLM_INVALID_ARGUMENT, "ONNX tensor names must be nonempty and unique.");
    names.emplace_back(name);
}

std::vector<const char*> c_names(const std::vector<std::string>& names) {
    std::vector<const char*> pointers;
    pointers.reserve(names.size());
    for (const auto& name : names)
        pointers.push_back(name.c_str());
    return pointers;
}

// Even a failed ORT call can return partially allocated outputs.
struct Outputs {
    const OrtApi& api;
    std::vector<OrtValue*> values;
    ~Outputs() {
        for (auto* value : values) {
            if (value)
                api.ReleaseValue(value);
        }
    }
};

ElementType describe_type(ONNXTensorElementDataType type) noexcept {
    switch (type) {
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT: return ElementType::float32;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16: return ElementType::float16;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64: return ElementType::int64;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32: return ElementType::int32;
    default: return ElementType::unsupported;
    }
}

std::vector<TensorInfo> describe_tensors(const OrtApi& api, const OrtSession* session, bool inputs) {
    const auto count = inputs ? api.SessionGetInputCount : api.SessionGetOutputCount;
    const auto name = inputs ? api.SessionGetInputName : api.SessionGetOutputName;
    const auto type_info = inputs ? api.SessionGetInputTypeInfo : api.SessionGetOutputTypeInfo;
    std::size_t size = 0;
    OrtAllocator* allocator = nullptr;
    check(api, count(session, &size));
    check(api, api.GetAllocatorWithDefaultOptions(&allocator));
    const auto release = [allocator](char* value) { allocator->Free(allocator, value); };
    std::vector<TensorInfo> tensors;
    tensors.reserve(size);
    for (std::size_t index = 0; index < size; ++index) {
        char* tensor_name = nullptr;
        auto* status = name(session, index, allocator, &tensor_name);
        const std::unique_ptr<char, decltype(release)> owned_name(tensor_name, release);
        check(api, status);
        if (!tensor_name)
            throw Error(PLANB_LLM_PROVIDER_UNAVAILABLE, "ONNX graph tensor has no name.");
        TensorInfo tensor{tensor_name, ElementType::unsupported, {}};
        OrtTypeInfo* info = nullptr;
        status = type_info(session, index, &info);
        const OrtPtr<OrtTypeInfo, &OrtApi::ReleaseTypeInfo> owned_info(info, {&api});
        check(api, status);
        const OrtTensorTypeAndShapeInfo* shape = nullptr;
        check(api, api.CastTypeInfoToTensorInfo(info, &shape));
        if (shape) {
            ONNXTensorElementDataType element{};
            std::size_t rank = 0;
            check(api, api.GetTensorElementType(shape, &element));
            check(api, api.GetDimensionsCount(shape, &rank));
            tensor.element = describe_type(element);
            tensor.shape.resize(rank);
            check(api, api.GetDimensions(shape, tensor.shape.data(), rank));
        }
        tensors.push_back(std::move(tensor));
    }
    return tensors;
}

} // namespace

struct Session::Impl {
    std::shared_ptr<OrtRuntime> runtime;
    const OrtApi& api;
    SessionHandle session;
    MemoryInfo memory;
    ProviderSelection selection;
    mutable std::atomic_bool run_succeeded{false};

    Impl(const std::filesystem::path& path, const Graph& model, const planb_llm_session_options* options,
        std::stop_token stop)
        : runtime(std::make_shared<OrtRuntime>(path, stop)), api(runtime->api), session(nullptr, {&api}),
          memory(nullptr, {&api}), selection(options ? options->mode : PLANB_LLM_CPU) {
        auto graph = verify_graph(model, stop);
        const auto mode = selection.info.requested;
        const auto forced = forced_device(mode);
        if (!forced)
            session = make_session(*runtime, graph, *make_session_options(api), stop);

        OrtMemoryInfo* info = nullptr;
        auto* status = api.CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &info);
        memory.reset(info);
        check(api, status);
        if (mode != PLANB_LLM_CPU)
            select_hardware(*options, std::move(graph), stop);
        check_stop(stop);
        if (forced && (!session || selection.info.device != *forced))
            throw Error(PLANB_LLM_PROVIDER_UNAVAILABLE, "Requested ONNX device could not admit the graph.");
        selection.info.phases |= PLANB_LLM_PHASE_READY;
    }

    void select_hardware(const planb_llm_session_options& options, VerifiedGraph graph, std::stop_token stop) {
        const auto mode = selection.info.requested;
        selection.info.reason = PLANB_LLM_NO_INSTALLED_PROVIDER;
        if (!native_hardware_supported) {
            selection.info.reason = PLANB_LLM_UNSUPPORTED_PLATFORM;
        } else if (options.installed_provider_count == 0) {
            selection.info.phases |= PLANB_LLM_PHASE_DISCOVERY;
        } else if (!native_hardware_setup()) {
            selection.info.reason = PLANB_LLM_UNSUPPORTED_PLATFORM;
        } else {
            std::vector<InstalledLibrary> libraries;
            for (size_t i = 0; i < options.installed_provider_count; ++i) {
                const auto& ep = options.installed_providers[i];
                libraries.push_back({utf8_path(ep.library_path), {"installed provider", ep.bytes, ep.sha256}});
            }
            static std::atomic_flag hardware_setup_busy;
            const auto timeout = std::chrono::milliseconds(options.setup_timeout_ms ? options.setup_timeout_ms : 5000);
            try {
                auto hardware = bounded_provider_setup<ProviderSetup<SessionHandle>>(hardware_setup_busy, timeout,
                    stop, selection.info,
                    [owned = runtime, graph = std::move(graph), libraries = std::move(libraries), mode]
                    (std::stop_token worker_stop, std::atomic_uint32_t& phases) {
                        return try_hardware(*owned, graph, libraries, mode, worker_stop, phases);
                    });
                if (hardware) {
                    selection = std::move(hardware->selection);
                    if (hardware->session)
                        session = std::move(*hardware->session);
                }
            } catch (...) {
                selection.info.reason = PLANB_LLM_SETUP_FAILED;
            }
        }
    }
};

struct Tensor::Impl {
    std::shared_ptr<const void> session;
    Value value;
    std::vector<int64_t> shape;
    TensorData data;
    std::shared_ptr<const void> copied_input;

    Impl(std::shared_ptr<const void> owner, Value result, std::span<const Input> inputs)
        : session(std::move(owner)), value(std::move(result)) {
        const auto& api = *value.get_deleter().api;
        OrtTensorTypeAndShapeInfo* info = nullptr;
        auto* status = api.GetTensorTypeAndShape(value.get(), &info);
        const OrtPtr<OrtTensorTypeAndShapeInfo, &OrtApi::ReleaseTensorTypeAndShapeInfo> owned(info, {&api});
        check(api, status);
        ONNXTensorElementDataType type{};
        size_t rank = 0, elements = 0;
        check(api, api.GetTensorElementType(info, &type));
        check(api, api.GetDimensionsCount(info, &rank));
        shape.resize(rank);
        check(api, api.GetDimensions(info, shape.data(), rank));
        check(api, api.GetTensorShapeElementCount(info, &elements));
        if (elements != tensor_elements(shape, PLANB_LLM_INFERENCE_ERROR))
            throw Error(PLANB_LLM_INFERENCE_ERROR, "Invalid ONNX result tensor shape.");
        data = tensor_data(api, *value, type, elements);

        // A graph can return a borrowed input directly. Copy that storage
        // before reporting ownership independent of the caller's buffers.
        std::visit([&](auto output) {
            if (output.empty())
                return;
            const auto requires_copy = std::ranges::any_of(inputs, [&](const Input& input) {
                return std::visit([&](auto borrowed) {
                    if (borrowed.empty())
                        return false;
                    const std::less<const void*> before;
                    return before(output.data(), borrowed.data() + borrowed.size()) &&
                        before(borrowed.data(), output.data() + output.size());
                }, input.tensor.data);
            });
            if (requires_copy) {
                using Element = typename decltype(output)::value_type;
                auto storage = std::make_shared<std::vector<Element>>(output.begin(), output.end());
                data = std::span<const Element>(*storage);
                copied_input = std::move(storage);
            }
        }, data);
    }
};

Tensor::Tensor(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}
Tensor::~Tensor() = default;
Tensor::Tensor(Tensor&&) noexcept = default;
Tensor& Tensor::operator=(Tensor&&) noexcept = default;

TensorView Tensor::view() const {
    if (!impl_)
        throw Error(PLANB_LLM_INVALID_ARGUMENT, "ONNX tensor no longer owns storage.");
    return {impl_->shape, impl_->data};
}

Session::Session(const std::filesystem::path& runtime, const Graph& graph, const planb_llm_session_options* options,
    std::stop_token stop) {
    check_stop(stop);
    validate_options(options);
    impl_ = std::make_shared<Impl>(runtime, graph, options, stop);
}

RuntimeInfo Session::runtime() const {
    return {impl_->runtime->module.origin(), ort_runtime_version};
}

std::vector<std::string> Session::available_providers() const {
    const auto& api = impl_->api;
    char** names = nullptr;
    int count = 0;
    auto* status = api.GetAvailableProviders(&names, &count);
    const auto release = [&](char** list) {
        if (auto* release_status = api.ReleaseAvailableProviders(list, count))
            api.ReleaseStatus(release_status);
    };
    const std::unique_ptr<char*, decltype(release)> owner(names, release);
    check(api, status);
    std::vector<std::string> providers;
    for (int i = 0; i < count; ++i)
        providers.emplace_back(names[i]);
    return providers;
}

std::string_view Session::provider() const noexcept {
    return impl_->selection.provider;
}

planb_llm_selection Session::selection() const noexcept {
    auto report = impl_->selection.info;
    report.run_succeeded = impl_->run_succeeded.load(std::memory_order_relaxed);
    return report;
}

std::vector<TensorInfo> Session::inputs() const {
    return describe_tensors(impl_->api, impl_->session.get(), true);
}

std::vector<TensorInfo> Session::outputs() const {
    return describe_tensors(impl_->api, impl_->session.get(), false);
}

std::optional<std::string> Session::model_metadata(std::string_view key) const {
    if (key.empty() || key.find('\0') != key.npos)
        throw Error(PLANB_LLM_INVALID_ARGUMENT, "Invalid ONNX model metadata key.");
    const auto& api = impl_->api;
    OrtAllocator* allocator = nullptr;
    check(api, api.GetAllocatorWithDefaultOptions(&allocator));
    OrtModelMetadata* metadata = nullptr;
    auto* status = api.SessionGetModelMetadata(impl_->session.get(), &metadata);
    const OrtPtr<OrtModelMetadata, &OrtApi::ReleaseModelMetadata> owned_metadata(metadata, {&api});
    check(api, status);
    char* value = nullptr;
    status = api.ModelMetadataLookupCustomMetadataMap(metadata, allocator, std::string(key).c_str(), &value);
    const auto release = [allocator](char* text) { allocator->Free(allocator, text); };
    const std::unique_ptr<char, decltype(release)> owned_value(value, release);
    check(api, status);
    if (!value)
        return std::nullopt;
    return std::string(value);
}

std::vector<Tensor> Session::run(std::span<const Input> inputs, std::span<const std::string_view> outputs,
    std::stop_token stop) const {
    check_stop(stop);
    if (outputs.empty())
        throw Error(PLANB_LLM_INVALID_ARGUMENT, "Request at least one named ONNX output.");
    const auto& api = impl_->api;
    std::vector<std::string> in_names, out_names;
    std::vector<Value> tensors;
    std::vector<const OrtValue*> values;
    for (const auto& input : inputs) {
        check_stop(stop);
        add_name(input.name, in_names);
        tensors.push_back(make_tensor(api, *impl_->memory, input.tensor));
        values.push_back(tensors.back().get());
    }
    for (const auto output : outputs)
        add_name(output, out_names);
    const auto input_names = c_names(in_names);
    const auto output_names = c_names(out_names);

    OrtRunOptions* options = nullptr;
    auto* setup_status = api.CreateRunOptions(&options);
    const OrtPtr<OrtRunOptions, &OrtApi::ReleaseRunOptions> run_options(options, {&api});
    check(api, setup_status);
    Outputs raw{api, std::vector<OrtValue*>(outputs.size())};
    run_ort(api, impl_->session.get(), options, input_names, values, output_names, raw.values, stop);
    check_stop(stop);
    if (std::ranges::find(raw.values, nullptr) != raw.values.end())
        throw Error(PLANB_LLM_INFERENCE_ERROR, "ONNX Runtime did not return a requested output.");
    impl_->run_succeeded.store(true, std::memory_order_relaxed);
    std::vector<Tensor> result;
    result.reserve(raw.values.size());
    for (auto& value : raw.values) {
        check_stop(stop);
        Value owned(std::exchange(value, nullptr), {&api});
        result.push_back(Tensor(std::make_unique<Tensor::Impl>(impl_, std::move(owned), inputs)));
    }
    check_stop(stop);
    return result;
}

} // namespace planb::onnx
