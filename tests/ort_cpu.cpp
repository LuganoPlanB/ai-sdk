// Copyright (C) 2026-2027 Denis Roio, Plan B foundation
// SPDX-License-Identifier: GPL-3.0-or-later

#include "onnx_internal.hpp"
#include <planb/onnx.hpp>

#include <algorithm>
#include <array>
#include <iostream>

namespace {

enum class Call { disable_before_create, create, disable_after_create, release_status, release_environment };
enum class Failure { none, disable_before_create, create, disable_after_create };

struct Trace {
    Failure failure;
    std::array<Call, 5> calls{};
    size_t count = 0;
    bool invalid = false;

    void record(Call call) noexcept {
        if (count < calls.size())
            calls[count++] = call;
        else
            invalid = true;
    }

    [[nodiscard]] bool matches(std::initializer_list<Call> expected) const noexcept {
        return !invalid && std::ranges::equal(std::span(calls).first(count), expected);
    }
};

Trace trace{Failure::none};
int environment_token;
int status_token;
const auto environment = reinterpret_cast<OrtEnv*>(&environment_token);
const auto failure_status = reinterpret_cast<OrtStatus*>(&status_token);

OrtStatus* ORT_API_CALL create_environment(OrtLoggingLevel, const char*, OrtEnv** result) noexcept {
    trace.record(Call::create);
    *result = trace.failure == Failure::create ? nullptr : environment;
    return *result ? nullptr : failure_status;
}

OrtStatus* ORT_API_CALL disable_telemetry(const OrtEnv* result) noexcept {
    if (!result) {
        trace.record(Call::disable_before_create);
        return trace.failure == Failure::disable_before_create ? failure_status : nullptr;
    }
    trace.record(Call::disable_after_create);
    trace.invalid |= result != environment;
    return trace.failure == Failure::disable_after_create ? failure_status : nullptr;
}

void ORT_API_CALL release_status(OrtStatus* status) noexcept {
    trace.record(Call::release_status);
    trace.invalid |= status != failure_status;
}

void ORT_API_CALL release_environment(OrtEnv* result) noexcept {
    trace.record(Call::release_environment);
    trace.invalid |= result != environment;
}

bool fails_closed(const OrtApi& api, Failure failure, std::initializer_list<Call> expected) {
    trace = Trace{failure};
    try {
        (void)planb::onnx::detail::acquire_cpu_environment(api);
    } catch (const planb::onnx::Error& error) {
        return error.status() == PLANB_LLM_PROVIDER_UNAVAILABLE && trace.matches(expected);
    }
    return false;
}

struct CancellationTrace {
    std::stop_source stop;
    unsigned load_flags = 0;
    unsigned run_flags = 0;
    unsigned released_sessions = 0;
    unsigned released_status = 0;
};

CancellationTrace cancellation;
int session_token, load_option_token, run_option_token;
const auto session = reinterpret_cast<OrtSession*>(&session_token);
const auto load_options = reinterpret_cast<OrtSessionOptions*>(&load_option_token);
const auto run_options = reinterpret_cast<OrtRunOptions*>(&run_option_token);

OrtStatus* ORT_API_CALL set_load_stop(OrtSessionOptions* options, bool cancel) noexcept {
    if (options == load_options && cancel)
        ++cancellation.load_flags;
    return nullptr;
}

OrtStatus* ORT_API_CALL set_run_stop(OrtRunOptions* options) noexcept {
    if (options == run_options)
        ++cancellation.run_flags;
    return nullptr;
}

OrtStatus* ORT_API_CALL interrupt_load(const OrtEnv*, const void*, size_t, const OrtSessionOptions*,
    OrtSession** output) noexcept {
    cancellation.stop.request_stop();
    *output = session; // Simulate cancellation arriving just as setup succeeds.
    return nullptr;
}

OrtStatus* ORT_API_CALL interrupt_run(OrtSession*, const OrtRunOptions*, const char* const*,
    const OrtValue* const*, size_t, const char* const*, size_t, OrtValue**) noexcept {
    cancellation.stop.request_stop();
    return failure_status;
}

void ORT_API_CALL release_session(OrtSession* value) noexcept {
    if (value == session)
        ++cancellation.released_sessions;
}

void ORT_API_CALL release_interrupted_status(OrtStatus* status) noexcept {
    if (status == failure_status)
        ++cancellation.released_status;
}

template<typename Run>
bool interrupted(Run run) {
    try {
        run();
    } catch (const planb::llm::ModelError& error) {
        return error.code() == planb::llm::ModelErrorCode::cancelled;
    }
    return false;
}

int cancellation_test() {
    using namespace planb::onnx::detail;
    OrtApi api{};
    api.CreateSessionFromArray = interrupt_load;
    api.SessionOptionsSetLoadCancellationFlag = set_load_stop;
    api.ReleaseSession = release_session;
    api.Run = interrupt_run;
    api.RunOptionsSetTerminate = set_run_stop;
    api.ReleaseStatus = release_interrupted_status;
    if (!interrupted([&] { (void)load_ort(api, environment, {}, load_options, cancellation.stop.get_token()); }) ||
        cancellation.load_flags != 1 || cancellation.released_sessions != 1) {
        std::cerr << "Interrupted setup did not set the flag and release the late session.\n";
        return 1;
    }
    cancellation.stop = std::stop_source{};
    if (!interrupted([&] { run_ort(api, session, run_options, {}, {}, {}, {}, cancellation.stop.get_token()); }) ||
        cancellation.run_flags != 1 || cancellation.released_status != 1) {
        std::cerr << "Interrupted run did not terminate and release the failed status.\n";
        return 1;
    }
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    if (argc == 2 && std::string_view(argv[1]) == "cancellation")
        return cancellation_test();
    OrtApi api{};
    api.CreateEnv = create_environment;
    api.DisableTelemetryEvents = disable_telemetry;
    api.ReleaseStatus = release_status;
    api.ReleaseEnv = release_environment;

    {
        const auto ready = planb::onnx::detail::acquire_cpu_environment(api);
        const auto reused = planb::onnx::detail::acquire_cpu_environment(api);
        if (ready.get() != environment || ready != reused ||
            !trace.matches({Call::disable_before_create, Call::create, Call::disable_after_create})) {
            std::cerr << "Telemetry suppression did not surround initial environment creation, or the environment was not reused.\n";
            return 1;
        }
    }
    if (!trace.matches({Call::disable_before_create, Call::create, Call::disable_after_create, Call::release_environment}) ||
        !fails_closed(api, Failure::disable_before_create, {Call::disable_before_create, Call::release_status}) ||
        !fails_closed(api, Failure::create, {Call::disable_before_create, Call::create, Call::release_status}) ||
        !fails_closed(api, Failure::disable_after_create,
            {Call::disable_before_create, Call::create, Call::disable_after_create, Call::release_status, Call::release_environment})) {
        std::cerr << "CPU environment failure escaped or did not release its resources.\n";
        return 1;
    }
}
