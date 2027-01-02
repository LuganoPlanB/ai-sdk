// Copyright (C) 2026-2027 Denis Roio, Plan B foundation
// SPDX-License-Identifier: GPL-3.0-or-later

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#else
#include <arpa/inet.h>
#include <fcntl.h>
#include <sys/file.h>
#include <sys/select.h>
#include <sys/socket.h>
#include <unistd.h>
#endif

#include "model_install_internal.hpp"

#include <array>
#include <atomic>
#include <cstdlib>
#include <fstream>
#include <future>
#include <iostream>
#include <limits>
#include <memory>
#include <random>
#include <thread>
#include <utility>

namespace fs = std::filesystem;
using namespace planb::llm;
using namespace std::chrono_literals;

namespace {

using Clock = std::chrono::steady_clock;
#ifdef _WIN32
using NativeSocket = SOCKET;
using SocketLength = int;
constexpr auto invalid_socket = INVALID_SOCKET;
constexpr int send_flags = 0;
#else
using NativeSocket = int;
using SocketLength = socklen_t;
constexpr auto invalid_socket = -1;
constexpr int send_flags = MSG_NOSIGNAL;
#endif

const ModelManifest pinned{
    "fixtures/test", std::string(40, '1'),
    {{"weights.gguf", 3, "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"}},
    "Synthetic model fixture\nLicense: CC0-1.0\n"
};
constexpr std::string_view secret = "fixture-secret-value";

void require(bool condition, const char* message) {
    if (!condition)
        throw std::runtime_error(message);
}

class Fixture {
public:
    Fixture() {
        std::random_device random;
        const auto temporary = fs::temp_directory_path();
        for (int attempt = 0; attempt < 20; ++attempt) {
            const auto directory = temporary / ("planb-acquisition-" + std::to_string(random()));
            if (fs::create_directory(directory)) {
                root = directory;
                return;
            }
        }
        throw std::runtime_error("Cannot allocate the loopback test fixture.");
    }

    Fixture(const Fixture&) = delete;
    Fixture& operator=(const Fixture&) = delete;
    ~Fixture() {
        std::error_code ignored;
        fs::remove_all(root, ignored);
    }

    ModelStorage storage() const { return {root / "registry", root / "hub", root / "compiled"}; }
    fs::path root;
};

class SocketRuntime {
public:
    SocketRuntime() {
#ifdef _WIN32
        WSADATA state{};
        require(WSAStartup(MAKEWORD(2, 2), &state) == 0, "Cannot start Winsock for loopback tests.");
#endif
    }
    SocketRuntime(const SocketRuntime&) = delete;
    SocketRuntime& operator=(const SocketRuntime&) = delete;
    ~SocketRuntime() {
#ifdef _WIN32
        WSACleanup();
#endif
    }
};

class Socket {
public:
    explicit Socket(NativeSocket socket) : socket_(socket) {
        require(socket_ != invalid_socket, "Cannot open the loopback fixture socket.");
    }
    Socket() : Socket(::socket(AF_INET, SOCK_STREAM, IPPROTO_TCP)) {}
    Socket(const Socket&) = delete;
    Socket& operator=(const Socket&) = delete;
    ~Socket() {
#ifdef _WIN32
        closesocket(socket_);
#else
        close(socket_);
#endif
    }

    NativeSocket get() const noexcept { return socket_; }

private:
    NativeSocket socket_;
};

sockaddr_in loopback_address(std::uint16_t port) {
    sockaddr_in address{};
    address.sin_family = AF_INET;
    address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    address.sin_port = htons(port);
    return address;
}

bool readable(const Socket& socket, long milliseconds) {
    fd_set readers;
    FD_ZERO(&readers);
    FD_SET(socket.get(), &readers);
    timeval timeout{};
    timeout.tv_sec = milliseconds / 1000;
    timeout.tv_usec = static_cast<decltype(timeout.tv_usec)>((milliseconds % 1000) * 1000);
#ifdef _WIN32
    const int limit = 0;
#else
    const int limit = socket.get() + 1;
#endif
    const auto result = select(limit, &readers, nullptr, nullptr, &timeout);
    require(result >= 0, "Cannot poll the loopback fixture socket.");
    return result != 0;
}

void send_text(const Socket& socket, std::string_view text) {
    while (!text.empty()) {
        const auto count = send(socket.get(), text.data(), static_cast<int>(text.size()), send_flags);
        require(count > 0, "Cannot write to the loopback fixture socket.");
        text.remove_prefix(static_cast<std::size_t>(count));
    }
}

std::string read_headers(const Socket& socket) {
    std::array<char, 1024> buffer{};
    std::string data;
    const auto deadline = Clock::now() + 5s;
    while (data.find("\r\n\r\n") == data.npos) {
        require(Clock::now() < deadline && readable(socket, 1000), "Loopback fixture headers timed out.");
        const auto count = recv(socket.get(), buffer.data(), static_cast<int>(buffer.size()), 0);
        require(count > 0, "Loopback fixture headers were interrupted.");
        data.append(buffer.data(), static_cast<std::size_t>(count));
        require(data.size() < 8192, "Loopback fixture headers exceeded their bound.");
    }
    return data;
}

std::string request_path(const ModelManifest& manifest, const ModelFile& file) {
    return "/" + manifest.repository + "/resolve/" + manifest.revision + "/" + file.name;
}

class Loopback {
public:
    using Response = std::function<std::string(std::string_view, std::stop_token)>;

    explicit Loopback(Response response, bool expect_origin_credential = false) {
        auto address = loopback_address(0);
        require(bind(listener_.get(), reinterpret_cast<const sockaddr*>(&address), sizeof(address)) == 0 &&
                listen(listener_.get(), 4) == 0, "Cannot listen on the loopback fixture.");
        SocketLength length = sizeof(address);
        require(getsockname(listener_.get(), reinterpret_cast<sockaddr*>(&address), &length) == 0,
                "Cannot determine loopback fixture port.");
        port_ = ntohs(address.sin_port);
        worker_ = std::jthread([this, reply = std::move(response), expect_origin_credential](std::stop_token stop) {
            try {
                while (!stop.stop_requested()) {
                    if (!readable(listener_, 25))
                        continue;
                    Socket client(accept(listener_.get(), nullptr, nullptr));
                    ++connections_;
                    const auto request = read_headers(client);
                    require((request.find(secret) != request.npos) == expect_origin_credential,
                            "Wrong authorization scope for the loopback fixture.");
                    send_text(client, reply(request, stop));
                }
            } catch (...) {
                failure_ = std::current_exception();
            }
        });
    }

    unsigned connections() const { return connections_; }
    unsigned transfers() const { return transfers_; }
    std::uint16_t port() const { return port_; }

    detail::HubTransfer hub_transport(std::uint16_t redirect_port = 0) {
        return [this, redirect_port](const auto& manifest, const auto& file, auto token, auto offset,
                                     const auto& sink, auto stop, auto deadline) {
            ++transfers_;
            return detail::transfer_model_http(manifest, file, token, offset, sink, stop, deadline,
                detail::LoopbackModelOrigins{port_, redirect_port});
        };
    }

    detail::ModelTransfer transport() {
        return [this](const ModelManifest& manifest, const ModelFile& file, std::string_view,
                      const detail::ModelSink& sink, std::stop_token stop, detail::TransferDeadline deadline) {
            ++transfers_;
            (void)detail::transfer_model_http(manifest, file, {}, 0, sink, stop, deadline,
                detail::LoopbackModelOrigins{port_, port_});
        };
    }

    void finish() {
        worker_.request_stop();
        worker_.join();
        if (failure_)
            std::rethrow_exception(failure_);
    }

private:
    Socket listener_;
    std::uint16_t port_ = 0;
    std::atomic_uint connections_{0};
    std::atomic_uint transfers_{0};
    std::exception_ptr failure_;
    std::jthread worker_;
};

std::string reply(std::string_view body, int length) {
    return "HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Length: " + std::to_string(length) +
           "\r\n\r\n" + std::string(body);
}

ModelAcquisitionOptions consent() {
    return {.consent = DownloadConsent::granted, .bearer_token = std::string(secret)};
}

template<typename Run>
void require_error(ModelErrorCode expected, Run run, bool accept_transport_error = false) {
    try {
        run();
    } catch (const ModelError& error) {
        const std::string_view message = error.what();
        require(message.find(secret) == message.npos && message.find("signed-fixture") == message.npos,
                "Model diagnostics exposed a bearer token or signed URL.");
        require(error.code() == expected || (accept_transport_error && error.code() == ModelErrorCode::network),
                error.what());
        return;
    }
    throw std::runtime_error("Expected a model acquisition error.");
}

template<typename Predicate>
void require_soon(Predicate predicate, const char* message) {
    const auto deadline = Clock::now() + 4s;
    while (!predicate() && Clock::now() < deadline)
        std::this_thread::sleep_for(5ms);
    require(predicate(), message);
}

void concurrent_install() {
    Fixture fixture;
    const auto storage = fixture.storage();
    const auto snapshots = storage.registry / "models--fixtures--test" / "snapshots";
    std::atomic_bool release{false};
    Loopback server([&](std::string_view request, std::stop_token stop) {
        require(request.starts_with("GET " + request_path(pinned, pinned.files.front()) + " "),
                "Download did not request the pinned immutable file.");
        const auto deadline = Clock::now() + 6s;
        while (!release && !stop.stop_requested() && Clock::now() < deadline)
            std::this_thread::sleep_for(5ms);
        require(release, "Concurrent-install fixture release was not observed.");
        return reply("abc", 3);
    });

    auto active = consent();
    std::vector<InstallProgress> events;
    active.install.progress = [&](InstallProgress p) { events.push_back(p); };
    auto waiting = consent();
    std::atomic_bool second_waiting{false};
    waiting.install.progress = [&](InstallProgress p) {
        if (p.phase == InstallPhase::waiting)
            second_waiting = true;
    };
    auto first = std::async(std::launch::async, [&] {
        return detail::acquire_with_transport(pinned, storage, active, server.transport());
    });
    require_soon([&] { return server.connections() == 1; }, "First install did not enter the loopback fixture.");
    auto second = std::async(std::launch::async, [&] {
        return detail::acquire_with_transport(pinned, storage, waiting, server.transport());
    });
    std::stop_source cancel_waiter;
    std::atomic_bool third_waiting{false};
    auto cancelled = consent();
    cancelled.install.stop = cancel_waiter.get_token();
    cancelled.install.progress = [&](InstallProgress p) {
        if (p.phase == InstallPhase::waiting)
            third_waiting = true;
    };
    auto third = std::async(std::launch::async, [&] {
        require_error(ModelErrorCode::cancelled, [&] {
            (void)detail::acquire_with_transport(pinned, storage, cancelled, server.transport());
        });
    });
    try {
        require_soon([&] { return second_waiting.load(); }, "Second install did not reach the registry lock.");
        require_soon([&] { return third_waiting.load(); }, "Cancelled install did not reach the registry lock.");
        require(!fs::exists(snapshots / pinned.revision), "Model bytes became visible before verification.");
        require(second.wait_for(50ms) == std::future_status::timeout, "Second install ignored the held lock.");
        require(third.wait_for(50ms) == std::future_status::timeout, "Third install ignored the held lock.");
        cancel_waiter.request_stop();
        require(third.wait_for(2s) == std::future_status::ready, "Lock waiter ignored cancellation.");
        third.get();
    } catch (...) {
        cancel_waiter.request_stop();
        release = true;
        throw;
    }
    release = true;
    require(first.wait_for(5s) == std::future_status::ready && second.wait_for(5s) == std::future_status::ready,
            "Concurrent model installs did not settle.");
    require(first.get().files == second.get().files, "Concurrent installs disagreed about the published snapshot.");
    server.finish();
    require(server.connections() == 1 && server.transfers() == 1, "The same pinned install downloaded twice.");
    require(events.size() >= 4 && events.back().phase == InstallPhase::ready && events.back().bytes == 3,
            "Acquisition never delivered its final bounded progress event.");
    std::uint64_t received = 0;
    for (const auto& event : events) {
        require(event.total_bytes == 3 && event.bytes >= received && event.bytes <= event.total_bytes,
                "Acquisition progress exceeded the locked manifest.");
        received = event.bytes;
    }
    require(fs::is_regular_file(snapshots / pinned.revision / ".planb-notice.txt"),
            "Acquisition did not publish the model notice.");
}

void failed_download(std::string body, int length, ModelErrorCode error, bool short_response = false) {
    Fixture fixture;
    const auto storage = fixture.storage();
    Loopback server([&](std::string_view, std::stop_token) { return reply(body, length); });
    const auto options = consent();
    require_error(error, [&] {
        (void)detail::acquire_with_transport(pinned, storage, options, server.transport());
    }, short_response);
    server.finish();
    require(server.connections() == 1 && server.transfers() == 1, "Fixture did not deliver the failed acquisition.");
    const auto snapshots = storage.registry / "models--fixtures--test" / "snapshots";
    require(fs::is_empty(snapshots), "Failed download left staged or published bytes.");

    Loopback retry([](std::string_view, std::stop_token) { return reply("abc", 3); });
    const auto ready = detail::acquire_with_transport(pinned, storage, options, retry.transport());
    retry.finish();
    require(ready.files.size() == 1 && retry.connections() == 1 && fs::is_regular_file(ready.files.front()),
            "Retry after failed acquisition did not converge.");
}

void acquisition() {
    concurrent_install();
    failed_download("abd", 3, ModelErrorCode::integrity);
    failed_download("ab", 3, ModelErrorCode::integrity, true);
    failed_download("abcd", 4, ModelErrorCode::integrity);

    Fixture fixture;
    const auto storage = fixture.storage();
    Loopback server([](std::string_view, std::stop_token) { return reply("abc", 3); });
    auto too_large = pinned;
    too_large.files.front().bytes = std::numeric_limits<std::uint64_t>::max() / 4;
    require_error(ModelErrorCode::storage, [&] {
        (void)detail::acquire_with_transport(too_large, storage, consent(), server.transport());
    });
    require(server.transfers() == 0 && server.connections() == 0, "Disk-space rejection attempted a download.");
    auto no_notice = pinned;
    no_notice.notice.clear();
    require_error(ModelErrorCode::invalid_manifest, [&] {
        (void)detail::acquire_with_transport(no_notice, storage, consent(), server.transport());
    });
    require(server.transfers() == 0 && server.connections() == 0, "Missing notice attempted a download.");
    std::stop_source stop;
    auto stopped = consent();
    stopped.install.stop = stop.get_token();
    stopped.install.progress = [&](InstallProgress p) {
        if (p.phase == InstallPhase::verifying)
            stop.request_stop();
    };
    require_error(ModelErrorCode::cancelled, [&] {
        (void)detail::acquire_with_transport(pinned, storage, stopped, server.transport());
    });
    server.finish();
    require(server.connections() == 1 && server.transfers() == 1, "Cancellation fixture did not transfer.");
    require(fs::is_empty(storage.registry / "models--fixtures--test" / "snapshots"),
            "Cancelled acquisition left staged or published bytes.");

}

void offline(std::string_view mode) {
    Fixture fixture;
    Loopback server([](std::string_view, std::stop_token) { return reply("abc", 3); });
    if (mode == "offline") {
        require_error(ModelErrorCode::consent_required, [&] {
            (void)detail::acquire_with_transport(pinned, fixture.storage(), {}, server.transport());
        });
    }
    auto options = consent();
    options.offline = mode == "offline";
    require_error(ModelErrorCode::offline, [&] {
        (void)detail::acquire_with_transport(pinned, fixture.storage(), options, server.transport());
    });
    require(fs::is_empty(fixture.root), "Offline cache miss created registry state.");

    const auto storage = fixture.storage();
    const auto directory = storage.hub / "models--fixtures--test" / "snapshots" / pinned.revision;
    fs::create_directories(directory);
    {
        std::ofstream output(directory / pinned.files.front().name, std::ios::binary);
        output << "abc";
        output.close();
        require(static_cast<bool>(output), "Cannot populate the offline snapshot fixture.");
    }
    const auto importer = detail::acquire_with_transport(pinned, storage, options, server.transport());
    const auto resolver = resolve_hub_model(pinned, storage.hub);
    require(importer.source == ModelSource::hub_snapshot && importer.files == resolver.files &&
            resolver.files.front() == fs::canonical(directory / pinned.files.front().name),
            "Consumers did not share the verified offline cache entry.");
    require(!fs::exists(storage.registry), "Offline cache hit copied the weights into the registry.");
    server.finish();
    require(server.connections() == 0 && server.transfers() == 0, "Offline lookup attempted a network connection.");
}

void environment_token() {
#ifdef _WIN32
    const std::wstring token(secret.begin(), secret.end());
    require(SetEnvironmentVariableW(L"HUGGINGFACE_HUB_TOKEN", token.c_str()) != 0,
            "Cannot configure the synthetic environment credential.");
#else
    require(setenv("HUGGINGFACE_HUB_TOKEN", secret.data(), 1) == 0,
            "Cannot configure the synthetic environment credential.");
#endif
    Fixture fixture;
    Loopback server([](std::string_view, std::stop_token) { return reply("abc", 3); });
    const auto transport = server.transport();
    ModelAcquisitionOptions options;
    options.consent = DownloadConsent::granted;
    (void)detail::acquire_with_transport(pinned, fixture.storage(), options,
        [&](const auto& model, const auto& file, auto token, const auto& sink, auto stop, auto deadline) {
            require(token == secret, "Acquisition did not select the configured environment credential.");
            transport(model, file, token, sink, stop, deadline);
        });
    server.finish();
    require(server.connections() == 1 && server.transfers() == 1, "Credential fixture did not transfer.");
}

void write_file(const fs::path& path, std::string_view contents) {
    fs::create_directories(path.parent_path());
    std::ofstream output(path, std::ios::binary);
    output << contents;
    output.close();
    require(static_cast<bool>(output), "Cannot populate the Hub test fixture.");
}

fs::path hub_repository(const ModelStorage& storage) {
    return storage.hub / "models--fixtures--test";
}

ModelAcquisitionOptions hub_consent() {
    auto options = consent();
    options.bearer_token.clear();
    options.destination = ModelDestination::hub;
    return options;
}

std::string range_reply(std::string_view range, std::string_view body) {
    return "HTTP/1.1 206 Partial Content\r\nConnection: close\r\nContent-Range: " + std::string(range) +
           "\r\nContent-Length: " + std::to_string(body.size()) + "\r\n\r\n" + std::string(body);
}

void hub_resume() {
    for (const bool ignore_range : {false, true}) {
        Fixture fixture;
        const auto storage = fixture.storage();
        const auto repository = hub_repository(storage);
        const auto snapshot = repository / "snapshots" / pinned.revision;
        const auto partial = repository / ".planb-downloads" / pinned.revision /
            pinned.files.front().sha256 / pinned.files.front().name;
        write_file(partial, "ab");
        write_file(repository / ".native-download.lock", "old inactive lock");
        std::atomic_uint requests{0};
        Loopback server([&](std::string_view request, std::stop_token) {
            const auto number = ++requests;
            if (number == 1) {
                require(request.find("Range: bytes=2-") != request.npos, "Saved Hub prefix was not resumed.");
                if (!ignore_range)
                    return range_reply("bytes 2-2/3", "c");
            } else {
                require(request.find("Range:") == request.npos, "Ignored range did not restart from zero.");
            }
            return reply("abc", 3);
        });
        const auto ready = detail::acquire_hub_with_transport(pinned, storage, hub_consent(), server.hub_transport());
        server.finish();
        require(ready.files == std::vector{fs::canonical(snapshot / pinned.files.front().name)} &&
                server.connections() == (ignore_range ? 2 : 1) && !fs::exists(partial),
                "Resumed acquisition did not converge to the pinned snapshot.");
    }

    Fixture fixture;
    const auto storage = fixture.storage();
    Loopback truncated([attempt = 0](std::string_view request, std::stop_token) mutable {
        if (++attempt == 1)
            return reply("ab", 3);
        require(request.find("Range: bytes=2-") != request.npos, "Truncated transfer did not resume.");
        return range_reply("bytes 2-2/3", "c");
    });
    (void)detail::acquire_hub_with_transport(pinned, storage, hub_consent(), truncated.hub_transport());
    truncated.finish();
    require(truncated.connections() == 2, "Interrupted transfer did not retry exactly once.");

    Fixture malformed;
    const auto rejected_storage = malformed.storage();
    const auto rejected_repo = hub_repository(rejected_storage);
    const auto prefix = rejected_repo / ".planb-downloads" / pinned.revision /
        pinned.files.front().sha256 / pinned.files.front().name;
    write_file(prefix, "ab");
    Loopback wrong_range([](std::string_view request, std::stop_token) {
        require(request.find("Range: bytes=2-") != request.npos, "Malformed response fixture did not resume.");
        return range_reply("bytes 1-2/3", "c");
    });
    require_error(ModelErrorCode::network, [&] {
        (void)detail::acquire_hub_with_transport(pinned, rejected_storage, hub_consent(), wrong_range.hub_transport());
    });
    wrong_range.finish();
    require(wrong_range.connections() == 1 && fs::file_size(prefix) == 2 &&
            !fs::exists(rejected_repo / "snapshots" / pinned.revision),
            "Malformed Content-Range modified the saved prefix or published model bytes.");
}

std::string redirect_reply(std::string_view location) {
    return "HTTP/1.1 302 Found\r\nConnection: close\r\nContent-Length: 0\r\nLocation: " +
           std::string(location) + "\r\n\r\n";
}

void hub_redirects() {
    Fixture fixture;
    Loopback mirror([](std::string_view request, std::stop_token) {
        require(request.starts_with("GET /object?signed-fixture=opaque "),
                "Redirect did not preserve the opaque signed query.");
        return reply("abc", 3);
    });
    Loopback initial([&](std::string_view request, std::stop_token) {
        if (request.starts_with("GET /same-origin "))
            return redirect_reply("http://127.0.0.1:" + std::to_string(mirror.port()) + "/object?signed-fixture=opaque");
        return redirect_reply("/same-origin");
    }, true);
    (void)detail::acquire_hub_with_transport(pinned, fixture.storage(), consent(), initial.hub_transport(mirror.port()));
    initial.finish();
    mirror.finish();
    require(initial.connections() == 2 && mirror.connections() == 1, "Redirect chain was not exercised.");

    for (const auto* location : {"https://127.0.0.1:1/object?signed-fixture=opaque",
                                 "http://fixture:synthetic@127.0.0.1:1/object?signed-fixture=opaque",
                                 "http://127.0.0.1:1/object?signed-fixture=opaque", "/redirect-loop"}) {
        Fixture failed;
        Loopback blocked([&](std::string_view, std::stop_token) { return redirect_reply(location); });
        require_error(ModelErrorCode::network, [&] {
            (void)detail::acquire_hub_with_transport(pinned, failed.storage(), hub_consent(), blocked.hub_transport());
        });
        blocked.finish();
        require(blocked.connections() == (std::string_view(location) == "/redirect-loop" ? 9 : 1),
                "Redirect limit or destination rejection did not bound requests.");
    }
}

void hub_failures() {
    auto test = [](std::string bytes, ModelErrorCode code, int content_length, int expected_requests) {
        Fixture fixture;
        const auto storage = fixture.storage();
        const auto repository = hub_repository(storage);
        Loopback server([&](std::string_view, std::stop_token) { return reply(bytes, content_length); });
        const auto existing = repository / "snapshots" / pinned.revision / "sibling.bin";
        write_file(existing, "old");
        require_error(code, [&] {
            (void)detail::acquire_hub_with_transport(pinned, storage, hub_consent(), server.hub_transport());
        });
        server.finish();
        std::ifstream input(existing, std::ios::binary);
        std::string unchanged(3, ' ');
        input.read(unchanged.data(), unchanged.size());
        require(unchanged == "old" && server.connections() == static_cast<unsigned>(expected_requests) &&
                !fs::exists(existing.parent_path() / pinned.files.front().name),
                "A failed Hub transfer damaged the published sibling or exposed the incomplete file.");
    };
    test("abd", ModelErrorCode::integrity, 3, 1);
    test("abcd", ModelErrorCode::integrity, 4, 1);
    test("", ModelErrorCode::network, 3, 4);

    Fixture fixture;
    auto failing = pinned;
    failing.files.front().bytes = std::numeric_limits<std::uint64_t>::max() / 4;
    Loopback server([](std::string_view, std::stop_token) { return reply("abc", 3); });
    require_error(ModelErrorCode::storage, [&] {
        (void)detail::acquire_hub_with_transport(failing, fixture.storage(), hub_consent(), server.hub_transport());
    });
    require(server.transfers() == 0, "Insufficient Hub disk space attempted a download.");
    require_error(ModelErrorCode::offline, [&] {
        auto offline = hub_consent();
        offline.offline = true;
        (void)detail::acquire_hub_with_transport(pinned, fixture.storage(), offline, server.hub_transport());
    });
    require_error(ModelErrorCode::consent_required, [&] {
        (void)detail::acquire_hub_with_transport(pinned, fixture.storage(), {}, server.hub_transport());
    });
    server.finish();
    require(server.transfers() == 0 && server.connections() == 0, "Hub cache-only rejection reached the network.");
}

class LegacyHubLock {
public:
    explicit LegacyHubLock(const fs::path& path) {
#ifdef _WIN32
        handle_ = CreateFileW(path.c_str(), GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE,
                             nullptr, OPEN_ALWAYS, FILE_FLAG_OPEN_REPARSE_POINT, nullptr);
        require(handle_ != INVALID_HANDLE_VALUE, "Cannot open the legacy Hub lock fixture.");
        if (!LockFileEx(handle_, LOCKFILE_EXCLUSIVE_LOCK | LOCKFILE_FAIL_IMMEDIATELY,
                        0, MAXDWORD, MAXDWORD, &range_)) {
            CloseHandle(handle_);
            throw std::runtime_error("Cannot hold the legacy Hub lock fixture.");
        }
#else
        handle_ = ::open(path.c_str(), O_CREAT | O_RDWR | O_CLOEXEC | O_NOFOLLOW, 0600);
        require(handle_ >= 0, "Cannot open the legacy Hub lock fixture.");
        if (flock(handle_, LOCK_EX | LOCK_NB) != 0) {
            close(handle_);
            throw std::runtime_error("Cannot hold the legacy Hub lock fixture.");
        }
#endif
    }

    LegacyHubLock(const LegacyHubLock&) = delete;
    LegacyHubLock& operator=(const LegacyHubLock&) = delete;
    ~LegacyHubLock() {
#ifdef _WIN32
        UnlockFileEx(handle_, 0, MAXDWORD, MAXDWORD, &range_);
        CloseHandle(handle_);
#else
        close(handle_);
#endif
    }

private:
#ifdef _WIN32
    HANDLE handle_{};
    OVERLAPPED range_{};
#else
    int handle_ = -1;
#endif
};

void hub_legacy_lock() {
    static_assert(detail::lock_wait_budget(ModelDestination::hub) == 1800s);
    static_assert(detail::lock_wait_budget(ModelDestination::registry) == 30s);
    Fixture fixture;
    const auto storage = fixture.storage();
    const auto repository = hub_repository(storage);
    const auto destination = repository / "snapshots" / pinned.revision / pinned.files.front().name;
    fs::create_directories(repository);
    auto legacy = std::make_unique<LegacyHubLock>(repository / ".native-download.lock");
    Loopback server([](std::string_view, std::stop_token) { return reply("abc", 3); });
    std::atomic_uint waiters{0};
    auto options = hub_consent();
    options.install.progress = [&](InstallProgress p) {
        if (p.phase == InstallPhase::waiting)
            ++waiters;
    };
    std::stop_source stop;
    auto cancelled = options;
    cancelled.install.stop = stop.get_token();
    auto first = std::async(std::launch::async, [&] {
        return detail::acquire_hub_with_transport(pinned, storage, options, server.hub_transport());
    });
    auto second = std::async(std::launch::async, [&] {
        require_error(ModelErrorCode::cancelled, [&] {
            (void)detail::acquire_hub_with_transport(pinned, storage, cancelled, server.hub_transport());
        });
    });
    try {
        require_soon([&] { return waiters == 2; }, "SDK clients did not reach the legacy lock.");
        require(first.wait_for(50ms) == std::future_status::timeout &&
                second.wait_for(50ms) == std::future_status::timeout && server.transfers() == 0,
                "SDK clients did not wait for the legacy writer.");
        stop.request_stop();
        require(second.wait_for(2s) == std::future_status::ready, "Legacy lock wait ignored cancellation.");
        second.get();
        write_file(destination, "abc");
        legacy.reset();
        require(first.wait_for(2s) == std::future_status::ready, "SDK client did not resume after legacy publication.");
        require(first.get().files == std::vector{fs::canonical(destination)}, "SDK did not reuse the legacy writer's output.");
    } catch (...) {
        stop.request_stop();
        legacy.reset();
        throw;
    }
    server.finish();
    require(server.transfers() == 0 && server.connections() == 0, "SDK duplicated the legacy client's transfer.");
}

void hub_exports() {
    Fixture fixture;
    const auto storage = fixture.storage();
    auto model = pinned;
    model.files.push_back({"encoder/config.json", 5, "2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824"});
    constexpr std::array<std::string_view, 2> required{"weights.gguf", "encoder/config.json"};
    const auto repository = hub_repository(storage);
    const auto snapshot = repository / "snapshots" / model.revision;
    const auto ref = repository / "refs" / "main";
    write_file(ref, "previous");
    std::atomic_bool second_file{false};
    std::atomic_bool release{false};
    Loopback server([&](std::string_view request, std::stop_token stop) {
        if (request.starts_with("GET " + request_path(model, model.files.front()) + " "))
            return reply("abc", 3);
        require(request.starts_with("GET " + request_path(model, model.files.back()) + " "),
                "Hub export requested a wrong model identity.");
        second_file = true;
        const auto deadline = Clock::now() + 6s;
        while (!release && !stop.stop_requested() && Clock::now() < deadline)
            std::this_thread::sleep_for(5ms);
        require(release, "Hub export fixture release was not observed.");
        return reply("hello", 5);
    });
    auto options = hub_consent();
    options.publish_hub_main = true;
    auto first = std::async(std::launch::async, [&] {
        return detail::acquire_hub_with_transport(model, storage, options, server.hub_transport());
    });
    auto second = std::async(std::launch::async, [&] {
        return detail::acquire_hub_with_transport(model, storage, options, server.hub_transport());
    });
    try {
        require_soon([&] { return second_file.load(); }, "Hub export did not begin its second file.");
        require(!fs::exists(snapshot) && !find_hub_export(model.repository, storage.hub, required),
                "An incomplete export became visible.");
        std::ifstream input(ref);
        std::string revision;
        input >> revision;
        require(revision == "previous", "The Hub ref moved before its complete export was verified.");
    } catch (...) {
        release = true;
        throw;
    }
    release = true;
    require(first.wait_for(5s) == std::future_status::ready && second.wait_for(5s) == std::future_status::ready,
            "Concurrent Hub clients did not settle.");
    require(first.get().files == second.get().files, "Concurrent Hub consumers disagreed on publication.");
    server.finish();
    require(server.connections() == 2 && server.transfers() == 2 &&
            find_hub_export(model.repository, storage.hub, required) == fs::canonical(snapshot),
            "Concurrent clients duplicated the export acquisition or published an unreadable set.");
    std::ifstream input(ref);
    std::string revision;
    input >> revision;
    require(revision == model.revision, "Published Hub export did not update its requested ref.");
    require(!fs::exists(storage.registry) && !fs::exists(storage.compiled),
            "Hub export changed a separate storage root.");

    auto sibling = pinned;
    sibling.files.front().name = "additional.bin";
    const auto original = resolve_hub_model(model, storage.hub);
    const auto original_time = fs::last_write_time(original.files.front());
    Loopback extension([&](std::string_view request, std::stop_token) {
        require(request.starts_with("GET " + request_path(sibling, sibling.files.front()) + " "),
                "Extending a published revision requested the existing weights.");
        return reply("abc", 3);
    });
    const auto added = detail::acquire_hub_with_transport(sibling, storage, hub_consent(), extension.hub_transport());
    extension.finish();
    require(added.files == std::vector{fs::canonical(snapshot / sibling.files.front().name)} &&
            extension.connections() == 1 && resolve_hub_model(model, storage.hub).files == original.files &&
            fs::last_write_time(original.files.front()) == original_time,
            "Extending a published revision replaced or changed its verified siblings.");
    auto offline = hub_consent();
    offline.offline = true;
    offline.publish_hub_main = true;
    require(acquire_model(model, storage, offline).files.size() == 2,
            "Public offline acquisition did not reuse the original Hub path.");
}

void hub_cancellation() {
    Fixture fixture;
    const auto storage = fixture.storage();
    const auto snapshot = hub_repository(storage) / "snapshots" / pinned.revision;
    std::atomic_bool release{false};
    Loopback stalled([&](std::string_view, std::stop_token stop) {
        const auto deadline = Clock::now() + 6s;
        while (!release && !stop.stop_requested() && Clock::now() < deadline)
            std::this_thread::sleep_for(5ms);
        return std::string{};
    });
    std::stop_source network_stop;
    auto interrupted = hub_consent();
    interrupted.install.stop = network_stop.get_token();
    auto active = std::async(std::launch::async, [&] {
        require_error(ModelErrorCode::cancelled, [&] {
            (void)detail::acquire_hub_with_transport(pinned, storage, interrupted, stalled.hub_transport());
        });
    });
    try {
        require_soon([&] { return stalled.connections() == 1; }, "Hub transfer cancellation did not reach the server.");
        network_stop.request_stop();
        require(active.wait_for(2s) == std::future_status::ready, "Hub transfer ignored cancellation while waiting for bytes.");
        active.get();
    } catch (...) {
        network_stop.request_stop();
        release = true;
        throw;
    }
    release = true;
    stalled.finish();
    require(!fs::exists(snapshot), "Cancelled transfer published unverified data.");

    auto hashing = pinned;
    hashing.files.front().bytes = 131073;
    hashing.files.front().sha256 = "0c5c5c759aa8164f9fb53c471ff060903c99edcb520fb7d9cb4bf7a45755f1c2";
    const std::string fixture_bytes(static_cast<std::size_t>(hashing.files.front().bytes), 'x');
    Loopback server([&](std::string_view, std::stop_token) {
        return reply(fixture_bytes, static_cast<int>(fixture_bytes.size()));
    });
    std::stop_source verify_stop;
    auto verifying = hub_consent();
    verifying.install.stop = verify_stop.get_token();
    std::uint64_t hashed = 0;
    unsigned checkpoints = 0;
    require_error(ModelErrorCode::cancelled, [&] {
        (void)detail::acquire_hub_with_transport(hashing, storage, verifying, server.hub_transport(),
            [&](std::uint64_t bytes) {
                hashed = bytes;
                ++checkpoints;
                verify_stop.request_stop();
            });
    });
    require(checkpoints == 1 && hashed > 0 && hashed < hashing.files.front().bytes && !fs::exists(snapshot),
            "Hash cancellation did not stop inside the digest loop before publication.");
    const auto ready = detail::acquire_hub_with_transport(hashing, storage, hub_consent(), server.hub_transport());
    server.finish();
    require(ready.files.size() == 1 && server.transfers() == 1 && server.connections() == 1,
            "Verification retry did not reuse staged bytes.");
}

} // namespace

int main(int argc, char** argv) {
    try {
        SocketRuntime sockets;
        require(argc == 2, "Provide one acquisition test case.");
        const std::string_view mode = argv[1];
        if (mode == "acquisition")
            acquisition();
        else if (mode == "offline" || mode == "offline-hf" || mode == "offline-transformers")
            offline(mode);
        else if (mode == "environment-token")
            environment_token();
        else if (mode == "hub-resume")
            hub_resume();
        else if (mode == "hub-redirects")
            hub_redirects();
        else if (mode == "hub-failures")
            hub_failures();
        else if (mode == "hub-legacy-lock")
            hub_legacy_lock();
        else if (mode == "hub-exports")
            hub_exports();
        else if (mode == "hub-cancellation")
            hub_cancellation();
        else
            throw std::runtime_error("Unknown acquisition test case.");
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
