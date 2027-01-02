// Copyright (C) 2026-2027 Denis Roio, Plan B foundation
// SPDX-License-Identifier: GPL-3.0-or-later

#include "model_install_internal.hpp"

#include <curl/curl.h>

#include <algorithm>
#include <charconv>
#include <exception>
#include <memory>

namespace planb::llm::detail {
namespace {

using namespace std::chrono_literals;
using Clock = std::chrono::steady_clock;
using Easy = std::unique_ptr<CURL, decltype(&curl_easy_cleanup)>;
using Multi = std::unique_ptr<CURLM, decltype(&curl_multi_cleanup)>;
using Url = std::unique_ptr<CURLU, decltype(&curl_url_cleanup)>;
using Headers = std::unique_ptr<curl_slist, decltype(&curl_slist_free_all)>;

struct CurlRuntime {
    const CURLcode status = curl_global_init(CURL_GLOBAL_DEFAULT);
    ~CurlRuntime() {
        if (status == CURLE_OK)
            curl_global_cleanup();
    }
};

[[noreturn]] void network_error(const char* message) {
    throw ModelError(ModelErrorCode::network, message);
}

void check_transfer(std::stop_token stop, TransferDeadline deadline) {
    check_stop(stop);
    if (Clock::now() >= deadline)
        network_error("Model download timed out.");
}

template<typename Value>
void set(CURL* request, CURLoption option, Value value) {
    if (curl_easy_setopt(request, option, value) != CURLE_OK)
        network_error("Cannot configure the model download request.");
}

std::string url_part(CURLU* url, CURLUPart part, unsigned flags = 0) {
    char* value = nullptr;
    if (curl_url_get(url, part, &value, flags) != CURLUE_OK)
        return {};
    const std::unique_ptr<char, decltype(&curl_free)> owned(value, curl_free);
    return value;
}

std::string origin(const std::string& address, std::optional<LoopbackModelOrigins> loopback) {
    if (address.empty() || address.size() > 32768 || address.find_first_of("#\\") != address.npos ||
        std::ranges::any_of(address, [](unsigned char ch) { return ch <= 32 || ch >= 127; }))
        network_error("Invalid model download address.");
    Url url(curl_url(), curl_url_cleanup);
    if (!url || curl_url_set(url.get(), CURLUPART_URL, address.c_str(), CURLU_DISALLOW_USER) != CURLUE_OK)
        network_error("Invalid model download address.");
    auto scheme = url_part(url.get(), CURLUPART_SCHEME);
    auto host = url_part(url.get(), CURLUPART_HOST);
    for (auto& ch : host)
        if (ch >= 'A' && ch <= 'Z')
            ch += 'a' - 'A';
    const auto port = url_part(url.get(), CURLUPART_PORT, CURLU_DEFAULT_PORT);
    if (loopback) {
        if (scheme != "http" || host != "127.0.0.1" ||
            (port != std::to_string(loopback->initial_port) && port != std::to_string(loopback->redirect_port)))
            network_error("Model redirect left the loopback fixture.");
    } else if (scheme != "https" || host.empty() || port != "443") {
        network_error("Model download requires HTTPS on the standard port.");
    }
    return scheme + "://" + host + ":" + port;
}

struct Response {
    const ModelSink& sink;
    const std::uint64_t offset;
    const std::string expected_range;
    std::exception_ptr failure;
    int status = 0;
    bool range_matches = false;
    bool range_present = false;
};

std::size_t receive_header(char* data, std::size_t size, std::size_t count, void* context) noexcept {
    auto& response = *static_cast<Response*>(context);
    const std::string_view line(data, size * count);
    if (line.starts_with("HTTP/")) {
        const auto first = line.find(' ');
        response.status = 0;
        if (first != line.npos)
            std::from_chars(line.data() + first + 1, line.data() + line.size(), response.status);
        response.range_matches = false;
        response.range_present = false;
    } else {
        constexpr std::string_view name = "content-range:";
        if (line.size() >= name.size() && std::ranges::equal(line.substr(0, name.size()), name,
            [](unsigned char a, unsigned char b) {
                return (a >= 'A' && a <= 'Z' ? a + ('a' - 'A') : a) == b;
            })) {
            auto value = line.substr(name.size());
            const auto start = value.find_first_not_of(" \t");
            const auto end = value.find_last_not_of(" \t\r\n");
            response.range_matches = !response.range_present && start != value.npos &&
                value.substr(start, end - start + 1) == response.expected_range;
            response.range_present = true;
        }
    }
    return line.size();
}

std::size_t receive_body(char* data, std::size_t size, std::size_t count, void* context) noexcept {
    auto& response = *static_cast<Response*>(context);
    const auto bytes = size * count;
    if (response.offset ? response.status != 206 || !response.range_matches : response.status != 200)
        return 0;
    try {
        response.sink({data, bytes});
        return bytes;
    } catch (...) {
        response.failure = std::current_exception();
        return 0;
    }
}

CURLcode perform(CURL* request, std::stop_token stop, TransferDeadline deadline) {
    Multi multi(curl_multi_init(), curl_multi_cleanup);
    if (!multi || curl_multi_add_handle(multi.get(), request) != CURLM_OK)
        network_error("Cannot start the model download request.");
    struct Remove {
        CURLM* multi;
        CURL* request;
        ~Remove() { curl_multi_remove_handle(multi, request); }
    } remove{multi.get(), request};
    int running = 0;
    do {
        check_transfer(stop, deadline);
        if (curl_multi_perform(multi.get(), &running) != CURLM_OK)
            network_error("Cannot run the model download request.");
        if (running && curl_multi_poll(multi.get(), nullptr, 0, 100, nullptr) != CURLM_OK)
            network_error("Cannot wait for the model download response.");
    } while (running);
    check_transfer(stop, deadline);
    int left = 0;
    const auto* message = curl_multi_info_read(multi.get(), &left);
    if (!message || message->msg != CURLMSG_DONE)
        network_error("Model download did not report a result.");
    return message->data.result;
}

bool redirect(int status) {
    return status == 301 || status == 302 || status == 303 || status == 307 || status == 308;
}

} // namespace

bool transfer_model_http(const ModelManifest& manifest, const ModelFile& file, std::string_view token,
                         std::uint64_t offset, const ModelSink& sink, std::stop_token stop,
                         TransferDeadline deadline, std::optional<LoopbackModelOrigins> loopback) {
    static const CurlRuntime runtime;
    if (runtime.status != CURLE_OK)
        network_error("Cannot initialize the HTTPS model transport.");
    const auto base = loopback ? "http://127.0.0.1:" + std::to_string(loopback->initial_port) :
                                "https://huggingface.co";
    const auto initial_origin = origin(base, loopback);
    auto address = base + "/" + manifest.repository + "/resolve/" + manifest.revision + "/" + file.name;
    const auto range = std::to_string(offset) + "-";
    const auto expected = offset ? "bytes " + std::to_string(offset) + "-" +
        std::to_string(file.bytes - 1) + "/" + std::to_string(file.bytes) : std::string{};
    bool allow_token = true;
    for (int hop = 0; hop <= 8; ++hop) {
        check_transfer(stop, deadline);
        const auto destination_origin = origin(address, loopback);
        allow_token = allow_token && destination_origin == initial_origin;
        Response response{sink, offset, expected, {}};
        Headers headers(nullptr, curl_slist_free_all);
        Easy request(curl_easy_init(), curl_easy_cleanup);
        if (!request)
            network_error("Cannot allocate the model download request.");
        set(request.get(), CURLOPT_URL, address.c_str());
        set(request.get(), CURLOPT_PROTOCOLS_STR, loopback ? "http" : "https");
        set(request.get(), CURLOPT_PROXY, "");
        set(request.get(), CURLOPT_NOSIGNAL, 1L);
        set(request.get(), CURLOPT_CONNECTTIMEOUT_MS, 10000L);
        set(request.get(), CURLOPT_LOW_SPEED_LIMIT, 1L);
        set(request.get(), CURLOPT_LOW_SPEED_TIME, 20L);
        set(request.get(), CURLOPT_USERAGENT, "PlanB-AI");
        set(request.get(), CURLOPT_HEADERFUNCTION, receive_header);
        set(request.get(), CURLOPT_HEADERDATA, &response);
        set(request.get(), CURLOPT_WRITEFUNCTION, receive_body);
        set(request.get(), CURLOPT_WRITEDATA, &response);
        if (offset)
            set(request.get(), CURLOPT_RANGE, range.c_str());
        if (allow_token && !token.empty()) {
            const auto authorization = "Authorization: Bearer " + std::string(token);
            headers.reset(curl_slist_append(nullptr, authorization.c_str()));
            if (!headers)
                network_error("Cannot allocate model download request headers.");
            set(request.get(), CURLOPT_HTTPHEADER, headers.get());
        }
        const auto status = perform(request.get(), stop, deadline);
        if (response.failure)
            std::rethrow_exception(response.failure);
        if (redirect(response.status)) {
            const char* destination = nullptr;
            if (curl_easy_getinfo(request.get(), CURLINFO_REDIRECT_URL, &destination) != CURLE_OK ||
                !destination)
                network_error("Model redirect has no usable destination.");
            address = destination;
            continue;
        }
        if (offset && response.status == 200)
            return false;
        if (response.status == 206 && (!offset || !response.range_matches))
            network_error("Invalid model download byte range.");
        if (response.status == 408 || response.status == 429 || response.status >= 500 ||
            status == CURLE_PARTIAL_FILE || status == CURLE_RECV_ERROR || status == CURLE_SEND_ERROR ||
            status == CURLE_OPERATION_TIMEDOUT || status == CURLE_COULDNT_CONNECT)
            throw RetryableModelTransfer("Model download response was interrupted.");
        if (status != CURLE_OK || response.status != (offset ? 206 : 200))
            network_error("Model download request failed.");
        return true;
    }
    network_error("Too many model download redirects.");
}

} // namespace planb::llm::detail
