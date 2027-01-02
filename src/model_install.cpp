// Copyright (C) 2026-2027 Denis Roio, Plan B foundation
// SPDX-License-Identifier: GPL-3.0-or-later

#include "model_install_internal.hpp"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstdio>
#include <fstream>
#include <limits>
#include <random>
#include <thread>
#include <utility>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>
#if defined(__linux__)
#include <sys/syscall.h>
#include <linux/fs.h>
#endif
#endif

namespace planb::llm {
namespace fs = std::filesystem;
namespace {

using namespace std::chrono_literals;
using Clock = std::chrono::steady_clock;
constexpr std::string_view notice_file = ".planb-notice.txt";

[[noreturn]] void storage_error(const char* message) {
    throw ModelError(ModelErrorCode::storage, message);
}

bool entry_exists(const fs::path& path) {
    std::error_code error;
    const auto status = fs::symlink_status(path, error);
    if (error == std::errc::no_such_file_or_directory)
        return false;
    if (error)
        storage_error("Cannot inspect the shared model registry.");
    return fs::exists(status);
}

void ensure_directory(const fs::path& path) {
    std::error_code error;
    fs::create_directory(path, error);
    if (error || !fs::is_directory(fs::symlink_status(path, error)) || error)
        storage_error("Cannot use the shared model registry directory.");
#ifdef _WIN32
    const auto attributes = GetFileAttributesW(path.c_str());
    if (attributes == INVALID_FILE_ATTRIBUTES || (attributes & FILE_ATTRIBUTE_REPARSE_POINT))
        storage_error("Shared model registry contains a redirected directory.");
#endif
}

class RegistryLock {
public:
    explicit RegistryLock(const fs::path& path, bool hub = false)
#ifdef _WIN32
        : range_low_(hub ? MAXDWORD : 1), range_high_(hub ? MAXDWORD : 0)
#endif
    {
#ifndef _WIN32
        (void)hub;
#endif
#ifdef _WIN32
        handle_ = CreateFileW(path.c_str(), GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE,
                              nullptr, OPEN_ALWAYS, FILE_FLAG_OPEN_REPARSE_POINT, nullptr);
        BY_HANDLE_FILE_INFORMATION info{};
        if (handle_ == INVALID_HANDLE_VALUE)
            storage_error("Cannot open the shared model install lock.");
        if (!GetFileInformationByHandle(handle_, &info) ||
            (info.dwFileAttributes & (FILE_ATTRIBUTE_DIRECTORY | FILE_ATTRIBUTE_REPARSE_POINT))) {
            CloseHandle(handle_);
            storage_error("Shared model install lock has an unsafe type.");
        }
#else
        handle_ = ::open(path.c_str(), O_CREAT | O_RDWR | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK, 0600);
        if (handle_ < 0)
            storage_error("Cannot open the shared model install lock.");
        struct stat info{};
        if (fstat(handle_, &info) != 0 || !S_ISREG(info.st_mode)) {
            ::close(handle_);
            storage_error("Shared model install lock has an unsafe type.");
        }
#endif
    }

    RegistryLock(const RegistryLock&) = delete;
    RegistryLock& operator=(const RegistryLock&) = delete;
    ~RegistryLock() {
#ifdef _WIN32
        if (held_)
            UnlockFileEx(handle_, 0, range_low_, range_high_, &range_);
        CloseHandle(handle_);
#else
        ::close(handle_);
#endif
    }

    void wait(std::stop_token stop, ModelDestination destination) {
        const auto deadline = Clock::now() + detail::lock_wait_budget(destination);
        do {
            detail::check_stop(stop);
#ifdef _WIN32
            if (LockFileEx(handle_, LOCKFILE_EXCLUSIVE_LOCK | LOCKFILE_FAIL_IMMEDIATELY,
                           0, range_low_, range_high_, &range_)) {
                held_ = true;
                return;
            }
            if (GetLastError() != ERROR_LOCK_VIOLATION)
#else
            if (flock(handle_, LOCK_EX | LOCK_NB) == 0)
                return;
            if (errno != EWOULDBLOCK && errno != EAGAIN && errno != EINTR)
#endif
                storage_error("Cannot lock the shared model registry.");
            std::this_thread::sleep_for(25ms);
        } while (Clock::now() < deadline);
        storage_error("Shared model install lock timed out.");
    }

private:
#ifdef _WIN32
    HANDLE handle_{};
    OVERLAPPED range_{};
    DWORD range_low_;
    DWORD range_high_;
    bool held_ = false;
#else
    int handle_{};
#endif
};

class StagingDirectory {
public:
    StagingDirectory(const fs::path& snapshots, std::string_view revision) {
        std::random_device random;
        for (int attempt = 0; attempt < 20; ++attempt) {
            auto id = std::to_string(random()) + "-" + std::to_string(random());
            auto candidate = snapshots / (".planb-partial-" + std::string(revision) + "-" + id);
            std::error_code error;
            if (fs::create_directory(candidate, error)) {
                path_ = std::move(candidate);
                id_ = std::move(id);
                return;
            }
            if (error && error != std::errc::file_exists)
                storage_error("Cannot allocate a model staging directory.");
        }
        storage_error("Cannot allocate a unique model staging directory.");
    }

    StagingDirectory(const StagingDirectory&) = delete;
    StagingDirectory& operator=(const StagingDirectory&) = delete;
    ~StagingDirectory() {
        if (!path_.empty()) {
            std::error_code ignored;
            fs::remove_all(path_, ignored);
        }
    }

    const fs::path& path() const noexcept { return path_; }
    const std::string& id() const noexcept { return id_; }

    void publish(const fs::path& destination) {
#ifdef _WIN32
        if (!MoveFileExW(path_.c_str(), destination.c_str(), MOVEFILE_WRITE_THROUGH))
            storage_error("Cannot publish the shared model snapshot.");
#elif defined(__linux__) && defined(SYS_renameat2)
        if (syscall(SYS_renameat2, AT_FDCWD, path_.c_str(), AT_FDCWD, destination.c_str(), RENAME_NOREPLACE) != 0)
            storage_error("Cannot publish the shared model snapshot.");
#elif defined(__APPLE__)
        if (renamex_np(path_.c_str(), destination.c_str(), RENAME_EXCL) != 0)
            storage_error("Cannot publish the shared model snapshot.");
#else
        // Cooperative writers hold the registry lock and the destination has been checked under it.
        std::error_code error;
        fs::rename(path_, destination, error);
        if (error)
            storage_error("Cannot publish the shared model snapshot.");
#endif
        path_.clear();
    }

private:
    fs::path path_;
    std::string id_;
};

std::string uppercase(std::string text) {
    for (auto& ch : text) {
        if (ch >= 'a' && ch <= 'z')
            ch -= 'a' - 'A';
    }
    return text;
}

std::uint64_t install_size(const ModelManifest& manifest) {
    if (manifest.notice.size() > 1024 * 1024 || manifest.notice.find('\0') != std::string::npos ||
        manifest.notice.find_first_not_of(" \t\r\n") == std::string::npos)
        throw ModelError(ModelErrorCode::invalid_manifest, "Model installation requires a license notice.");
    std::uint64_t bytes = 0;
    for (const auto& file : manifest.files) {
        const std::string_view name = file.name;
        if (uppercase(std::string(name.substr(0, name.find('/')))) == uppercase(std::string(notice_file)) ||
            file.bytes > std::numeric_limits<std::uint64_t>::max() - manifest.notice.size() - bytes)
            throw ModelError(ModelErrorCode::invalid_manifest, "Model install manifest has an invalid file or total size.");
        bytes += file.bytes;
    }
    return bytes;
}

class Progress {
public:
    Progress(const ModelInstallOptions& options, std::uint64_t total) : options_(options), total_(total) {}

    void phase(InstallPhase phase) {
        phase_ = phase;
        if (phase == InstallPhase::ready)
            bytes_ = total_;
        notify();
    }

    void transferred(std::uint64_t count) {
        bytes_ += count;
        if (Clock::now() >= next_)
            notify();
    }

    void rewind(std::uint64_t count) {
        bytes_ -= count;
        notify();
    }

private:
    void notify() {
        next_ = Clock::now() + 100ms;
        if (options_.progress) {
            try {
                options_.progress({phase_, bytes_, total_});
            } catch (...) {
                // Progress observers cannot invalidate an install or its post-publication result.
            }
        }
    }

    const ModelInstallOptions& options_;
    const std::uint64_t total_;
    std::uint64_t bytes_ = 0;
    InstallPhase phase_ = InstallPhase::waiting;
    Clock::time_point next_{};
};

using FileSource = std::function<void(std::size_t, const detail::ModelSink&)>;

std::string access_token(const ModelAcquisitionOptions& options) {
    auto token = options.bearer_token.empty() ? hub_token() : options.bearer_token;
    if (token.size() > 4096 ||
        std::ranges::any_of(token, [](unsigned char ch) { return ch <= 32 || ch >= 127; }))
        throw ModelError(ModelErrorCode::network, "Invalid model access token.");
    return token;
}

void require_online(const ModelAcquisitionOptions& options) {
    if (hub_offline(options.offline))
        throw ModelError(ModelErrorCode::offline, "Offline model cache miss. Select a verified file set or import the pinned model locally.");
}

void authorize_download(const ModelAcquisitionOptions& options) {
    require_online(options);
    if (options.consent != DownloadConsent::granted)
        throw ModelError(ModelErrorCode::consent_required, "Review the model notice and approve acquisition, or import a local copy.");
}

void sync_file(const fs::path& path) {
#ifdef _WIN32
    const auto file = CreateFileW(path.c_str(), GENERIC_WRITE, FILE_SHARE_READ,
                                  nullptr, OPEN_EXISTING, FILE_FLAG_OPEN_REPARSE_POINT, nullptr);
    if (file == INVALID_HANDLE_VALUE)
        storage_error("Cannot open a verified model file for flushing.");
    const auto synced = FlushFileBuffers(file);
    CloseHandle(file);
#else
    const auto file = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW);
    if (file < 0)
        storage_error("Cannot open a verified model file for flushing.");
    const auto synced = fsync(file) == 0;
    ::close(file);
#endif
    if (!synced)
        storage_error("Cannot flush a verified model file.");
}

std::uint64_t partial_size(const fs::path& path) {
    if (!entry_exists(path))
        return 0;
    std::error_code error;
    if (!fs::is_regular_file(fs::symlink_status(path, error)) || error)
        storage_error("Unsafe staged Hub file.");
#ifdef _WIN32
    const auto attributes = GetFileAttributesW(path.c_str());
    if (attributes == INVALID_FILE_ATTRIBUTES || (attributes & FILE_ATTRIBUTE_REPARSE_POINT))
        storage_error("Unsafe staged Hub file.");
#endif
    const auto size = fs::file_size(path, error);
    if (error || fs::hard_link_count(path, error) != 1 || error)
        storage_error("Cannot inspect the staged Hub file.");
    return size;
}

void reset_partial(const fs::path& path) {
    std::error_code error;
    fs::remove(path, error);
    if (error)
        storage_error("Cannot remove the invalid staged Hub file.");
}

void fill_partial(const ModelManifest& manifest, const ModelFile& file, const fs::path& path,
                  const ModelAcquisitionOptions& options, std::string_view token, Progress& progress,
                  detail::TransferDeadline deadline, const detail::HubTransfer& transfer) {
    auto offset = partial_size(path);
    if (offset > file.bytes) {
        reset_partial(path);
        offset = 0;
    }
    progress.transferred(offset);
    constexpr int attempts = 4;
    for (int attempt = 1; offset < file.bytes; ++attempt) {
        detail::check_stop(options.install.stop);
        require_online(options);
        std::ofstream output(path, std::ios::binary | std::ios::app);
        if (!output)
            storage_error("Cannot open the staged Hub file.");
        const auto start = offset;
        try {
            const auto used_range = transfer(manifest, file, token, start,
                [&](std::span<const char> bytes) {
                    detail::check_stop(options.install.stop);
                    if (bytes.size() > file.bytes - offset)
                        throw ModelError(ModelErrorCode::integrity, "Received model data exceeds its pinned size.");
                    output.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
                    if (!output)
                        storage_error("Cannot write the staged Hub file.");
                    offset += bytes.size();
                    progress.transferred(bytes.size());
                }, options.install.stop, deadline);
            output.close();
            if (!output)
                storage_error("Cannot finish writing the staged Hub file.");
            if (!used_range && start != 0) {
                reset_partial(path);
                progress.rewind(offset);
                offset = 0;
                if (attempt == attempts)
                    throw ModelError(ModelErrorCode::network, "Model server repeatedly ignored the download byte range.");
            } else if (offset != file.bytes) {
                throw detail::RetryableModelTransfer("Received model data is shorter than its pinned size.");
            }
        } catch (const detail::RetryableModelTransfer&) {
            if (output.is_open())
                output.close();
            if (!output)
                storage_error("Cannot finish writing the staged Hub file.");
            if (attempt == attempts || Clock::now() >= deadline)
                throw;
            // Check cancellation while backing off between attempts.
            for (int interval = 0; interval < attempt * 4; ++interval) {
                detail::check_stop(options.install.stop);
                std::this_thread::sleep_for(25ms);
            }
        } catch (const ModelError& error) {
            if (output.is_open())
                output.close();
            if (error.code() == ModelErrorCode::integrity)
                reset_partial(path);
            throw;
        }
    }
    if (!entry_exists(path)) {
        std::ofstream empty(path, std::ios::binary);
        empty.close();
        if (!empty)
            storage_error("Cannot stage an empty Hub file.");
    }
}

void publish_main(const fs::path& repository, std::string_view revision, const fs::path& staging) {
    const auto refs = repository / "refs";
    ensure_directory(refs);
    const auto pending = staging / "main";
    std::ofstream output(pending, std::ios::binary);
    output << revision;
    output.close();
    if (!output)
        storage_error("Cannot stage the Hub main reference.");
    sync_file(pending);
#ifdef _WIN32
    if (!MoveFileExW(pending.c_str(), (refs / "main").c_str(),
                     MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH))
        storage_error("Cannot publish the Hub main reference.");
#else
    std::error_code error;
    fs::rename(pending, refs / "main", error);
    if (error)
        storage_error("Cannot publish the Hub main reference.");
#endif
}

std::optional<ResolvedModel> pinned_hub(const ModelManifest& manifest, const ModelStorage& storage,
                                        std::stop_token stop) {
    try {
        return resolve_hub_model(manifest, storage.hub, HubSnapshotPolicy::pinned_only, stop);
    } catch (const ModelError& error) {
        if (error.code() != ModelErrorCode::cache_miss)
            throw;
    }
    return {};
}

void ensure_parents(const fs::path& root, const fs::path& relative) {
    auto directory = root;
    for (const auto& component : relative.parent_path()) {
        directory /= component;
        ensure_directory(directory);
    }
}

void move_new_file(const fs::path& source, const fs::path& target) {
#ifdef _WIN32
    if (!MoveFileExW(source.c_str(), target.c_str(), MOVEFILE_WRITE_THROUGH))
        storage_error("Cannot publish a new Hub snapshot file.");
#elif defined(__linux__) && defined(SYS_renameat2)
    if (syscall(SYS_renameat2, AT_FDCWD, source.c_str(), AT_FDCWD, target.c_str(), RENAME_NOREPLACE) != 0)
        storage_error("Cannot publish a new Hub snapshot file.");
#elif defined(__APPLE__)
    if (renamex_np(source.c_str(), target.c_str(), RENAME_EXCL) != 0)
        storage_error("Cannot publish a new Hub snapshot file.");
#else
    // The repository lock serializes cooperating native writers.
    if (entry_exists(target))
        storage_error("A Hub snapshot entry already exists.");
    std::error_code error;
    fs::rename(source, target, error);
    if (error)
        storage_error("Cannot publish a new Hub snapshot file.");
#endif
}

ResolvedModel install_hub(const ModelManifest& manifest, const ModelStorage& storage,
                           const ModelAcquisitionOptions& options, std::string_view token,
                           const detail::HubTransfer& transfer, const detail::HashProgress& hash_progress) {
    const auto stop = options.install.stop;
    const auto total = install_size(manifest);
    if (storage.hub.empty())
        storage_error("Specify a directory for the Hub model cache.");
    const auto hub = detail::absolute_location(storage.hub);
    for (const auto& other : {storage.registry, storage.compiled}) {
        if (other.empty())
            continue;
        const auto boundary = detail::absolute_location(other);
        if (detail::inside(hub, boundary) || detail::inside(boundary, hub))
            storage_error("Hub weights require a directory separate from the registry and compiled state.");
    }
    const auto repository = hub / detail::cache_repository(manifest);
    std::error_code error;
    fs::create_directories(hub, error);
    if (error)
        storage_error("Cannot create the Hub model cache.");
    ensure_directory(repository);

    Progress progress(options.install, total);
    progress.phase(InstallPhase::waiting);
    RegistryLock lock(repository / ".native-download.lock", true);
    lock.wait(stop, ModelDestination::hub);
    if (auto existing = pinned_hub(manifest, storage, stop)) {
        if (options.publish_hub_main && !hub_offline(options.offline)) {
            StagingDirectory ref(repository, manifest.revision);
            publish_main(repository, manifest.revision, ref.path());
        }
        progress.transferred(total);
        progress.phase(InstallPhase::ready);
        return std::move(*existing);
    }
    require_online(options);
    const auto snapshots = repository / "snapshots";
    ensure_directory(snapshots);
    const auto destination = snapshots / manifest.revision;
    const bool extend = entry_exists(destination);
    const auto partials = repository / ".planb-downloads";
    ensure_directory(partials);
    const auto prefixes = partials / manifest.revision;
    ensure_directory(prefixes);

    ResolvedModel result{ModelSource::hub_snapshot, {}, manifest.revision};
    std::vector<fs::path> pending;
    std::uint64_t remaining = 0;
    progress.phase(InstallPhase::transferring);
    for (const auto& file : manifest.files) {
        detail::check_stop(stop);
        const auto relative = detail::utf8_path(file.name);
        if (extend) {
            const ModelManifest single{manifest.repository, manifest.revision, {file}, {}};
            if (const auto hit = pinned_hub(single, storage, stop)) {
                result.files.push_back(hit->files.front());
                pending.emplace_back();
                progress.transferred(file.bytes);
                continue;
            }
        }
        const auto prefix = prefixes / file.sha256;
        ensure_directory(prefix);
        ensure_parents(prefix, relative);
        const auto partial = prefix / relative;
        const auto saved = partial_size(partial);
        remaining += file.bytes - (saved <= file.bytes ? saved : 0);
        result.files.push_back(destination / relative);
        pending.push_back(partial);
    }
    const auto space = fs::space(snapshots, error);
    if (error || space.available < remaining + manifest.notice.size())
        storage_error("Insufficient disk space for the pinned Hub model.");

    const auto deadline = Clock::now() + detail::download_budget;
    for (std::size_t index = 0; index < manifest.files.size(); ++index) {
        if (!pending[index].empty())
            fill_partial(manifest, manifest.files[index], pending[index], options, token, progress, deadline, transfer);
    }
    progress.phase(InstallPhase::verifying);
    for (std::size_t index = 0; index < manifest.files.size(); ++index) {
        const auto& partial = pending[index];
        if (partial.empty())
            continue;
        try {
            detail::verify_file_with_progress(partial, manifest.files[index], stop, hash_progress);
        } catch (const ModelError& failure) {
            if (failure.code() == ModelErrorCode::integrity)
                reset_partial(partial);
            throw;
        }
        sync_file(partial);
    }

    // Keep an incomplete batch outside the published snapshot. Only validated
    // missing files may extend an existing revision.
    StagingDirectory staged(repository, manifest.revision);
    for (std::size_t index = 0; index < manifest.files.size(); ++index) {
        if (pending[index].empty())
            continue;
        const auto relative = detail::utf8_path(manifest.files[index].name);
        ensure_parents(staged.path(), relative);
        if (extend)
            ensure_parents(destination, relative);
    }
    detail::check_stop(stop);
    for (std::size_t index = 0; index < manifest.files.size(); ++index) {
        if (!pending[index].empty())
            move_new_file(pending[index], staged.path() / detail::utf8_path(manifest.files[index].name));
    }
    if (extend) {
        std::vector<std::size_t> published;
        published.reserve(pending.size());
        try {
            for (std::size_t index = 0; index < pending.size(); ++index) {
                if (pending[index].empty())
                    continue;
                move_new_file(staged.path() / detail::utf8_path(manifest.files[index].name), result.files[index]);
                published.push_back(index);
            }
        } catch (...) {
            for (const auto index : published) {
                std::error_code ignored;
                fs::remove(result.files[index], ignored);
            }
            throw;
        }
    } else {
        staged.publish(destination);
    }
    if (options.publish_hub_main) {
        StagingDirectory ref(repository, manifest.revision);
        publish_main(repository, manifest.revision, ref.path());
    }
    progress.phase(InstallPhase::ready);
    return result;
}

ResolvedModel install(const ModelManifest& manifest, const ModelStorage& storage,
                       const ModelInstallOptions& options, const FileSource& source) {
    detail::check_stop(options.stop);
    const auto total = install_size(manifest);
    if (storage.registry.empty())
        storage_error("Specify a directory for the shared model registry.");
    const auto registry = detail::absolute_location(storage.registry);
    for (const auto& other : {storage.hub, storage.compiled}) {
        if (other.empty())
            continue;
        const auto boundary = detail::absolute_location(other);
        if (detail::inside(boundary, registry) || detail::inside(registry, boundary))
            storage_error("Shared model registry requires a directory separate from Hub and compiled state.");
    }

    std::error_code error;
    fs::create_directories(registry, error);
    if (error)
        storage_error("Cannot create the shared model registry.");
    const auto repository = registry / detail::cache_repository(manifest);
    ensure_directory(repository);
    const auto snapshots = repository / "snapshots";
    ensure_directory(snapshots);

    Progress progress(options, total);
    progress.phase(InstallPhase::waiting);
    RegistryLock lock(repository / (".planb-install-" + manifest.revision + ".lock"));
    lock.wait(options.stop, ModelDestination::registry);
    if (auto existing = detail::resolve_registry(manifest, storage, options.stop)) {
        progress.phase(InstallPhase::ready);
        return std::move(*existing);
    }
    detail::require_disjoint_registry_selection(manifest, repository, options.stop);
    const auto primary = snapshots / manifest.revision;
    const auto space = fs::space(snapshots, error);
    if (error || space.available < total + manifest.notice.size())
        storage_error("Insufficient disk space for the pinned model install.");

    StagingDirectory staged(snapshots, manifest.revision);
    auto destination = primary;
    if (entry_exists(primary)) {
        const auto selections = repository / detail::registry_selections_folder;
        ensure_directory(selections);
        const auto revision = selections / manifest.revision;
        ensure_directory(revision);
        destination = revision / ("selection-" + staged.id());
    }
    ResolvedModel result{ModelSource::registry, {}, manifest.revision};
    result.files.reserve(manifest.files.size());
    progress.phase(InstallPhase::transferring);
    for (std::size_t index = 0; index < manifest.files.size(); ++index) {
        detail::check_stop(options.stop);
        const auto& file = manifest.files[index];
        const auto relative = detail::utf8_path(file.name);
        const auto path = staged.path() / relative;
        fs::create_directories(path.parent_path(), error);
        if (error)
            storage_error("Cannot create a model staging subdirectory.");
        std::ofstream output(path, std::ios::binary);
        if (!output)
            storage_error("Cannot open a staged model file.");
        std::uint64_t remaining = file.bytes;
        source(index, [&](std::span<const char> bytes) {
            detail::check_stop(options.stop);
            if (bytes.size() > remaining)
                throw ModelError(ModelErrorCode::integrity, "Received model data exceeds its pinned size.");
            output.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
            if (!output)
                storage_error("Cannot write the staged model file.");
            remaining -= bytes.size();
            progress.transferred(bytes.size());
        });
        output.close();
        if (!output)
            storage_error("Cannot finish writing the staged model file.");
        if (remaining != 0)
            throw ModelError(ModelErrorCode::integrity, "Received model data is shorter than its pinned size.");
        result.files.push_back(destination / relative);
    }
    progress.phase(InstallPhase::verifying);
    for (const auto& file : manifest.files)
        detail::verify_file(staged.path() / detail::utf8_path(file.name), file, options.stop);

    std::ofstream notice(staged.path() / detail::utf8_path(notice_file), std::ios::binary);
    notice.write(manifest.notice.data(), static_cast<std::streamsize>(manifest.notice.size()));
    notice.close();
    if (!notice)
        storage_error("Cannot write the model license notice.");

    detail::check_stop(options.stop);
    staged.publish(destination);
    progress.phase(InstallPhase::ready);
    return result;
}

} // namespace

ResolvedModel import_model(const ModelManifest& manifest, const ModelStorage& storage,
                           const fs::path& source, const ModelInstallOptions& options) {
    if (source.empty())
        throw ModelError(ModelErrorCode::cache_miss, "Select a local model file or directory to import.");
    const auto verified = resolve_model(manifest, storage, source, options.stop);
    return install(manifest, storage, options, [&](std::size_t index, const detail::ModelSink& sink) {
        std::ifstream input(verified.files[index], std::ios::binary);
        if (!input)
            storage_error("Cannot read the selected model import.");
        std::array<char, 64 * 1024> buffer{};
        while (input) {
            input.read(buffer.data(), static_cast<std::streamsize>(buffer.size()));
            if (const auto count = input.gcount(); count > 0)
                sink(std::span(buffer.data(), static_cast<std::size_t>(count)));
        }
        if (!input.eof() || input.bad())
            storage_error("Cannot finish reading the selected model import.");
    });
}

ResolvedModel detail::acquire_with_transport(const ModelManifest& manifest, const ModelStorage& storage,
                                             const ModelAcquisitionOptions& options,
                                             const ModelTransfer& transfer) {
    try {
        return resolve_model(manifest, storage, {}, options.install.stop);
    } catch (const ModelError& error) {
        if (error.code() != ModelErrorCode::cache_miss)
            throw;
    }
    authorize_download(options);
    if (!transfer)
        throw ModelError(ModelErrorCode::network, "HTTPS acquisition is unavailable on this platform. Import a verified local copy.");
    const auto token = access_token(options);

    const auto deadline = Clock::now() + detail::download_budget;
    return install(manifest, storage, options.install, [&](std::size_t index, const ModelSink& sink) {
        check_stop(options.install.stop);
        if (Clock::now() >= deadline)
            throw ModelError(ModelErrorCode::network, "Model download timed out.");
        require_online(options);
        transfer(manifest, manifest.files[index], token, sink, options.install.stop, deadline);
    });
}

ResolvedModel detail::acquire_hub_with_transport(const ModelManifest& manifest, const ModelStorage& storage,
                                                 const ModelAcquisitionOptions& options, const HubTransfer& transfer,
                                                 const HashProgress& hash_progress) {
    if (auto existing = pinned_hub(manifest, storage, options.install.stop)) {
        if (!options.publish_hub_main || options.consent != DownloadConsent::granted || hub_offline(options.offline))
            return std::move(*existing);
    }
    authorize_download(options);
    return install_hub(manifest, storage, options, access_token(options), transfer, hash_progress);
}

ResolvedModel acquire_model(const ModelManifest& manifest, const ModelStorage& storage,
                            const ModelAcquisitionOptions& options) {
    if (options.destination == ModelDestination::hub)
        return detail::acquire_hub_with_transport(manifest, storage, options,
            [](const auto& target, const auto& file, auto token, auto offset, const auto& sink, auto stop, auto deadline) {
                return detail::transfer_model_http(target, file, token, offset, sink, stop, deadline);
            });
    return detail::acquire_with_transport(manifest, storage, options,
        [](const auto& target, const auto& file, auto token, const auto& sink, auto stop, auto deadline) {
            (void)detail::transfer_model_http(target, file, token, 0, sink, stop, deadline);
        });
}

} // namespace planb::llm
