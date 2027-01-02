// Copyright (C) 2026-2027 Denis Roio, Plan B foundation
// SPDX-License-Identifier: GPL-3.0-or-later

#include <planb/models.hpp>

#include <array>
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <map>
#include <random>
#include <stdexcept>
#include <thread>

#ifndef _WIN32
#include <pwd.h>
#include <unistd.h>
#endif

namespace fs = std::filesystem;
using namespace planb::llm;

namespace {

const std::string pinned(40, '1');
const std::string moved(40, '2');
const ModelFile weights{"weights.gguf", 3, "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"};
const ModelFile config{"config/main.json", 5, "2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824"};
const ModelFile tiny{"tiny.bin", config.bytes, config.sha256};
const char fixture_notice[] = "Synthetic model fixture\nLicense: CC0-1.0\n";
const ModelManifest single{"fixtures/test", pinned, {weights}, {}};
const ModelManifest multi{"fixtures/test", pinned, {weights, config}, {}};

void require(bool condition, const char* message) {
    if (!condition)
        throw std::runtime_error(message);
}

template<typename Run>
void require_error(ModelErrorCode code, Run run) {
    try {
        run();
    } catch (const ModelError& error) {
        require(error.code() == code, error.what());
        return;
    }
    throw std::runtime_error("Expected a model error.");
}

class Fixture {
public:
    Fixture() {
        std::random_device random;
        const auto temporary = fs::temp_directory_path();
        for (int attempt = 0; attempt < 20; ++attempt) {
            const auto directory = temporary / ("planb-models-" + std::to_string(random()));
            if (fs::create_directory(directory)) {
                root = directory;
                return;
            }
        }
        throw std::runtime_error("Could not allocate a model fixture.");
    }

    Fixture(const Fixture&) = delete;
    Fixture& operator=(const Fixture&) = delete;
    ~Fixture() {
        std::error_code error;
        fs::remove_all(root, error);
    }

    fs::path root;
};

void write(const fs::path& path, const char* text) {
    if (path.has_parent_path())
        fs::create_directories(path.parent_path());
    std::ofstream file(path, std::ios::binary);
    file << text;
    file.close();
    require(static_cast<bool>(file), "Could not write a fixture file.");
}

void locations() {
    Fixture fixture;
    const auto home = fixture.root / u8"caf\u00e9";
    const auto local = fixture.root / u8"\u6a21\u578b";
    const auto text = [](const fs::path& path) {
        const auto utf8 = path.u8string();
        return std::string(utf8.begin(), utf8.end());
    };
    std::map<std::string_view, std::string> values{
        {"HF_HUB_CACHE", text(fixture.root / "current")},
        {"HUGGINGFACE_HUB_CACHE", text(fixture.root / "legacy")},
        {"HF_HOME", text(fixture.root / "hf-home")},
#ifdef _WIN32
        {"USERPROFILE", text(home)},
        {"LOCALAPPDATA", text(local)},
#else
        {"HOME", text(home)},
        {"XDG_DATA_HOME", text(local)},
#endif
    };
    const Environment environment = [&](std::string_view name) {
        const auto found = values.find(name);
        return found == values.end() ? std::string{} : found->second;
    };
    auto storage = model_storage({}, environment);
    require(storage.registry == local / "local-ai" / "models", "Wrong default shared registry.");
    require(storage.compiled == local / "local-ai" / "compiled", "Wrong default compiled state.");
    require(storage.hub == fixture.root / "current", "HF_HUB_CACHE lost priority.");
    const auto configured = model_storage({fixture.root / "network-free",
                                           fixture.root / "hub-override",
                                           fixture.root / "accelerator"}, environment);
    require(configured.hub == fixture.root / "hub-override" &&
            configured.registry == fixture.root / "network-free" &&
            configured.compiled == fixture.root / "accelerator", "Explicit storage override was ignored.");
    values.erase("HF_HUB_CACHE");
    require(model_storage({}, environment).hub == fixture.root / "legacy", "Legacy Hub override ignored.");
    values.erase("HUGGINGFACE_HUB_CACHE");
    require(model_storage({}, environment).hub == fixture.root / "hf-home" / "hub", "Wrong HF_HOME layout.");
    values.erase("HF_HOME");
    require(model_storage({}, environment).hub == home / ".cache" / "huggingface" / "hub",
            "Wrong Transcribe-compatible default.");
#ifdef _WIN32
    values.erase("LOCALAPPDATA");
    require(model_storage({}, environment).registry == home / "AppData" / "Local" / "local-ai" / "models",
            "Missing LOCALAPPDATA did not use the Windows user profile.");
    values.erase("USERPROFILE");
    values["HOMEDRIVE"] = "D:";
    values["HOMEPATH"] = "\\Users\\fixture";
    require(model_storage({}, environment).hub == fs::path("D:\\Users\\fixture") / ".cache" / "huggingface" / "hub",
            "Windows drive and home path were not combined.");
    values.erase("HOMEPATH");
    require(model_storage({}, environment).hub.empty(), "Incomplete Windows home became a cache root.");
#else
    values.erase("XDG_DATA_HOME");
    require(model_storage({}, environment).registry == home / ".local" / "share" / "local-ai" / "models",
            "Missing XDG_DATA_HOME did not use the POSIX home.");
    values.erase("HOME");
    const auto* account = getpwuid(getuid());
    require(account && account->pw_dir && *account->pw_dir, "POSIX test account has no home directory.");
    require(model_storage({}, environment).hub == fs::path(account->pw_dir) / ".cache" / "huggingface" / "hub",
            "Missing HOME did not fall back to the POSIX account.");
#endif
    require(!hub_offline(false, environment) && hub_offline(true, environment), "Explicit offline flag was ignored.");
    values["HF_HUB_OFFLINE"] = "0";
    values["TRANSFORMERS_OFFLINE"] = "TrUe";
    require(hub_offline(false, environment), "False Hub flag masked true Transformers flag.");
    values["HF_HUB_OFFLINE"] = "On";
    values["TRANSFORMERS_OFFLINE"] = "off";
    require(hub_offline(false, environment), "False Transformers flag masked true Hub flag.");
    require(hub_token(environment).empty(), "Missing token did not yield an empty credential.");
    values["HUGGINGFACE_HUB_TOKEN"] = "stub-legacy";
    require(hub_token(environment) == "stub-legacy", "Legacy token override was ignored.");
    values["HF_TOKEN"] = "stub-current";
    require(hub_token(environment) == "stub-current", "HF_TOKEN did not take precedence.");
    require(compiled_cache(storage, "onnx") == fs::canonical(fixture.root) / storage.compiled.lexically_relative(fixture.root) / "onnx",
            "Wrong compiled state directory.");
    require(compiled_cache(storage, "cpu") != compiled_cache(storage, "onnx"), "Providers overlap.");
    require(fs::is_empty(fixture.root), "Storage discovery modified the filesystem.");
    storage.compiled = storage.registry / "compiled";
    require_error(ModelErrorCode::storage, [&] { (void)compiled_cache(storage, "onnx"); });
}

void resolution() {
    Fixture fixture;
    const ModelStorage storage{fixture.root / u8"r\u00e9gistry", fixture.root / u8"\u6a21\u578b",
                               fixture.root / "compiled"};
    const auto repository = storage.hub / "models--fixtures--test";
    const auto snapshot = repository / "snapshots" / pinned;
    const auto legacy = repository / "snapshots" / moved;
    const auto explicit_file = fixture.root / u8"caf\u00e9" / "renamed.bin";
    require_error(ModelErrorCode::cache_miss, [&] { (void)resolve_model(single, storage); });
    require(fs::is_empty(fixture.root), "Cache miss created storage.");
    write(snapshot / weights.name, "abc");
    write(snapshot / config.name, "hello");
    const auto before = fs::last_write_time(snapshot / weights.name);
    auto found = resolve_model(multi, storage);
    require(found.source == ModelSource::hub_snapshot && found.snapshot_revision == pinned,
            "Pinned Hub snapshot was ignored.");
    require(found.files == std::vector{fs::canonical(snapshot / weights.name),
                                       fs::canonical(snapshot / config.name)}, "Wrong file set or ordering.");
    require(fs::equivalent(found.files.front(), snapshot / weights.name) &&
            fs::last_write_time(snapshot / weights.name) == before &&
            !fs::exists(storage.registry), "Existing weights were copied or modified.");
    const auto direct = resolve_hub_model(multi, storage.hub);
    require(direct.files == found.files && direct.snapshot_revision == found.snapshot_revision,
            "Hub-only and registry-capable consumers resolved different files.");

    write(explicit_file, "abc");
    found = resolve_model(single, storage, explicit_file);
    require(found.source == ModelSource::explicit_path && found.files.front() == fs::canonical(explicit_file),
            "Explicit Unicode file was ignored.");
    require(resolve_model(multi, storage, snapshot).files.size() == 2, "Explicit directory failed.");
    require_error(ModelErrorCode::cache_miss, [&] {
        (void)resolve_model(single, storage, fixture.root / "missing");
    });
    write(explicit_file, "abd");
    require_error(ModelErrorCode::integrity, [&] { (void)resolve_model(single, storage, explicit_file); });

    const auto registered = storage.registry / "models--fixtures--test" / "snapshots" / pinned;
    write(registered / weights.name, "abc");
    require(resolve_model(single, storage).source == ModelSource::registry, "Registry priority lost.");
    fs::remove_all(storage.registry);
    fs::rename(snapshot, legacy);
    write(repository / "refs" / "main", moved.c_str());
    found = resolve_model(multi, storage);
    require(found.snapshot_revision == moved && fs::equivalent(found.files.front(), legacy / weights.name),
            "Verified moved snapshot was not reused in place.");
    require_error(ModelErrorCode::cache_miss, [&] { (void)resolve_hub_model(multi, storage.hub); });
    require(resolve_hub_model(multi, storage.hub, HubSnapshotPolicy::allow_verified_older).files == found.files,
            "Automatic Hub selection did not reuse verified older files.");
#ifndef _WIN32
    fs::create_directory_symlink(legacy, snapshot);
    require_error(ModelErrorCode::integrity, [&] { (void)resolve_hub_model(multi, storage.hub); });
    fs::remove(snapshot);
#endif
    write(snapshot / weights.name, "abd");
    require_error(ModelErrorCode::integrity, [&] { (void)resolve_model(single, storage); });
    fs::remove(snapshot / weights.name);
    fs::create_directories((snapshot / config.name).parent_path());
    fs::rename(legacy / config.name, snapshot / config.name);
    require_error(ModelErrorCode::cache_miss, [&] { (void)resolve_model(multi, storage); });

    const auto blob = repository / "blobs" / weights.sha256;
    write(blob, "abd");
    found = resolve_model(single, storage);
    require(found.snapshot_revision == moved, "A blob digest in a filename was trusted by itself.");
    write(blob, "abc");
    require(resolve_model(single, storage).source == ModelSource::hub_blob, "Verified legacy blob was ignored.");
    require_error(ModelErrorCode::cache_miss, [&] { (void)resolve_hub_model(single, storage.hub); });

#ifndef _WIN32
    fs::create_symlink(fs::path("../../blobs") / weights.sha256, snapshot / weights.name);
    found = resolve_model(single, storage);
    require(found.snapshot_revision == pinned && found.files.front() == fs::canonical(blob),
            "A standard Hub snapshot link was not reused.");
    fs::remove(snapshot / weights.name);
    write(explicit_file, "abc");
    fs::create_symlink(explicit_file, snapshot / weights.name);
    require_error(ModelErrorCode::integrity, [&] { (void)resolve_model(single, storage); });
#endif

    for (const auto* invalid : {"..", "dir/../x", "dir//x", "dir/COM1.txt", "a\\weights", "a:stream"}) {
        auto manifest = single;
        manifest.files.front().name = invalid;
        require_error(ModelErrorCode::invalid_manifest, [&] { (void)resolve_model(manifest, storage); });
    }
    auto invalid_revision = single;
    invalid_revision.revision = "main";
    require_error(ModelErrorCode::invalid_manifest, [&] { (void)resolve_model(invalid_revision, storage); });
    auto duplicate = single;
    duplicate.files.push_back({"WEIGHTS.gguf", weights.bytes, weights.sha256});
    require_error(ModelErrorCode::invalid_manifest, [&] { (void)resolve_model(duplicate, storage); });
    duplicate.files.back().name = "WEIGHTS.gguf/child";
    require_error(ModelErrorCode::invalid_manifest, [&] { (void)resolve_model(duplicate, storage); });
    std::stop_source stop;
    stop.request_stop();
    require_error(ModelErrorCode::cancelled, [&] { (void)resolve_model(single, storage, {}, stop.get_token()); });
}

void legacy_exports() {
    Fixture fixture;
    constexpr std::array<std::string_view, 3> names{"weights.bin", "config.json", "sub/encoder.xml"};
    const auto hub = fixture.root / u8"caf\u00e9";
    const auto repo = hub / "models--fixtures--export";
    const auto snapshots = repo / "snapshots";
    const auto preferred = snapshots / "ref-selected";
    const auto recent = snapshots / "most-recent";
    const auto partial = snapshots / "partial";
    const auto ref = repo / "refs" / "main";
    for (const auto& directory : {preferred, recent, snapshots / ".partial-fixture"}) {
        for (const auto name : names)
            write(directory / name, "synthetic");
    }
    write(partial / names[0], "synthetic");
    write(partial / names[1], "synthetic");
    fs::create_directories(partial / names[2]);
    fs::last_write_time(preferred, fs::last_write_time(recent) - std::chrono::hours(24));
    const auto find = [&] { return find_hub_export("fixtures/export", hub, names); };
    require(complete_model_export(preferred, names) && !complete_model_export(partial, names),
            "Legacy local export must contain all required regular files.");
    write(ref, "ref-selected");
    require(find() == fs::canonical(preferred), "refs/main lost priority to the newest export.");
    for (const auto* stale : {"missing", "partial", "../outside", "D:drive", ".partial-fixture", "ref-selected\n"}) {
        write(ref, stale);
        require(find() == fs::canonical(recent), "Stale or invalid ref displaced a complete export.");
    }
    const std::string oversized(256, 'x');
    write(ref, oversized.c_str());
    require(find() == fs::canonical(recent), "Oversized ref displaced a complete export.");
#ifndef _WIN32
    const auto blob = repo / "blobs" / "fixture";
    write(blob, "synthetic");
    fs::remove(preferred / names[0]);
    fs::create_symlink(blob, preferred / names[0]);
    write(ref, "ref-selected");
    require(find() == fs::canonical(preferred), "Standard Hub blob link was not reused for a legacy export.");
    const auto outside = fixture.root / "outside";
    write(outside, "synthetic");
    fs::remove(preferred / names[0]);
    fs::create_symlink(outside, preferred / names[0]);
    require(find() == fs::canonical(recent), "Legacy export used a file outside its Hub repository.");
#endif
    fs::remove_all(preferred);
    fs::remove_all(recent);
    require(!find(), "Partial or staged export appeared ready.");
    constexpr std::array<std::string_view, 1> unsafe{"../escaped"};
    require_error(ModelErrorCode::invalid_manifest, [&] { (void)complete_model_export(partial, unsafe); });
    require_error(ModelErrorCode::invalid_manifest, [&] { (void)find_hub_export("../export", hub, names); });
}

void local_import() {
    Fixture fixture;
    const ModelStorage storage{fixture.root / u8"r\u00e9gistry", fixture.root / "hub", fixture.root / "compiled"};
    const auto source = fixture.root / u8"caf\u00e9";
    const auto snapshots = storage.registry / "models--fixtures--test" / "snapshots";
    const auto published = snapshots / pinned;
    write(source / weights.name, "abc");
    write(source / config.name, "hello");
    auto manifest = multi;
    require_error(ModelErrorCode::invalid_manifest, [&] { (void)import_model(manifest, storage, source); });
    require(!fs::exists(storage.registry), "Missing notice modified the registry.");
    manifest.notice = "Synthetic model fixture\nLicense: CC0-1.0\n";

    std::stop_source stop;
    const ModelInstallOptions cancel{stop.get_token(), [&](InstallProgress p) {
        if (p.phase == InstallPhase::verifying)
            stop.request_stop();
    }};
    require_error(ModelErrorCode::cancelled, [&] { (void)import_model(manifest, storage, source, cancel); });
    require(fs::is_empty(snapshots), "Cancelled import left a stage or published model.");

    const auto leftover = snapshots / ".planb-partial-fixture";
    write(leftover / weights.name, "abc");
    write(leftover / config.name, "hello");
    require_error(ModelErrorCode::cache_miss, [&] { (void)resolve_model(manifest, storage); });
    write(source / config.name, "hellx");
    require_error(ModelErrorCode::integrity, [&] { (void)import_model(manifest, storage, source); });
    require(!fs::exists(published), "Import published a mismatched model.");
    write(source / config.name, "hello");

    write(published / weights.name, "abc");
    require_error(ModelErrorCode::storage, [&] { (void)import_model(manifest, storage, source); });
    require(!fs::exists(published / config.name), "Import overwrote an existing partial snapshot.");
    fs::remove_all(published);

    std::vector<InstallProgress> progress;
    const auto result = import_model(manifest, storage, source, {{}, [&](InstallProgress p) {
        progress.push_back(p);
    }});
    require(result.source == ModelSource::registry && result.snapshot_revision == pinned &&
            result.files.size() == 2, "Import did not publish the pinned file set.");
    require(!fs::equivalent(source / weights.name, result.files.front()), "Local import did not make its own copy.");
    require(fs::equivalent(result.files.front(), published / weights.name), "Imported weights are not in the registry.");
    require(progress.size() >= 4 && progress.front().phase == InstallPhase::waiting &&
            progress.back().phase == InstallPhase::ready && progress.back().bytes == 8,
            "Import did not report complete bounded progress.");
    std::uint64_t received = 0;
    for (const auto& event : progress) {
        require(event.total_bytes == 8 && event.bytes >= received && event.bytes <= event.total_bytes,
                "Import progress is not monotonic within the pinned total.");
        received = event.bytes;
    }

    std::ifstream notice(published / ".planb-notice.txt", std::ios::binary);
    require(std::string(std::istreambuf_iterator<char>(notice), {}) == manifest.notice,
            "The published notice differs from the trusted notice.");
    const auto provider = compiled_cache(storage, "onnx");
    write(provider / "compiled-test.bin", "cache");
    fs::remove_all(storage.compiled);
    const auto offline = acquire_model(manifest, storage, {.offline = true});
    require(offline.files == resolve_model(manifest, storage).files &&
            fs::exists(leftover / weights.name) && fs::exists(published / ".planb-notice.txt"),
            "Removing provider state did not preserve the shared snapshots.");
}

void sibling_import(bool tiny_first) {
    Fixture fixture;
    const ModelStorage storage{fixture.root / "registry", fixture.root / "hub", {}};
    const auto sources = fixture.root / "sources";
    write(sources / weights.name, "abc");
    write(sources / tiny.name, "hello");
    const ModelManifest turbo{single.repository, pinned, {weights}, fixture_notice};
    const ModelManifest small{single.repository, pinned, {tiny}, "Tiny fixture\nLicense: CC0-1.0\n"};
    const auto& first = tiny_first ? small : turbo;
    const auto& second = tiny_first ? turbo : small;
    const auto legacy = storage.registry / "models--fixtures--test" / "snapshots" / pinned;
    const auto first_result = import_model(first, storage, sources);
    const auto first_path = first_result.files.at(0);
    const auto first_mtime = fs::last_write_time(first_path);
    require(fs::equivalent(first_path, legacy / first.files.front().name), "First selection lost its legacy path.");
    require_error(ModelErrorCode::cache_miss, [&] { (void)resolve_model(second, storage); });

    const auto second_result = import_model(second, storage, sources);
    for (const auto* selection : {&first, &second}) {
        const auto expected = selection == &first ? first_result.files : second_result.files;
        const auto offline = acquire_model(*selection, storage, {.offline = true});
        require(offline.files == expected && offline.source == ModelSource::registry &&
                offline.snapshot_revision == pinned, "Offline sibling resolved the wrong file.");
        require(import_model(*selection, storage, sources).files == expected, "Reimport duplicated a selection.");
        std::ifstream notice(expected.front().parent_path() / ".planb-notice.txt", std::ios::binary);
        require(std::string(std::istreambuf_iterator<char>(notice), {}) == selection->notice,
                "Sibling license notice was lost or replaced.");
    }
    require(fs::last_write_time(first_path) == first_mtime && !fs::exists(legacy / second.files.front().name),
            "Sibling import touched the original snapshot.");

    const ModelManifest combined{single.repository, pinned, {weights, tiny}, fixture_notice};
    require_error(ModelErrorCode::cache_miss, [&] { (void)resolve_model(combined, storage); });
    require_error(ModelErrorCode::storage, [&] { (void)import_model(combined, storage, sources); });

    auto conflict = second;
    conflict.files.front().bytes = 0;
    conflict.files.front().sha256 = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855";
    const auto empty_file = fixture.root / "empty";
    write(empty_file, "");
    require_error(ModelErrorCode::integrity, [&] { (void)import_model(conflict, storage, empty_file); });
    require(resolve_model(second, storage).files == second_result.files, "Conflict changed the admitted selection.");

    auto escaped = second;
    escaped.files.front().name = "../escape.bin";
    require_error(ModelErrorCode::invalid_manifest, [&] { (void)import_model(escaped, storage, empty_file); });

    auto bad_digest = second;
    bad_digest.files.front().name = "unrelated.bin";
    const auto changing_source = fixture.root / "changing";
    write(changing_source, tiny_first ? "abc" : "hello");
    bool changed = false;
    require_error(ModelErrorCode::integrity, [&] {
        (void)import_model(bad_digest, storage, changing_source, {{}, [&](InstallProgress progress) {
            if (progress.phase == InstallPhase::transferring) {
                write(changing_source, tiny_first ? "abx" : "hellx");
                changed = true;
            }
        }});
    });
    require(changed, "The bad-digest fixture never reached staging.");
    require_error(ModelErrorCode::cache_miss, [&] { (void)resolve_model(bad_digest, storage); });

    write(sources / config.name, "hello");
    const ModelFile metadata{"config/extra.json", weights.bytes, weights.sha256};
    write(sources / metadata.name, "abc");
    const ModelManifest bundle{single.repository, pinned, {config, metadata}, fixture_notice};
    const auto bundle_result = import_model(bundle, storage, sources);
    require(bundle_result.files.size() == 2 &&
            bundle_result.files.front().parent_path() == bundle_result.files.back().parent_path() &&
            resolve_model(bundle, storage).files == bundle_result.files,
            "A disjoint multi-file set did not resolve as a unit.");
    const ModelManifest subset{single.repository, pinned, {metadata}, fixture_notice};
    require(import_model(subset, storage, sources).files == std::vector{bundle_result.files.back()},
            "An already installed subset was copied or resolved incorrectly.");

    auto adjacent = subset;
    adjacent.files.front().name = "config/standalone.json";
    write(sources / adjacent.files.front().name, "abc");
    const auto adjacent_result = import_model(adjacent, storage, sources);
    require(resolve_model(adjacent, storage).files == adjacent_result.files &&
            resolve_model(bundle, storage).files == bundle_result.files,
            "Disjoint paths under a common directory did not stay independently resolvable.");
    auto descendant = subset;
    descendant.files.front().name += "/child.bin";
    require_error(ModelErrorCode::storage, [&] {
        (void)import_model(descendant, storage, sources / metadata.name);
    });

    auto alias = second;
    alias.files.front().name = tiny_first ? "WEIGHTS.GGUF" : "TINY.BIN";
    ModelFile independent = config;
    independent.name = "independent.txt";
    alias.files.push_back(independent);
    const auto aliases = fixture.root / "aliases";
    write(aliases / alias.files.front().name, tiny_first ? "abc" : "hello");
    write(aliases / independent.name, "hello");
    require_error(ModelErrorCode::storage, [&] { (void)import_model(alias, storage, aliases); });

#ifndef _WIN32
    const auto displaced = fixture.root / "displaced";
    fs::rename(second_result.files.front(), displaced);
    fs::create_symlink(displaced, second_result.files.front());
    require_error(ModelErrorCode::integrity, [&] { (void)resolve_model(second, storage); });
    fs::remove(second_result.files.front());
    fs::rename(displaced, second_result.files.front());
    require(resolve_model(second, storage).files == second_result.files, "Restored sibling was not reusable.");
#endif
    std::size_t payloads = 0;
    for (const auto& entry : fs::recursive_directory_iterator(storage.registry)) {
        if (entry.is_regular_file() && entry.path().filename() != ".planb-notice.txt" &&
            entry.path().extension() != ".lock")
            ++payloads;
    }
    require(payloads == 5, "Registry contains an unexpected payload or duplicate copy.");
    require(!fs::exists(storage.hub), "Local sibling import touched the Hub cache.");
}

bool await_marker(const fs::path& marker) {
    using namespace std::chrono_literals;
    const auto deadline = std::chrono::steady_clock::now() + 10s;
    do {
        if (fs::exists("abort"))
            return false;
        if (fs::exists(marker))
            return true;
        std::this_thread::sleep_for(10ms);
    } while (std::chrono::steady_clock::now() < deadline);
    return false;
}

void process_registry(std::string_view role, bool tiny_first) {
    const ModelStorage storage{fs::current_path() / "registry", {}, {}};
    const ModelManifest turbo{single.repository, pinned, {weights}, fixture_notice};
    const ModelManifest small{single.repository, pinned, {tiny}, fixture_notice};
    const auto& first = tiny_first ? small : turbo;
    const auto& second = tiny_first ? turbo : small;
    const auto snapshots = storage.registry / "models--fixtures--test" / "snapshots";

    if (role == "registry-interrupt") {
        (void)import_model(first, storage, "inputs", {{}, [](InstallProgress progress) {
            if (progress.phase == InstallPhase::verifying)
                std::_Exit(42);
        }});
        throw std::runtime_error("Interruption missed the staging boundary.");
    }

    if (role == "registry-reader") {
        require(await_marker("first-staged") && await_marker("second-waiting"), "Writers did not reach the contention gates.");
        require(!fs::exists("second-staged"), "Both writers entered the same revision lock.");
        require_error(ModelErrorCode::cache_miss, [&] { (void)resolve_model(first, storage); });
        require_error(ModelErrorCode::cache_miss, [&] { (void)resolve_model(second, storage); });
        write("first-checked", "");

        require(await_marker("first-ready") && await_marker("second-staged"), "Both publication gates were not reached.");
        const auto published = acquire_model(first, storage, {.offline = true});
        require(published.source == ModelSource::registry && published.files.size() == 1,
                "The first sibling was not available while the second was staged.");
        require_error(ModelErrorCode::cache_miss, [&] { (void)resolve_model(second, storage); });
        const ModelManifest combined{single.repository, pinned, {weights, tiny}, fixture_notice};
        require_error(ModelErrorCode::cache_miss, [&] { (void)resolve_model(combined, storage); });
        write("second-checked", "");

        require(await_marker("second-ready"), "Second writer did not settle.");
        require(resolve_model(first, storage).files == published.files &&
                acquire_model(second, storage, {.offline = true}).files.size() == 1,
                "Both siblings were not available after the writers settled.");
        require_error(ModelErrorCode::cache_miss, [&] { (void)resolve_model(combined, storage); });
        std::size_t interrupted = 0;
        for (const auto& entry : fs::directory_iterator(snapshots)) {
            if (entry.path().filename().u8string().starts_with(u8".planb-partial-")) {
                require(fs::file_size(entry.path() / first.files.front().name) == first.files.front().bytes,
                        "Process interruption did not leave the intended staged payload.");
                ++interrupted;
            }
        }
        require(interrupted == 1, "Expected exactly one inert interrupted stage and no live writers.");
        std::cout << "Both contention gates reached and released; both writers settled. "
                     "Interrupted stage remained inert; siblings resolved offline.\n";
        return;
    }

    require(role == "registry-first" || role == "registry-second", "Unknown registry worker role.");
    const bool is_first = role == "registry-first";
    if (!is_first)
        require(await_marker("first-staged"), "First writer never held the revision lock.");
    const auto& selected = is_first ? first : second;
    const std::string prefix = is_first ? "first" : "second";
    std::stop_source stop;
    const auto result = import_model(selected, storage, "inputs", {stop.get_token(), [&](InstallProgress progress) {
        try {
            if (!is_first && progress.phase == InstallPhase::waiting)
                write("second-waiting", "");
            if (progress.phase == InstallPhase::verifying) {
                write(prefix + "-staged", "");
                if (!await_marker(prefix + "-checked"))
                    stop.request_stop();
            }
        } catch (...) {
            stop.request_stop();
        }
    }});
    require(result.source == ModelSource::registry && result.files.size() == 1, "Worker did not publish its selection.");
    write(prefix + "-ready", "");
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 3 && std::string_view(argv[1]).starts_with("registry-")) {
            try {
                process_registry(argv[1], std::string_view(argv[2]) == "tiny-first");
            } catch (...) {
                write("abort", "");
                throw;
            }
            return 0;
        }
        require(argc == 2, "Provide one model test case.");
        const std::string_view mode = argv[1];
        if (mode == "locations")
            locations();
        else if (mode == "resolution")
            resolution();
        else if (mode == "legacy-exports")
            legacy_exports();
        else if (mode == "import")
            local_import();
        else if (mode == "siblings") {
            sibling_import(false);
            sibling_import(true);
        }
        else
            throw std::runtime_error("Unknown model test case.");
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
