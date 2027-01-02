# Copyright (C) 2026-2027 Denis Roio, Plan B foundation
# SPDX-License-Identifier: GPL-3.0-or-later

from hashlib import file_digest
from pathlib import Path, PurePosixPath
import re
import stat
import zipfile

from .inputs import LLAMA, ORT, SENTENCEPIECE, WHISPER, WHISPER_JSON


PROFILES = ('windows-x64', 'linux-native-x64', 'linux-musl-x64')
CANDIDATE_PROFILES = (*PROFILES, 'macos-arm64', 'macos-x86_64')
PROVIDER_PROFILES = ('windows-x64', 'linux-native-x64')
SDK = 'planb-ai-sdk'
SHARE = f'share/{SDK}'
PUBLIC_HEADERS = {f'include/planb/{name}' for name in
                  ('commands.h', 'llm.h', 'llm.hpp', 'models.hpp', 'whisper.hpp')}
DETAIL_HEADERS = {f'include/planb/detail/{name}' for name in ('llm_internal.hpp', 'models_internal.hpp')}
PACKAGE_FILES = {f'lib/cmake/PlanBAI/{name}.cmake' for name in
                 ('PlanBAIConfig', 'PlanBAIConfigVersion', 'PlanBAITargets', 'PlanBAITargets-release')}
WEIGHT_SUFFIXES = {'.bin', '.ggml', '.gguf', '.model', '.onnx', '.pt', '.pth', '.safetensors', '.tflite'}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_manifest(archive):
    manifest = archive.read('manifest.lock').decode().replace('\r\n', '\n')
    header, separator, body = manifest.partition('\n[files]\n')
    require(separator, 'Missing manifest file inventory')
    fields = dict(line.split('=', 1) for line in header.splitlines() if line)
    checksums = {}
    for line in body.splitlines():
        digest, name = line.split('  ', 1)
        require(re.fullmatch(r'[0-9a-f]{64}', digest) and name not in checksums,
                f'Invalid or repeated package checksum: {name}')
        checksums[name] = digest
    return fields, checksums


def verify_package(path, version, profile, providers, *, candidate=False):
    require(profile in CANDIDATE_PROFILES and path.name == f'{SDK}-{profile}.zip',
            f'Invalid package name: {path.name}')
    require(not providers or profile in PROVIDER_PROFILES, 'No pinned ONNX runtime for this profile')
    with zipfile.ZipFile(path) as archive:
        names = set()
        canonical_names = set()
        for item in archive.infolist():
            entry = PurePosixPath(item.filename)
            mode = item.external_attr >> 16
            require(not entry.is_absolute() and '..' not in entry.parts and '\\' not in item.filename and
                    ':' not in item.filename and not stat.S_ISLNK(mode) and
                    str(entry) == item.filename.rstrip('/'), f'Unsafe ZIP entry: {item.filename}')
            canonical = str(entry).casefold()
            require(canonical not in canonical_names, f'Repeated ZIP entry: {item.filename}')
            canonical_names.add(canonical)
            if not item.is_dir():
                require(entry.suffix.lower() not in WEIGHT_SUFFIXES, f'Bundled model weights: {entry}')
                names.add(item.filename)

        fields, inventory = read_manifest(archive)
        expected = {'manifest-schema':'1', 'package':SDK, 'package-version':version, 'profile':profile,
                    'ai-abi':'1', 'model-distribution':'external', 'configuration':'Release'}
        require(all(fields.get(key) == value for key, value in expected.items()), 'Wrong archive identity or version')
        require(names == {'manifest.lock', *inventory}, 'Archive and runtime manifest inventories differ')
        for name, digest in inventory.items():
            with archive.open(name) as stream:
                require(file_digest(stream, 'sha256').hexdigest() == digest, f'Package digest mismatch: {name}')

        windows = profile == 'windows-x64'
        macos = profile.startswith('macos-')
        musl = profile == 'linux-musl-x64'
        libraries = {f'lib/{name}.lib' if windows else f'lib/lib{name}.a'
                     for name in (SDK, 'planb-models', 'planb-model-http', 'planb-whisper')}
        openvino = profile in PROVIDER_PROFILES
        if openvino:
            libraries.add('lib/planb-openvino.lib' if windows else 'lib/libplanb-openvino.a')
        required = {f'{SHARE}/LICENSE', f'{SHARE}/NOTICE', f'{SHARE}/provenance.md', f'{SHARE}/curl/LICENSE',
                    f'{SHARE}/whisper.md',
                    *PUBLIC_HEADERS, *DETAIL_HEADERS, *PACKAGE_FILES}
        whisper_mode = fields.get('whisper-cpp-mode', 'off')
        whisper_gpu = fields.get('whisper-cpp-gpu', 'none')
        gpu_options = ('none', 'metal') if macos else ('none', 'vulkan')
        require(whisper_mode in ('off', 'shared', 'static') and
                whisper_gpu in (('none',) if whisper_mode != 'shared' else gpu_options) and
                (whisper_mode == 'off' or (whisper_mode == 'static') == musl),
                'Wrong whisper.cpp build profile')
        whisper_runtime = set()
        if whisper_mode != 'off':
            require(fields.get('whisper-cpp-archive-sha256') == WHISPER[2], 'Wrong whisper.cpp source pin')
            required.add(f'{SHARE}/whisper.cpp/LICENSE')
            if whisper_mode == 'static':
                libraries.update(f'lib/libplanb-speech-{dep}.a' for dep in ('whisper', 'ggml', 'ggml-base', 'ggml-cpu'))
                libraries.add('lib/libplanb-whisper-cpp-private.a')
            elif windows:
                libraries.add('lib/planb-whisper-cpp-private.lib')
                whisper_runtime.add('bin/planb-whisper-cpp-private.dll')
            elif macos:
                whisper_runtime.add('lib/libplanb-whisper-cpp-private.dylib')
            else:
                whisper_runtime.add('lib/libplanb-whisper-cpp-private.so')
        genai = fields.get('whisper-genai', 'OFF')
        require(genai in ('OFF', 'ON') and (genai == 'OFF' or openvino), 'Wrong Whisper GenAI build profile')
        if genai == 'ON':
            require(fields.get('whisper-json-archive-sha256') == WHISPER_JSON[2],
                    'Wrong Whisper JSON source pin')
            required.add(f'{SHARE}/nlohmann-json/LICENSE')
        required.update(whisper_runtime)
        require(required.union(libraries) <= names, 'Missing SDK library, CMake files, headers or notices')
        require(fields.get('curl-version') == '8.24.0' and
                fields.get('curl-archive-sha256') == 'fc2186817a3966cc99567da5d7284bcd5ed0538d654a634f666ebeeeebe4b174',
                'Wrong model transport source pin')
        forbidden = ('ffssw', 'planbsearch', 'planb-search', 'recoll')
        require(not any(term in name.lower() for term in forbidden for name in names), 'Search dependency in AI package')
        provider_headers = {'include/planb/onnx.hpp'} if providers else set()
        if openvino:
            provider_headers.add('include/planb/openvino.hpp')
        require({name for name in names if name.startswith('include/')} ==
                PUBLIC_HEADERS | DETAIL_HEADERS | provider_headers, 'Unexpected SDK header')
        license_bytes = (Path(__file__).resolve().parents[1] / 'LICENSE').read_bytes().replace(b'\r\n', b'\n')
        require(archive.read(f'{SHARE}/LICENSE').replace(b'\r\n', b'\n') == license_bytes, 'Wrong SDK license')
        if providers:
            prefix = 'bin' if windows else f'lib/{SDK}'
            runtime = 'onnxruntime.dll' if windows else 'libonnxruntime.so'
            shared = 'onnxruntime_providers_shared.dll' if windows else 'libonnxruntime_providers_shared.so'
            require(fields.get('ort-runtime') == f'{prefix}/{runtime}' and
                    fields.get('ort-shared-runtime') == f'{prefix}/{shared}', 'Wrong ONNX Runtime paths')
            for key, name in (('ort-runtime',runtime), ('ort-shared-runtime',shared)):
                require(fields.get(f'{key}-sha256') == inventory.get(f'{prefix}/{name}') and
                        f'{prefix}/{name}' in inventory, f'Wrong ONNX Runtime digest for {name}')
            require(fields.get('ort-runtime-version') == '1.32.0' and
                    fields.get('ort-archive-sha256') == ORT[2] and
                    fields.get('sentencepiece-archive-sha256') == SENTENCEPIECE[2] and
                    fields.get('llama-archive-sha256') == LLAMA[2] and
                    fields.get('openvino-headers') == ('2026.5.1' if windows else 'off'), 'Wrong provider input pins')
            notices = {'onnxruntime/LICENSE', 'onnxruntime/ThirdPartyNotices.txt', 'llama.cpp/LICENSE',
                       'sentencepiece/LICENSE', *(f'sentencepiece/{name}/LICENSE' for name in
                            ('absl', 'darts_clone', 'esaxx', 'protobuf-lite'))}
            require({f'{SHARE}/{notice}' for notice in notices} <= names, 'Missing provider notices')
            dependencies = ('planb-onnx', 'planb-llama', 'planb-ggml', 'planb-ggml-base', 'planb-ggml-cpu',
                            f'{SDK}-tokenizer')
            provider_libraries = {f'lib/{dep}.lib' if windows else f'lib/lib{dep}.a' for dep in dependencies}
            require(provider_libraries <= names,
                    'Incomplete static provider link dependencies')
            required.update(provider_libraries, {f'{SHARE}/{notice}' for notice in notices},
                            {fields['ort-runtime'], fields['ort-shared-runtime']})
        else:
            require(not fields.get('ort-runtime') and not fields.get('llama-archive-sha256') and
                    {name for name in names if PurePosixPath(name).suffix in {'.so', '.dll', '.dylib'}}
                    == whisper_runtime,
                    'Unexpected runtime in the model-free profile')
        if candidate:
            components = ['Models']
            if providers:
                components.append('ONNX')
            if openvino:
                components.append('OpenVINO')
            components.extend(['Whisper', 'LLM'])
            expected_gpu = 'metal' if macos else 'vulkan' if windows else 'none'
            require(fields.get('components') == ','.join(components) and
                    fields.get('onnx-whisper') == ('ON' if providers else 'OFF') and
                    whisper_mode == ('static' if musl else 'shared') and whisper_gpu == expected_gpu and
                    set(filter(None, [fields.get('whisper-cpp-runtime')])) == whisper_runtime and
                    genai == ('ON' if windows else 'OFF'), 'Incomplete speech package for this profile')
            if windows:
                require(tuple(fields.get(key) for key in
                              ('genai-runtime-version', 'genai-sdk-version', 'genai-tbb-version')) ==
                        ('2026.5.1', '2026.5.1.0', '2021.13.3'), 'Wrong external Windows speech dependencies')
            if macos:
                require(fields.get('macos-deployment-target') == '15.0', 'Wrong macOS deployment target')
            required.update({f'{SHARE}/{name}.md' for name in ('model-storage', 'command-filters', 'cpu-inference')},
                            provider_headers)
            require(names == {'manifest.lock', *required, *libraries}, 'Unexpected SDK payload')
    return fields
