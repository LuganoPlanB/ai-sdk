# Copyright (C) 2026-2027 Denis Roio, Plan B foundation
# SPDX-License-Identifier: GPL-3.0-or-later

"""Build and test the SDK, then link consumers from its relocated ZIP."""

import argparse
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import tempfile
import zipfile

from .inputs import model_flags, provider_flags, sha256, speech_flags
from .native_consumer import check_native_links, isolated_native_tools, verify_relocated
from .package import PROVIDER_PROFILES, verify_package


SOURCE = Path(__file__).resolve().parents[1]


def run(*args, **kwargs):
    print('+', *args, flush=True)
    return subprocess.run(args, check=True, **kwargs)


def toolchain(musl):
    if not musl:
        return []
    if not all(name in os.environ for name in ('CC', 'CXX')):
        raise ValueError('Set CC and CXX to the pinned Dyne musl tools')
    compilers = [Path(os.environ[name]).resolve() for name in ('CC', 'CXX')]
    for compiler in compilers:
        target = run(compiler, '-dumpmachine', capture_output=True, text=True).stdout.strip()
        if target != 'x86_64-linux-musl':
            raise ValueError(f'Wrong compiler target: {target}')
    root = compilers[0].parents[2] / 'x86_64-linux-musl'
    crypto = root / 'lib/libcrypto.a'
    ssl = root / 'lib/libssl.a'
    if not crypto.is_file() or not ssl.is_file() or not (root / 'include/openssl/evp.h').is_file():
        raise ValueError('The pinned musl toolchain lacks its OpenSSL inputs')
    return ['-DCMAKE_SYSTEM_NAME=Linux', '-DCMAKE_SYSTEM_PROCESSOR=x86_64',
            '-DCMAKE_DISABLE_FIND_PACKAGE_PkgConfig=ON', '-DOPENSSL_USE_STATIC_LIBS=TRUE',
            f'-DOPENSSL_INCLUDE_DIR={root / "include"}', f'-DOPENSSL_CRYPTO_LIBRARY={crypto}',
            f'-DOPENSSL_SSL_LIBRARY={ssl}',
            '-DCMAKE_EXE_LINKER_FLAGS=-static']


def check_package(archive, work, profile, version, providers, common, *, candidate=False,
                  revision='', genai=None):
    metadata = verify_package(archive, version, profile, providers, candidate=candidate)
    if candidate:
        if metadata.get('source-revision') != revision:
            raise ValueError('SDK package source revision differs from the candidate')
        archive_digest = sha256(archive)
        sidecar = archive.with_suffix('.zip.sha256').read_text(encoding='ascii').split()
        if sidecar != [archive_digest, archive.name]:
            raise ValueError('SDK package checksum sidecar differs from the archive bytes')
    with tempfile.TemporaryDirectory(prefix='package-consumer-', dir=None if candidate else work) as directory:
        root = Path(directory).resolve()
        if candidate and root.is_relative_to(SOURCE):
            raise ValueError('The clean consumer must be outside the SDK source tree')
        with zipfile.ZipFile(archive) as package:
            package.extractall(root / 'original')
        relocated = root / 'relocated'
        (root / 'original').rename(relocated)
        fixtures = root / 'fixtures'
        shutil.copytree(SOURCE / 'tests/installed', fixtures / 'installed')
        shutil.copytree(SOURCE / 'tests/distribution', fixtures / 'distribution')
        for name in ('llm_c_api.c', 'models.cpp', 'query_commands.cpp', 'whisper.cpp', 'whisper_linkage.cpp'):
            shutil.copyfile(SOURCE / 'tests' / name, fixtures / name)
        build = root / 'consumer'
        options = [f'-DPLANB_PACKAGE_VERSION={version}', f'-DPLANB_TEST_PREFIX={relocated}']
        if providers:
            options.append(f'-DPLANB_TEST_AI_RUNTIME={relocated / metadata["ort-runtime"]}')
            options.append('-DPLANB_TEST_AI_ONNX_TEXT=ON')
        native_env = None
        native_tools = {name: name for name in ('cmake', 'ctest')}
        if candidate:
            paths, native_env, tool_flags = isolated_native_tools(root, genai)
            native_tools.update(paths)
            common = [flag for flag in common if '_COMPILER_LAUNCHER' not in flag]
            options.extend(['-DPLANB_TEST_CANDIDATE=ON', *tool_flags])
            if genai:
                options.extend([f'-D{package}_DIR={genai / "runtime/cmake"}'
                                for package in ('OpenVINOGenAI', 'OpenVINO')])
                options.append(f'-DTBB_DIR={genai / "runtime/3rdparty/tbb/lib/cmake/TBB"}')
                options.append(f'-DPLANB_TEST_GENAI_MODULES={genai / "runtime/bin/intel64/Release"}')
            shutil.copyfile(relocated / 'manifest.lock', work / 'manifest.lock')
            verify_relocated(relocated, SOURCE, work, genai)
        run(native_tools['cmake'], '-S', fixtures / 'installed', '-B', build, *common, *options,
            cwd=root, env=native_env)
        run(native_tools['cmake'], '--build', build, '--parallel', '3', '--verbose', cwd=root, env=native_env)
        report = work / 'package-consumer.xml'
        try:
            run(native_tools['ctest'], '--test-dir', build, '--no-tests=error', '--output-on-failure',
                '--output-junit', report, cwd=root, env=native_env)
        finally:
            last_test = build / 'Testing/Temporary/LastTest.log'
            if last_test.is_file():
                shutil.copyfile(last_test, work / 'package-consumer.log')
        if candidate:
            check_native_links(profile, relocated, build, metadata, report, work, native_env)
        elif profile == 'linux-musl-x64':
            for name in ('installed_models', 'installed_llm_c', 'installed_commands', 'installed_detail',
                         'installed_whisper', 'installed_whisper_linkage', 'legacy/installed_legacy_ai',
                         'legacy/installed_llm'):
                result = run('readelf', '-lW', build / name, capture_output=True, text=True)
                if any(segment in result.stdout.split() for segment in ('INTERP', 'DYNAMIC')):
                    raise ValueError(f'{name} has a dynamic loader or runtime dependencies')
        if candidate:
            (work / 'candidate.json').write_text(json.dumps({
                'source-revision': revision, 'profile': profile,
                'architecture': platform.machine(), 'system': platform.platform(),
                'run': os.getenv('GITHUB_RUN_ID'), 'attempt': os.getenv('GITHUB_RUN_ATTEMPT'),
                'archive': archive.name, 'archive-size': archive.stat().st_size,
                'archive-sha256': archive_digest, 'manifest-sha256': sha256(work / 'manifest.lock'),
                'consumer-junit-sha256': sha256(report),
            }, indent=2) + '\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('quick', 'release', 'nightly', 'candidate'), default='quick')
    parser.add_argument('--version', default='0.2.0')
    parser.add_argument('--work', type=Path, default=Path('build'))
    parser.add_argument('--revision', default='')
    parser.add_argument('--musl', action='store_true')
    args = parser.parse_args()
    work = args.work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    windows = os.name == 'nt'
    macos = platform.system() == 'Darwin'
    candidate = args.mode == 'candidate'
    profile = 'linux-musl-x64' if args.musl else 'windows-x64' if windows else 'linux-native-x64'
    if macos:
        if args.musl or not candidate or platform.machine() not in ('arm64', 'x86_64'):
            parser.error('macOS uses a native arm64 or x86_64 candidate build')
        profile = f'macos-{platform.machine()}'
    if args.musl and (windows or args.mode == 'quick'):
        parser.error('The static musl check uses the release profile on Linux')
    if candidate and (len(args.revision) != 40 or any(c not in '0123456789abcdef' for c in args.revision)):
        parser.error('Candidate packages need the full lowercase source revision')
    if candidate:
        head = run('git', '-C', SOURCE, 'rev-parse', 'HEAD', capture_output=True, text=True).stdout.strip()
        if args.revision != head:
            parser.error('Candidate revision must match SDK HEAD')
        if windows and not os.getenv('VULKAN_SDK'):
            parser.error('The Windows speech candidate needs the pinned Vulkan SDK build tools')
    providers = args.mode != 'quick' and profile in PROVIDER_PROFILES
    common = ['-G', 'Ninja', '-DCMAKE_BUILD_TYPE=Release', *toolchain(args.musl)]
    if not windows and shutil.which('ccache'):
        common.extend(['-DCMAKE_C_COMPILER_LAUNCHER=ccache', '-DCMAKE_CXX_COMPILER_LAUNCHER=ccache'])
    flags = [f'-DPLANB_VERSION={args.version}', f'-DPLANB_AI_SOURCE_REVISION={args.revision}',
             f'-DBUILD_TESTING={"OFF" if args.musl else "ON"}',
             f'-DPLANB_AI_STATIC_MUSL={"ON" if args.musl else "OFF"}']
    if providers:
        flags.extend(provider_flags(work / 'inputs', windows))
    else:
        flags.extend([f'-DPLANB_LLM_{name}=' for name in
                      ('ONNXRUNTIME_PACKAGE', 'SENTENCEPIECE_ARCHIVE', 'LLAMA_ARCHIVE', 'OPENVINO_HEADERS')])
    if args.mode == 'nightly' and providers:
        flags.extend(model_flags(work / 'inputs/models'))
        if not windows:
            flags.append('-DPLANB_MMARCO_REFERENCE_CPU=ON')
    else:
        flags.extend([f'-DPLANB_LLM_{name}_TEST_MODEL=' for name in ('E5_INT8', 'E5_FP32', 'MMARCO', 'BOTPSY')])
        flags.append('-UPLANB_MMARCO_REFERENCE_CPU')
    genai = None
    if candidate:
        gpu = 'vulkan' if windows else 'metal' if macos else 'none'
        native_speech, genai = speech_flags(work / 'inputs', gpu, genai=windows)
        flags.extend(native_speech)
        if macos:
            common.extend([f'-DCMAKE_OSX_ARCHITECTURES={platform.machine()}',
                           '-DCMAKE_OSX_DEPLOYMENT_TARGET=15.0', '-DOPENSSL_USE_STATIC_LIBS=TRUE'])
        remap = '/pathmap:' if windows else '-ffile-prefix-map='
        paths = ' '.join(f'"{remap}{path}={replacement}"'
                         for path, replacement in ((work, '/build'), (SOURCE, '.')))
        flags.extend([f'-DCMAKE_C_FLAGS={paths}', f'-DCMAKE_CXX_FLAGS={paths}'])
    build = work / 'sdk'
    run('cmake', '-S', SOURCE, '-B', build, *common, '-DCMAKE_INSTALL_LIBDIR=lib', *flags)
    run('cmake', '--build', build, '--parallel', '3', '--verbose')
    if not args.musl:
        run('ctest', '--test-dir', build, '--no-tests=error', '--output-on-failure',
            '--output-junit', work / 'tests.xml')
    if args.mode != 'quick':
        assets = work / 'assets'
        run('cpack', '--config', build / 'CPackConfig.cmake', '-C', 'Release', '-B', assets)
        check_package(assets / f'planb-ai-sdk-{profile}.zip', work, profile, args.version, providers, common,
                      candidate=candidate, revision=args.revision, genai=genai)


if __name__ == '__main__':
    main()
