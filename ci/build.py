# Copyright (C) 2026-2027 Denis Roio, Plan B foundation
# SPDX-License-Identifier: GPL-3.0-or-later

"""Build and test the SDK, then link consumers from its relocated ZIP."""

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import zipfile

from .inputs import model_flags, provider_flags
from .package import verify_package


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


def check_package(archive, work, profile, version, providers, common):
    metadata = verify_package(archive, version, profile, providers)
    with tempfile.TemporaryDirectory(prefix='package-consumer-', dir=work) as directory:
        root = Path(directory)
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
        run('cmake', '-S', fixtures / 'installed', '-B', build, *common, *options)
        run('cmake', '--build', build, '--parallel', '3', '--verbose')
        run('ctest', '--test-dir', build, '--no-tests=error', '--output-on-failure',
            '--output-junit', work / 'package-consumer.xml')
        if profile == 'linux-musl-x64':
            for name in ('installed_models', 'installed_llm_c', 'installed_commands', 'installed_detail',
                         'installed_whisper', 'installed_whisper_linkage', 'legacy/installed_legacy_ai',
                         'legacy/installed_llm'):
                result = run('readelf', '-lW', build / name, capture_output=True, text=True)
                if any(segment in result.stdout.split() for segment in ('INTERP', 'DYNAMIC')):
                    raise ValueError(f'{name} has a dynamic loader or runtime dependencies')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('quick', 'release', 'nightly'), default='quick')
    parser.add_argument('--version', default='0.2.0')
    parser.add_argument('--work', type=Path, default=Path('build'))
    parser.add_argument('--revision', default='')
    parser.add_argument('--musl', action='store_true')
    args = parser.parse_args()
    work = args.work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    windows = os.name == 'nt'
    profile = 'linux-musl-x64' if args.musl else 'windows-x64' if windows else 'linux-native-x64'
    if args.musl and (windows or args.mode == 'quick'):
        parser.error('The static musl check uses the release profile on Linux')
    providers = args.mode != 'quick' and not args.musl
    common = ['-G', 'Ninja', '-DCMAKE_BUILD_TYPE=Release', *toolchain(args.musl)]
    if not args.musl and not windows and shutil.which('ccache'):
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
    build = work / 'sdk'
    run('cmake', '-S', SOURCE, '-B', build, *common, '-DCMAKE_INSTALL_LIBDIR=lib', *flags)
    run('cmake', '--build', build, '--parallel', '3')
    if not args.musl:
        run('ctest', '--test-dir', build, '--no-tests=error', '--output-on-failure',
            '--output-junit', work / 'tests.xml')
    if args.mode != 'quick':
        assets = work / 'assets'
        run('cpack', '--config', build / 'CPackConfig.cmake', '-C', 'Release', '-B', assets)
        check_package(assets / f'planb-ai-sdk-{profile}.zip', work, profile, args.version, providers, common)


if __name__ == '__main__':
    main()
