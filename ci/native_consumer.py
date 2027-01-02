# Copyright (C) 2026-2027 Denis Roio, Plan B foundation
# SPDX-License-Identifier: GPL-3.0-or-later

"""Check extracted SDK clients and their native dependency closure."""

import os
from pathlib import Path
import re
import shutil
import subprocess
import xml.etree.ElementTree as ET

from .package import PROVIDER_PROFILES, require


def executable(name):
    path = shutil.which(name)
    if not path:
        raise ValueError(f'The native consumer needs {name}')
    return Path(path).absolute()


def isolated_native_tools(root, genai):
    tools = {name: executable(name) for name in ('cmake', 'ctest', 'ninja')}
    windows = os.name == 'nt'
    # Windows normalizes environment keys in os.environ. Retain that
    # convention in the plain dictionary passed to native subprocesses.
    env = {name.upper(): value for name, value in os.environ.items()} if windows else os.environ.copy()
    for name in ('CMAKE_PREFIX_PATH', 'PlanBAI_DIR', 'VULKAN_SDK', 'LD_LIBRARY_PATH', 'LD_PRELOAD',
                 'DYLD_LIBRARY_PATH', 'DYLD_FALLBACK_LIBRARY_PATH', 'DYLD_INSERT_LIBRARIES',
                 'DYLD_FRAMEWORK_PATH', 'DYLD_FALLBACK_FRAMEWORK_PATH'):
        env.pop(name.upper() if windows else name, None)
    if windows:
        path = [str(executable(name).parent) for name in ('cl', 'link', 'lib', 'rc', 'mt', 'cvtres')]
        path.append(str(Path(env['SYSTEMROOT']) / 'System32'))
        if genai:
            path.extend([str(genai / 'runtime/bin/intel64/Release'), str(genai / 'runtime/3rdparty/tbb/bin')])
    else:
        # Compilers and OS tools can share /usr/bin with Python. Expose only
        # the native commands needed by clean CMake and compiler subprocesses.
        commands = root / 'native-bin'
        commands.mkdir()
        names = ('as', 'ld', 'ar', 'ranlib', 'nm', 'strip', 'cc', 'c++', 'sh', 'xcrun', 'xcode-select',
                 'sw_vers', 'uname', 'sysctl', 'codesign', 'install_name_tool', 'otool', 'lipo')
        for name in set(names) | {env.get('CC', 'cc'), env.get('CXX', 'c++')}:
            command = Path(name)
            if not command.is_absolute() and shutil.which(name):
                (commands / name).symlink_to(executable(name))
        path = [str(commands)]
    env['PATH'] = os.pathsep.join(dict.fromkeys(path))
    for name in ('python', 'python3', 'pythonw', 'py', 'pypy', 'pypy3'):
        require(not shutil.which(name, path=env['PATH']), f'Unexpected {name} on the native consumer PATH')
    print('Python-free PATH verified for native consumer tools', flush=True)
    flags = [f'-DCMAKE_MAKE_PROGRAM={tools["ninja"]}', '-DCMAKE_FIND_USE_PACKAGE_REGISTRY=OFF',
             '-DCMAKE_FIND_USE_SYSTEM_PACKAGE_REGISTRY=OFF']
    # CMake may record the compiler path in its cache. A temporary symlink
    # remains available for the entire clean configure, build and test.
    return tools, env, flags


def verify_relocated(prefix, source, work, genai):
    paths = {'source': source, 'build': work}
    if genai:
        paths['external GenAI SDK'] = genai
    windows = os.name == 'nt'
    encodings = ('utf-8', 'utf-16le') if windows else ('utf-8',)
    forbidden = [(kind, encoding, value.encode(encoding))
                 for kind, path in paths.items() for value in {path.as_posix(), str(path)}
                 for encoding in encodings]
    width = max(len(value) for _, _, value in forbidden)
    for path in prefix.rglob('*'):
        if not path.is_file():
            continue
        with path.open('rb') as stream:
            tail = b''
            while block := stream.read(1024 * 1024):
                data = tail + (block.lower() if windows else block)
                for kind, encoding, value in forbidden:
                    require((value.lower() if windows else value) not in data,
                            f'{path.relative_to(prefix)} contains a producer path ({kind}, {encoding})')
                tail = data[-width:]


def verify_inventory(profile, report):
    names = {
        'ai.installed-resolver', 'ai.installed-legacy-export', 'ai.installed-import', 'ai.installed-siblings',
        'ai.installed-legacy-ai', 'ai.installed-llm', 'ai.installed-detail', 'ai.installed-c',
        'ai.installed-command-fallback', 'ai.installed-whisper', 'ai.installed-whisper-linkage',
        'ai.installed-whisper-native',
    }
    if profile in PROVIDER_PROFILES:
        names.update({'ai.distribution-openvino-selection', 'ai.distribution-missing-model',
                      'ai.distribution-onnx-external', 'ai.distribution-onnx-tensors'})
    if profile == 'windows-x64':
        names.add('ai.installed-speech-origins')
    cases = ET.parse(report).findall('.//testcase')
    require(len(cases) == len(names) and {case.attrib.get('name') for case in cases} == names and
            all(case.get('status') == 'run' and not any(child.tag in ('failure', 'error', 'skipped')
                                                        for child in case) for case in cases),
            'Unexpected installed consumer inventory or unsuccessful test')


def pe_imports(output):
    direct, delayed = set(), set()
    imports = None
    for line in output.splitlines():
        value = line.strip().lower()
        if value == 'image has the following dependencies:':
            imports = direct
        elif value == 'image has the following delay load dependencies:':
            imports = delayed
        elif value == 'summary':
            break
        elif imports is not None and re.fullmatch(r'[^\s]+\.dll', value):
            imports.add(value)
    return direct, delayed


def pe_named_exports(output):
    symbols = re.findall(r'^[ \t]*\d+[ \t]+[0-9A-Fa-f]+[ \t]+[0-9A-Fa-f]+[ \t]+(\S+)', output, re.M)
    function_count = re.search(r'^\s*(\d+) number of functions\s*$', output, re.M)
    require(function_count and int(function_count.group(1)) == len(symbols),
            'DUMPBIN reported unnamed or unrecognized exports')
    return symbols


def check_native_links(profile, prefix, build, metadata, report, work, native_env):
    verify_inventory(profile, report)
    windows = profile == 'windows-x64'
    macos = profile.startswith('macos-')
    musl = profile == 'linux-musl-x64'
    suffix = '.exe' if windows else ''
    isolated = ('installed_models', 'installed_llm_c', 'installed_commands', 'installed_detail',
                'legacy/installed_legacy_ai', 'legacy/installed_llm')
    speech = ('installed_whisper_native', 'installed_whisper_linkage',
              *(('installed_speech_origins',) if windows else ()))
    extensions = ('openvino_distribution', 'onnx_distribution', 'cpu_distribution') if not (macos or musl) else ()
    clients = (*isolated, *speech, 'installed_whisper', *extensions)
    with (work / 'native-links.log').open('w', encoding='utf-8') as log:
        def inspect(*args, env=None):
            print('+', *args, file=log, flush=True)
            result = subprocess.run(args, cwd=build, env=env, text=True, errors='replace',
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            print(result.stdout, file=log, flush=True)
            result.check_returncode()
            return result.stdout

        def binary_info(path):
            if windows:
                require(re.search(r'(?im)^\s+8664 machine \(x64\)', inspect('dumpbin', '/HEADERS', path)),
                        f'{path.name} is not x64 PE')
                return inspect('dumpbin', '/DEPENDENTS', path).splitlines()
            if macos:
                require(inspect('lipo', '-archs', path).strip() == profile.removeprefix('macos-'),
                        f'{path.name} does not match the candidate architecture')
                return inspect('otool', '-L', path).splitlines()[1:]
            elf = inspect('readelf', '-hW', '-lW', '-dW', path)
            require('Advanced Micro Devices X86-64' in elf, f'{path.name} is not x86-64 ELF')
            if musl:
                require(not re.search(r'\b(INTERP|DYNAMIC|NEEDED)\b', elf), f'{path.name} is dynamically linked')
            return [line for line in elf.splitlines() if '(NEEDED)' in line]

        runtime = metadata.get('whisper-cpp-runtime')
        for client in clients:
            binary = build / f'{client}{suffix}'
            binary_dependencies = '\n'.join(binary_info(binary))
            if windows:
                direct, delayed = pe_imports(binary_dependencies)
                require(direct, f'{client} has no recognized direct PE dependencies')
                dependencies = '\n'.join(direct | delayed)
            else:
                dependencies = binary_dependencies.lower()
            if client in isolated:
                require(not re.search(r'openvino|planb-whisper|onnxruntime|tbb|vulkan|metal.framework',
                                      dependencies), f'{client} imported an inference runtime')
            elif client in speech and runtime:
                require(Path(runtime).name.lower() in dependencies, f'{client} did not link the speech bridge')
                if windows:
                    require({Path(runtime).name.lower(), 'openvino_genai.dll', 'openvino.dll'} <= direct,
                            f'{client} did not directly import the native speech DLLs')
                elif not macos:
                    linked = inspect(executable('ldd'), binary, env=native_env)
                    require(str(prefix / runtime) in linked and 'not found' not in linked,
                            f'{client} did not resolve the relocated native speech bridge')

        for field in ('ort-runtime', 'ort-shared-runtime'):
            if metadata.get(field):
                binary_info(prefix / metadata[field])
        if runtime:
            bridge = prefix / runtime
            dependencies = '\n'.join(binary_info(bridge))
            if windows:
                exports = inspect('dumpbin', '/EXPORTS', bridge)
                symbols = pe_named_exports(exports)
                direct, delayed = pe_imports(dependencies)
                require(direct and 'vulkan-1.dll' in delayed and 'vulkan-1.dll' not in direct,
                        'The Windows speech bridge must delay Vulkan loader imports')
            elif macos:
                symbols = inspect('nm', '-gUj', bridge).splitlines()
                install_name = inspect('otool', '-D', bridge).splitlines()
                require(install_name[1:] == [f'@rpath/{bridge.name}'], 'Wrong speech dylib install name')
                require(all(dependency.lstrip().startswith(('/System/Library/', '/usr/lib/', '@rpath/'))
                            for dependency in dependencies.splitlines()), 'Unexpected non-system speech dylib dependency')
                for client in speech:
                    origin = inspect(build / client, 'OFF', 'ON', 'ON', 'OFF', 'OFF',
                                     env={**native_env, 'DYLD_PRINT_LIBRARIES': '1'})
                    require(str(bridge) in origin, f'{client}: dyld did not load the relocated bridge')
            else:
                symbols = inspect('nm', '-D', '--defined-only', '--format=posix', bridge).splitlines()
            require(len(symbols) == 1 and 'make_whisper_cpp' in symbols[0],
                    'The speech bridge must export only its adapter factory')
