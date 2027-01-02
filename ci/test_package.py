# Copyright (C) 2026-2027 Denis Roio, Plan B foundation
# SPDX-License-Identifier: GPL-3.0-or-later

from hashlib import sha256
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import zipfile

from ci.inputs import LLAMA, WHISPER
from ci.native_consumer import isolated_native_tools, pe_imports, pe_named_exports, verify_relocated
from ci.package import CANDIDATE_PROFILES, DETAIL_HEADERS, PACKAGE_FILES, PUBLIC_HEADERS, SDK, SHARE, verify_package
from ci.release import next_version, prepare_payload, write_dependency_table


class NativeConsumerEnvironment(unittest.TestCase):
    def test_windows_normalizes_and_sanitizes_environment_keys(self):
        windows = SimpleNamespace(name='nt', pathsep=';', environ={
            'SYSTEMROOT': 'C:/Windows', 'Path': 'C:/Python', 'PLANBAI_DIR': 'D:/wrong-sdk',
            'Cmake_Prefix_Path': 'D:/producer', 'Vulkan_Sdk': 'D:/build-tools',
            'PathExt': '.EXE;.CMD', 'Include': 'D:/compiler/include',
        })
        genai = Path('D:/genai')
        with patch('ci.native_consumer.os', windows), \
                patch('ci.native_consumer.executable', side_effect=lambda name: Path('D:/native') / name), \
                patch('ci.native_consumer.shutil.which', return_value=None):
            _, env, _ = isolated_native_tools(Path('D:/client'), genai)
        self.assertEqual(env, {
            'SYSTEMROOT': 'C:/Windows', 'PATHEXT': '.EXE;.CMD', 'INCLUDE': 'D:/compiler/include',
            'PATH': ';'.join(str(path) for path in (Path('D:/native'), Path('C:/Windows/System32'),
                                                   genai / 'runtime/bin/intel64/Release',
                                                   genai / 'runtime/3rdparty/tbb/bin')),
        })

    def test_windows_path_scan_reports_category_without_exposing_path(self):
        windows = SimpleNamespace(name='nt')
        with tempfile.TemporaryDirectory() as work:
            prefix = Path(work)
            producer = Path('D:/Producer/Build')
            encoded_path = str(producer).lower().encode('utf-16le')
            library = prefix / 'planb-whisper-cpp-private.dll'
            library.write_bytes(b'\0' * (1024 * 1024 - 3) + encoded_path)
            with patch('ci.native_consumer.os', windows), self.assertRaisesRegex(
                    ValueError, r'^planb-whisper-cpp-private\.dll contains a producer path \(build, utf-16le\)$'):
                verify_relocated(prefix, Path('D:/Repository'), producer, None)


class PEDependencyAudit(unittest.TestCase):
    def test_imports_keep_direct_and_delay_loaded_dlls_separate(self):
        output = ('Dump of file D:\\build\\planb-whisper-cpp-private.dll\r\n\r\n'
                  '  Image has the following dependencies:\r\n\r\n'
                  '    KERNEL32.dll\r\n\r\n'
                  '  Image has the following delay load dependencies:\r\n\r\n'
                  '    Vulkan-1.DLL\r\n\r\n  Summary\r\n')
        self.assertEqual(pe_imports(output), ({'kernel32.dll'}, {'vulkan-1.dll'}))

    def test_exports_include_decorated_factory_and_reject_unrecognized_entries(self):
        output = ('           1 number of functions\r\n'
                  '           1 number of names\r\n\r\n'
                  '    ordinal hint RVA      name\r\n\r\n'
                  '          1    0 00009550 ?make_whisper_cpp@detail@whisper@planb@@\r\n')
        self.assertEqual(pe_named_exports(output), ['?make_whisper_cpp@detail@whisper@planb@@'])
        with self.assertRaisesRegex(ValueError, 'unnamed or unrecognized'):
            pe_named_exports(output.replace('1 number of functions', '2 number of functions'))


class ReleaseVersion(unittest.TestCase):
    def test_bootstrap(self):
        self.assertEqual(next_version(None, ['docs: initial documentation']), '0.1.0')

    def test_no_bump(self):
        self.assertEqual(next_version('v0.1.0', []), '')
        self.assertEqual(next_version('v0.1.0', ['docs: update README', 'ci: update runner']), '')

    def test_conventional_bumps(self):
        self.assertEqual(next_version('v1.2.3', ['fix(ai): retain cache']), '1.2.4')
        self.assertEqual(next_version('v1.2.3', ['feat: add target', 'perf: reduce allocation']), '1.3.0')
        self.assertEqual(next_version('v1.2.3', ['feat(ai)!: change the target']), '2.0.0')
        self.assertEqual(next_version('v1.2.3', ['refactor: new target\n\nBREAKING CHANGE: drop old target']), '2.0.0')

    def test_dependency_table_binds_hosted_identity_and_bytes(self):
        profile = 'linux-musl-x64'
        revision = 'a' * 40
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            archive = root / f'{SDK}-{profile}.zip'
            with zipfile.ZipFile(archive, 'w') as package:
                package.writestr('manifest.lock', b'synthetic manifest')
            evidence = root / f'sdk-candidate-evidence-{profile}-2'
            evidence.mkdir()
            (evidence / 'manifest.lock').write_bytes(b'synthetic manifest')
            (evidence / 'package-consumer.xml').write_bytes(b'synthetic JUnit')
            (evidence / 'archive-artifact.txt').write_text('123\n')
            record = {'source-revision': revision, 'profile': profile, 'run': '456', 'attempt': '2',
                      'archive': archive.name, 'archive-size': archive.stat().st_size,
                      'archive-sha256': sha256(archive.read_bytes()).hexdigest(),
                      'manifest-sha256': sha256(b'synthetic manifest').hexdigest(),
                      'consumer-junit-sha256': sha256(b'synthetic JUnit').hexdigest()}
            (evidence / 'candidate.json').write_text(json.dumps(record))
            table = root / 'pins.json'
            manifests = {profile: {'components': 'Models,Whisper,LLM', 'whisper-cpp-mode': 'static',
                                   'whisper-cpp-gpu': 'none', 'onnx-whisper': 'OFF', 'whisper-genai': 'OFF'}}
            identity = dict(repository='LuganoPlanB/ai-sdk', version='0.3.0', revision=revision, run='456', attempt='2')
            write_dependency_table(table, root, root, manifests, **identity)
            pin = json.loads(table.read_text())['profiles'][0]
            self.assertEqual(pin['sha256'], record['archive-sha256'])
            self.assertEqual(pin['artifact-id'], '123')
            (evidence / 'package-consumer.xml').write_bytes(b'changed JUnit')
            with self.assertRaisesRegex(ValueError, 'Hosted evidence does not match'):
                write_dependency_table(table, root, root, manifests, **identity)


class PackageValidation(unittest.TestCase):
    profile = 'linux-musl-x64'

    def write_fixture(self, directory, *, missing=None, weights=False, mismatch=False, unsafepath=False,
                      newline='\n', inventory_marker='[files]', invalid_checksum=False,
                      static_speech=False, unexpected_file=None):
        license_file = Path(__file__).resolve().parents[1] / 'LICENSE'
        payload = {name: b'fixture' for name in (*PACKAGE_FILES, *PUBLIC_HEADERS, *DETAIL_HEADERS,
                   f'lib/lib{SDK}.a', 'lib/libplanb-models.a', 'lib/libplanb-model-http.a',
                   'lib/libplanb-whisper.a', f'{SHARE}/whisper.md',
                   f'{SHARE}/NOTICE', f'{SHARE}/provenance.md', f'{SHARE}/curl/LICENSE')}
        payload[f'{SHARE}/LICENSE'] = license_file.read_bytes()
        speech = ''
        if static_speech:
            payload.update({f'lib/libplanb-speech-{dep}.a': b'fixture'
                            for dep in ('whisper', 'ggml', 'ggml-base', 'ggml-cpu')})
            payload['lib/libplanb-whisper-cpp-private.a'] = b'fixture'
            payload[f'{SHARE}/whisper.cpp/LICENSE'] = b'fixture notice'
            payload.update({f'{SHARE}/{name}.md': b'fixture documentation'
                            for name in ('model-storage', 'command-filters', 'cpu-inference')})
            speech = ('components=Models,Whisper,LLM\nonnx-whisper=OFF\nwhisper-genai=OFF\n'
                      f'whisper-cpp-mode=static\nwhisper-cpp-archive-sha256={WHISPER[2]}\n')
        if unexpected_file:
            payload[unexpected_file] = b'unexpected'
        if missing:
            del payload[missing]
        if weights:
            payload['share/fixture.onnx'] = b'fixture weight name'
        if unsafepath:
            payload['../unexpected'] = b'fixture path'
        inventory = ''.join(f'{sha256(data).hexdigest()}  {name}\n' for name, data in payload.items())
        if invalid_checksum:
            inventory = 'z' + inventory[1:]
        if mismatch:
            payload[f'lib/lib{SDK}.a'] = b'mismatched fixture'
        payload['manifest.lock'] = (
            f'manifest-schema=1\npackage={SDK}\npackage-version=0.1.0\nprofile={self.profile}\n'
            'curl-version=8.24.0\n'
            'curl-archive-sha256=fc2186817a3966cc99567da5d7284bcd5ed0538d654a634f666ebeeeebe4b174\n'
            f'ai-abi=1\nmodel-distribution=external\nconfiguration=Release\n{speech}\n{inventory_marker}\n{inventory}'
        ).replace('\n', newline)
        path = Path(directory) / f'{SDK}-{self.profile}.zip'
        with zipfile.ZipFile(path, 'w') as archive:
            for name, data in payload.items():
                archive.writestr(name, data)
        return path

    def test_versioned_package(self):
        with tempfile.TemporaryDirectory() as work:
            for newline in ('\n', '\r\n'):
                with self.subTest(newline=newline):
                    path = self.write_fixture(work, newline=newline)
                    self.assertEqual(verify_package(path, '0.1.0', self.profile, False)['profile'], self.profile)
                    with self.assertRaisesRegex(ValueError, 'identity or version'):
                        verify_package(path, '0.2.0', self.profile, False)

    def test_reject_malformed_inventory(self):
        with tempfile.TemporaryDirectory() as work:
            for newline in ('\n', '\r\n'):
                with self.subTest(newline=newline, problem='missing marker'):
                    path = self.write_fixture(work, newline=newline, inventory_marker='[invalid]')
                    with self.assertRaisesRegex(ValueError, 'Missing manifest file inventory'):
                        verify_package(path, '0.1.0', self.profile, False)
                with self.subTest(newline=newline, problem='invalid digest'):
                    path = self.write_fixture(work, newline=newline, invalid_checksum=True)
                    with self.assertRaisesRegex(ValueError, 'Invalid or repeated package checksum'):
                        verify_package(path, '0.1.0', self.profile, False)

    def test_reject_weight_digest_and_path_mismatches(self):
        cases = [('weights', 'Bundled model weights'), ('mismatch', 'Package digest mismatch'),
                 ('unsafepath', 'Unsafe ZIP entry')]
        with tempfile.TemporaryDirectory() as work:
            for newline in ('\n', '\r\n'):
                for flag, message in cases:
                    with self.subTest(newline=newline, flag=flag), self.assertRaisesRegex(ValueError, message):
                        path = self.write_fixture(work, newline=newline, **{flag: True})
                        verify_package(path, '0.1.0', self.profile, False)

    def test_both_detail_headers_required(self):
        with tempfile.TemporaryDirectory() as work:
            for name in ('llm_internal.hpp', 'models_internal.hpp'):
                with self.subTest(header=name):
                    path = self.write_fixture(work, missing=f'include/planb/detail/{name}')
                    with self.assertRaisesRegex(ValueError, 'Missing SDK'):
                        verify_package(path, '0.1.0', self.profile, False)

    def test_models_library_required(self):
        with tempfile.TemporaryDirectory() as work:
            for name in ('lib/libplanb-models.a', 'lib/libplanb-model-http.a', f'{SHARE}/curl/LICENSE'):
                with self.subTest(path=name), self.assertRaisesRegex(ValueError, 'Missing SDK library'):
                    path = self.write_fixture(work, missing=name)
                    verify_package(path, '0.1.0', self.profile, False)

    def test_whisper_component_required(self):
        with tempfile.TemporaryDirectory() as work:
            for name in ('include/planb/whisper.hpp', 'lib/libplanb-whisper.a', f'{SHARE}/whisper.md'):
                with self.subTest(path=name), self.assertRaisesRegex(ValueError, 'Missing SDK library'):
                    path = self.write_fixture(work, missing=name)
                    verify_package(path, '0.1.0', self.profile, False)

    def test_static_speech_candidate_requires_backend_and_exact_payload(self):
        with tempfile.TemporaryDirectory() as work:
            path = self.write_fixture(work, static_speech=True)
            self.assertEqual(verify_package(path, '0.1.0', self.profile, False, candidate=True)
                             ['whisper-cpp-mode'], 'static')
            path = self.write_fixture(work)
            with self.assertRaisesRegex(ValueError, 'Incomplete speech package'):
                verify_package(path, '0.1.0', self.profile, False, candidate=True)
            path = self.write_fixture(work, static_speech=True, unexpected_file='share/.credentials')
            with self.assertRaisesRegex(ValueError, 'Unexpected SDK payload'):
                verify_package(path, '0.1.0', self.profile, False, candidate=True)

    def test_release_links_sdk_and_sentencepiece_sources(self):
        revision = 'a' * 40
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            expected = {f'{SDK}-{profile}.zip' for profile in CANDIDATE_PROFILES} | {LLAMA[0]}
            for name in expected:
                (root / name).touch()
            with patch('ci.release.verify_package', return_value={'source-revision': revision}), \
                    patch('ci.release.sha256', return_value=LLAMA[2]):
                prepare_payload(root, '0.3.0', revision)
                prepare_payload(root, '0.3.0', revision)
                (root / 'SHA256SUMS').write_text('bad checksum')
                with self.assertRaisesRegex(ValueError, 'Existing SHA256SUMS differs'):
                    prepare_payload(root, '0.3.0', revision)
                (root / 'SHA256SUMS').unlink()
                prepare_payload(root, '0.3.0', revision)
            self.assertEqual({p.name for p in root.iterdir()}, expected | {'SHA256SUMS'})
            self.assertEqual((root / 'SHA256SUMS').read_text().splitlines(),
                             [f'{LLAMA[2]}  {name}' for name in sorted(expected)])

    def test_release_requires_all_platform_and_source_assets(self):
        with tempfile.TemporaryDirectory() as work:
            self.write_fixture(work)
            with self.assertRaisesRegex(ValueError, 'missing release asset'):
                prepare_payload(Path(work), '0.1.0', '0' * 40)
