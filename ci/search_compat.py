# Copyright (C) 2026-2027 Denis Roio, Plan B foundation
# SPDX-License-Identifier: GPL-3.0-or-later

"""Build a read-only Search revision twice, using one SDK ZIP per build."""

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
import xml.etree.ElementTree as ET

from .build import run
from .inputs import download, sha256
from .package import PROFILES, PROVIDER_PROFILES, require, verify_package


SEARCH_REVISION = '5f10636f7aa0ad10784f0f19e3534b16eb4da269'


def prepare_search(source, work):
    proposed = run('git', '-C', source, 'rev-parse', 'HEAD', capture_output=True, text=True).stdout.strip()
    require(proposed == SEARCH_REVISION, 'Unexpected Search checkout revision')
    snapshot = work / 'search.tar'
    with snapshot.open('wb') as stream:
        run('git', '-C', source, 'archive', '--format=tar', SEARCH_REVISION, stdout=stream)
    return snapshot


def search_pin(cmake_file, profile):
    contents = cmake_file.read_text(encoding='utf-8')
    version = re.search(r'^set\(PLANB_AI_VERSION ([0-9.]+)\)$', contents, re.M)
    pin = re.search(rf'set\(ai_profile {profile}\)\s+set\(ai_digest ([a-f0-9]{{64}})\)', contents)
    require(version and pin, 'Cannot identify the version or profile digest from pinned Search source')
    return version.group(1), pin.group(1)


def copy_input(path, target, digest):
    require(path.name == target.name and sha256(path) == digest, f'Unexpected SDK ZIP: {path.name}')
    target.parent.mkdir()
    shutil.copyfile(path, target)


def run_search(source, profile, inputs, backend, evidence):
    build = source / 'build'
    build.mkdir()
    shutil.copyfile(backend, build / 'ffssw.tar')
    env = {**os.environ, 'PLANB_AI_SDK_DIR': str(inputs), 'HF_HUB_OFFLINE': '1',
           'TRANSFORMERS_OFFLINE': '1', 'HF_TOKEN': '', 'HUGGINGFACE_HUB_TOKEN': ''}
    if shutil.which('ccache'):
        env.setdefault('CMAKE_C_COMPILER_LAUNCHER', 'ccache')
        env.setdefault('CMAKE_CXX_COMPILER_LAUNCHER', 'ccache')
    if profile == 'linux-musl-x64':
        env.update(VERSION='0.1.0', NIGHTLY='false')
        run('bash', 'ci/musl.sh', cwd=source, env=env)
        shutil.copyfile(build / 'segments.txt', evidence.with_suffix('.elf'))
        return ['static-cli-capabilities']
    run(sys.executable, '-I', 'ci/build.py', cwd=source, env=env)
    report = build / 'search/tests.xml'
    shutil.copyfile(report, evidence.with_suffix('.xml'))
    cases = ET.parse(report).findall('.//testcase')
    names = sorted(case.attrib['name'] for case in cases)
    require('sdk.command-fallback' in names and 'sdk.content-contract' in names and
            'cli.script-contract' in names and len(names) == len(set(names)) and
            all(case.get('status') == 'run' and not any(child.tag in ('failure', 'error', 'skipped')
                                                        for child in case) for case in cases),
            'Unexpected model-free Search test inventory or unsuccessful case')
    return names


def check_search(args):
    require(sha256(args.backend) == '7a492dcea40786c0e3a4bc1af825eda115eb6de7bc61abb060a97ac3255e0430',
            'Incorrect corresponding backend for the Search revision')
    require(not args.work.resolve().is_relative_to(args.search.resolve()), 'Use scratch outside the Search checkout')
    work = args.work.resolve()
    work.mkdir(parents=True)
    if args.build_evidence:
        evidence = json.loads(args.build_evidence.read_text(encoding='utf-8'))
        require(evidence.get('profile') == args.profile and evidence.get('source-revision') == args.revision and
                evidence.get('run') == os.environ.get('GITHUB_RUN_ID') and
                evidence.get('attempt') == os.environ.get('GITHUB_RUN_ATTEMPT'), 'Candidate job identity differs')
        args.sha256 = evidence['archive-sha256']
    snapshot = prepare_search(args.search.resolve(), work)
    baseline = work / 'baseline'
    candidate = work / 'candidate'
    for source in (baseline, candidate):
        with tarfile.open(snapshot) as archive:
            archive.extractall(source, filter='data')
    version, digest = search_pin(baseline / 'cmake/ai-sdk.cmake', args.profile)
    archive_name = f'planb-ai-sdk-{args.profile}.zip'
    baseline_zip = download(work / 'original-release',
                            (archive_name, f'https://github.com/LuganoPlanB/ai-sdk/releases/download/v{version}/{archive_name}', digest))
    require(sha256(args.candidate) == args.sha256, 'Candidate archive does not match the specified digest')
    fields = verify_package(args.candidate, args.version, args.profile,
                            args.profile in PROVIDER_PROFILES, candidate=True)
    require(fields.get('source-revision') == args.revision, 'Candidate source revision differs')
    cmake_file = candidate / 'cmake/ai-sdk.cmake'
    source = cmake_file.read_text(encoding='utf-8')
    patched = source.replace(f'set(PLANB_AI_VERSION {version})', f'set(PLANB_AI_VERSION {args.version})')
    patched = patched.replace(f'set(ai_digest {digest})', f'set(ai_digest {args.sha256})')
    cmake_file.write_text(patched, encoding='utf-8', newline='\n')
    for name, archive, expected in (('baseline', baseline_zip, digest), ('candidate', args.candidate, args.sha256)):
        copy_input(archive, work / f'{name}-input' / archive_name, expected)
    baseline_cases = run_search(baseline, args.profile, work / 'baseline-input', args.backend, work / 'baseline')
    candidate_cases = run_search(candidate, args.profile, work / 'candidate-input', args.backend, work / 'candidate')
    require(baseline_cases == candidate_cases, 'Baseline and candidate exercised different Search checks')
    (work / 'search-compat.json').write_text(json.dumps({
        'search-revision': SEARCH_REVISION, 'profile': args.profile, 'archive': archive_name,
        'baseline-version': version, 'baseline-sha256': digest,
        'candidate-version': args.version, 'candidate-revision': args.revision, 'candidate-sha256': args.sha256,
        'checks-per-build': candidate_cases, 'run': os.getenv('GITHUB_RUN_ID'),
        'attempt': os.getenv('GITHUB_RUN_ATTEMPT'),
    }, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('search', 'backend', 'candidate', 'work'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    for name in ('version', 'revision'):
        parser.add_argument(f'--{name}', required=True)
    identity = parser.add_mutually_exclusive_group(required=True)
    identity.add_argument('--sha256')
    identity.add_argument('--build-evidence', type=Path)
    parser.add_argument('--profile', choices=PROFILES, required=True)
    check_search(parser.parse_args())
