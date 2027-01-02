# Copyright (C) 2026-2027 Denis Roio, Plan B foundation
# SPDX-License-Identifier: GPL-3.0-or-later

"""Select an independent SemVer release and verify its complete local payload."""

import argparse
import json
from pathlib import Path
import re
import subprocess
import zipfile

from .inputs import LLAMA, sha256
from .package import CANDIDATE_PROFILES, PROVIDER_PROFILES, SDK, require, verify_package


TAG = re.compile(r'v(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\Z')
SUBJECT = re.compile(r'(\w+)(?:\([^\r\n()]+\))?(!)?: ')
BREAKING = re.compile(r'(?m)^BREAKING[ -]CHANGE: \S')


def next_version(tag, messages):
    if tag is None:
        return '0.1.0'
    major, minor, patch = (int(part) for part in TAG.fullmatch(tag).groups())
    increment = 0
    for message in messages:
        match = SUBJECT.match(message)
        if not match:
            continue
        if match[2] or BREAKING.search(message):
            return f'{major + 1}.0.0'
        if match[1] == 'feat':
            increment = 2
        elif match[1] in ('fix', 'perf'):
            increment = max(increment, 1)
    if increment == 2:
        return f'{major}.{minor + 1}.0'
    if increment == 1:
        return f'{major}.{minor}.{patch + 1}'
    return ''


def git(*args, repository):
    return subprocess.check_output(['git', *args], cwd=repository, text=True).strip()


def version_for(repository, revision):
    tags = git('tag', '--merged', revision, '--sort=-version:refname', repository=repository)
    last = next((tag for tag in tags.splitlines() if TAG.fullmatch(tag)), None)
    if last is None:
        return next_version(None, ())
    messages = git('log', '--format=%B%x00', f'{last}..{revision}', repository=repository).split('\x00')
    return next_version(last, (message.strip() for message in messages))


def prepare_payload(root, version, revision):
    root = root.resolve()
    archives = {profile: root / f'{SDK}-{profile}.zip' for profile in CANDIDATE_PROFILES}
    expected = {path.name for path in archives.values()} | {LLAMA[0]}
    names = {path.name for path in root.iterdir()}
    require(names - {'SHA256SUMS'} == expected, 'Unexpected or missing release asset')
    manifests = {}
    for profile, path in archives.items():
        fields = verify_package(path, version, profile, providers=profile in PROVIDER_PROFILES, candidate=True)
        require(fields.get('source-revision') == revision, f'SDK source revision mismatch: {path.name}')
        manifests[profile] = fields
    require(sha256(root / LLAMA[0]) == LLAMA[2], f'Wrong corresponding source digest: {LLAMA[0]}')
    sums = ''.join(f'{sha256(root / name)}  {name}\n' for name in sorted(expected))
    checksum = root / 'SHA256SUMS'
    if checksum.exists():
        require(checksum.read_bytes() == sums.encode(), 'Existing SHA256SUMS differs from the release payload')
    else:
        checksum.write_text(sums, encoding='utf-8', newline='\n')
    return manifests


def write_dependency_table(path, dist, evidence, manifests, *, repository, version, revision, run, attempt):
    """Derive pins from exact ZIP and manifest bytes, tied to the hosted attempt."""
    require(re.fullmatch(r'[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+', repository) and
            all(re.fullmatch(r'[1-9][0-9]*', value) for value in (run, attempt)),
            'Invalid hosted run identity')
    rows = []
    seen_artifacts = set()
    for profile, fields in manifests.items():
        directory = evidence / f'sdk-candidate-evidence-{profile}-{attempt}'
        build = json.loads((directory / 'candidate.json').read_text(encoding='utf-8'))
        artifact_id = (directory / 'archive-artifact.txt').read_text(encoding='ascii').strip()
        require(re.fullmatch(r'[1-9][0-9]*', artifact_id) and artifact_id not in seen_artifacts,
                f'Invalid or repeated archive artifact identity for {profile}')
        seen_artifacts.add(artifact_id)
        archive = dist / f'{SDK}-{profile}.zip'
        digest = sha256(archive)
        with zipfile.ZipFile(archive) as item:
            manifest = item.read('manifest.lock')
        expected = {'source-revision': revision, 'profile': profile, 'run': run, 'attempt': attempt,
                    'archive': archive.name, 'archive-size': archive.stat().st_size, 'archive-sha256': digest,
                    'manifest-sha256': sha256(directory / 'manifest.lock'),
                    'consumer-junit-sha256': sha256(directory / 'package-consumer.xml')}
        require(all(build.get(key) == value for key, value in expected.items()) and
                manifest == (directory / 'manifest.lock').read_bytes(),
                f'Hosted evidence does not match the archive bytes for {profile}')
        rows.append({
            'profile': profile, 'artifact-id': artifact_id, 'archive': archive.name,
            'size': expected['archive-size'], 'sha256': digest, 'manifest-sha256': expected['manifest-sha256'],
            'download-url': f'https://github.com/{repository}/actions/runs/{run}/artifacts/{artifact_id}',
            'artifact-api-url': f'https://api.github.com/repos/{repository}/actions/artifacts/{artifact_id}/zip',
            'components': fields['components'].split(','),
            'whisper-cpp-mode': fields['whisper-cpp-mode'], 'whisper-cpp-gpu': fields['whisper-cpp-gpu'],
            'onnx-whisper': fields['onnx-whisper'], 'whisper-genai': fields['whisper-genai'],
        })
    path.write_text(json.dumps({
        'schema': 1, 'repository': repository, 'version': version, 'source-revision': revision,
        'run': run, 'attempt': attempt, 'profiles': rows,
    }, indent=2) + '\n', encoding='utf-8', newline='\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repository', type=Path, default=Path.cwd())
    parser.add_argument('--revision', default='HEAD')
    parser.add_argument('--dist', type=Path)
    parser.add_argument('--version')
    parser.add_argument('--evidence', type=Path)
    parser.add_argument('--pins-output', type=Path)
    parser.add_argument('--github-repository')
    parser.add_argument('--run')
    parser.add_argument('--attempt')
    args = parser.parse_args()
    revision = git('rev-parse', '--verify', f'{args.revision}^{{commit}}', repository=args.repository)
    pin_args = (args.evidence, args.pins_output, args.github_repository, args.run, args.attempt)
    if any(pin_args):
        if not args.dist or not all(pin_args):
            parser.error('Distribution, evidence, pins output, repository, run and attempt are required together')
        if args.pins_output.resolve().is_relative_to(args.repository.resolve()):
            parser.error('Write the dependency table outside the SDK source tree')
    if args.dist is None:
        print(version_for(args.repository, revision))
    else:
        if not args.version or not TAG.fullmatch(f'v{args.version}'):
            parser.error('--dist requires a major.minor.patch --version')
        manifests = prepare_payload(args.dist, args.version, revision)
        if any(pin_args):
            write_dependency_table(args.pins_output, args.dist, args.evidence, manifests,
                                   repository=args.github_repository, version=args.version,
                                   revision=revision, run=args.run, attempt=args.attempt)


if __name__ == '__main__':
    main()
