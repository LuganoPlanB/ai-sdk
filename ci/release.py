# Copyright (C) 2026-2027 Denis Roio, Plan B foundation
# SPDX-License-Identifier: GPL-3.0-or-later

"""Select an independent SemVer release and verify its complete local payload."""

import argparse
from pathlib import Path
import re
import subprocess

from .inputs import LLAMA, SENTENCEPIECE, sha256
from .package import PROFILES, SDK, require, verify_package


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


def prepare_payload(root, version, revision, repository):
    root = root.resolve()
    archives = {profile: root / f'{SDK}-{profile}.zip' for profile in PROFILES}
    source_inputs = (LLAMA, SENTENCEPIECE)
    expected = {path.name for path in archives.values()} | {pin[0] for pin in source_inputs}
    require({path.name for path in root.iterdir()} == expected, 'Unexpected or missing release asset')
    for profile, path in archives.items():
        fields = verify_package(path, version, profile, providers=profile != 'linux-musl-x64')
        require(fields.get('source-revision') == revision, f'SDK source revision mismatch: {path.name}')
    for name, _, digest in source_inputs:
        require(sha256(root / name) == digest, f'Wrong corresponding source digest: {name}')
    source_name = 'planb-ai-sdk-source.tar.gz'
    subprocess.run(['git', 'archive', '--prefix=ai-sdk/', '-o', str(root / source_name), revision],
                   cwd=repository, check=True)
    sums = ''.join(f'{sha256(root / name)}  {name}\n' for name in sorted({source_name, *expected}))
    (root / 'SHA256SUMS').write_text(sums, encoding='utf-8', newline='\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repository', type=Path, default=Path.cwd())
    parser.add_argument('--revision', default='HEAD')
    parser.add_argument('--dist', type=Path)
    parser.add_argument('--version')
    args = parser.parse_args()
    revision = git('rev-parse', '--verify', f'{args.revision}^{{commit}}', repository=args.repository)
    if args.dist is None:
        print(version_for(args.repository, revision))
    else:
        if not args.version or not TAG.fullmatch(f'v{args.version}'):
            parser.error('--dist requires a major.minor.patch --version')
        prepare_payload(args.dist, args.version, revision, args.repository)


if __name__ == '__main__':
    main()
