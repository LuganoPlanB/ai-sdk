# Copyright (C) 2026-2027 Denis Roio, Plan B foundation
# SPDX-License-Identifier: GPL-3.0-or-later

import hashlib
from pathlib import Path
import subprocess
import zipfile


ORT = (
    'ort.nupkg',
    'https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime/1.32.0/microsoft.ml.onnxruntime.1.32.0.nupkg',
    'a9150bc2992cbbb6722070da9910e1ffa989a8bfc67bdd5bb8e745ca755641db',
)
SENTENCEPIECE = (
    'sentencepiece-0.2.1.tar.gz',
    'https://files.pythonhosted.org/packages/source/s/sentencepiece/sentencepiece-0.2.1.tar.gz',
    '8138cec27c2f2282f4a34d9a016e3374cd40e5c6e9cb335063db66a0a3b71fad',
)
LLAMA = (
    'llama.cpp-b12169.tar.gz',
    'https://codeload.github.com/ggml-org/llama.cpp/tar.gz/3ed7284f2d9e22b2d1a7d05c1416c00c5a9f0bc7',
    'fd8177ae66451a6d10b4e37c3b96471728244bfc3485174c3bf08e2c6759520a',
)
OPENVINO = (
    'openvino.whl',
    'https://files.pythonhosted.org/packages/ae/4f/8f8da7581d2e96dff8f372cc5fc452799a407789e7a0922abf4e702a2896/openvino-2026.5.1-23908-cp312-cp312-win_amd64.whl',
    '4820625a8b4e1070738ada559b0007200e6942fd73694102cef897397a1aa969',
)
WHISPER = (
    'whisper-96ec4d9.tar.gz',
    'https://codeload.github.com/ggml-org/whisper.cpp/tar.gz/96ec4d9823e9d0211944172da35f9f29134af990',
    '4d46e659151f31535b3947e322a58b0c604d3cbe93dfb284294e989a19d25ad7',
)
WHISPER_JSON = (
    'json-v3.12.0.tar.gz',
    'https://codeload.github.com/nlohmann/json/tar.gz/refs/tags/v3.12.0',
    '4b92eb0c06d10683f7447ce9406cb97cd4b453be18d7279320f7b2f025c10187',
)
GENAI_WINDOWS_NAME = 'openvino_genai_windows_2026.5.1.0_x86_64'
GENAI_WINDOWS = (
    f'{GENAI_WINDOWS_NAME}.zip',
    'https://storage.openvinotoolkit.org/repositories/openvino_genai/packages/2026.5.1/windows/'
    f'{GENAI_WINDOWS_NAME}.zip',
    '2b256746069443dacf4e90437ee824a6f0ae2a0ff691fefdda20f4df23aa3b64',
)


def sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def download(root, pin):
    filename, url, expected = pin
    target = root / filename
    if not target.is_file():
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_name(target.name + '.partial')
        subprocess.run(['curl', '--fail', '--location', '--silent', '--show-error',
                        '--retry', '3', '--max-time', '600', '--output', str(partial), url], check=True)
        if sha256(partial) != expected:
            partial.unlink()
            raise ValueError(f'Incorrect SHA-256 for {filename}')
        partial.replace(target)
    if sha256(target) != expected:
        raise ValueError(f'Incorrect SHA-256 for {filename}')
    return target


def provider_flags(root, windows):
    ort = download(root, ORT)
    spm = download(root, SENTENCEPIECE)
    llama = download(root, LLAMA)
    flags = [f'-DPLANB_LLM_ONNXRUNTIME_PACKAGE={ort}',
             f'-DPLANB_LLM_SENTENCEPIECE_ARCHIVE={spm}', f'-DPLANB_LLM_LLAMA_ARCHIVE={llama}']
    if windows:
        wheel = download(root, OPENVINO)
        with zipfile.ZipFile(wheel) as archive:
            for entry in archive.namelist():
                if entry.startswith('openvino/include/'):
                    archive.extract(entry, root)
        flags.append(f'-DPLANB_LLM_OPENVINO_HEADERS={root / "openvino/include"}')
    return flags


def speech_flags(root, gpu, genai):
    flags = [f'-DPLANB_WHISPER_CPP_ARCHIVE={download(root, WHISPER)}',
             f'-DPLANB_WHISPER_CPP_GPU={gpu}', '-DPLANB_WHISPER_GENAI_ROOT=',
             '-DPLANB_WHISPER_JSON_ARCHIVE=']
    if not genai:
        return flags, None
    bundle = download(root, GENAI_WINDOWS)
    with zipfile.ZipFile(bundle) as archive:
        archive.extractall(root)
    sdk = root / GENAI_WINDOWS_NAME
    flags.extend([f'-DPLANB_WHISPER_GENAI_ROOT={sdk}',
                  f'-DPLANB_WHISPER_JSON_ARCHIVE={download(root, WHISPER_JSON)}',
                  f'-DPLANB_TEST_OPENVINO_GENAI_ARCHIVE={bundle}'])
    return flags, sdk


def model_flags(root):
    e5 = 'https://huggingface.co/Xenova/multilingual-e5-small/resolve/761b726dd34fb83930e26aab4e9ac3899aa1fa78/'
    mm = 'https://huggingface.co/cross-encoder/mmarco-mMiniLMv2-L12-H384-v1/resolve/1427fd652930e4ba29e8149678df786c240d8825/'
    download(root, ('e5-int8/onnx/model_quantized.onnx', e5 + 'onnx/model_quantized.onnx',
                    'f80102d3f2a1229f387d3c81909990d8945513e347b0eab049f7de3c6f98c193'))
    download(root, ('mmarco-int8/onnx/model_qint8_arm64.onnx', mm + 'onnx/model_qint8_arm64.onnx',
                    '1825907d6c1a9001ff78124780bbde20a614a8c3df3b63409cf3c72c6fe5c8b4'))
    tokenizer = 'sentencepiece.bpe.model'
    for folder in ('e5-int8', 'mmarco-int8'):
        download(root, (str(Path(folder) / tokenizer), e5 + tokenizer,
                        'cfc8146abe2a0488e9e2a0c56de7952f7c11ab059eca145a0a727afce0db2865'))
    botpsy = download(root, ('botpsy-0.8b-q4_k_m-imat.gguf',
        'https://huggingface.co/qvac/BotPsy-0.8B-GGUFs/resolve/17bb36aa29c58fcde8e321aaaad3f2f7372aa655/botpsy-0.8b-q4_k_m-imat.gguf',
        '482db2dfdbc8ab7db3d3216fd8ef071d7381dd8547aff9933bc03312839d4d83'))
    return [f'-DPLANB_LLM_E5_INT8_TEST_MODEL={root / "e5-int8"}',
            f'-DPLANB_LLM_MMARCO_TEST_MODEL={root / "mmarco-int8"}',
            f'-DPLANB_LLM_BOTPSY_TEST_MODEL={botpsy}']
