# Whisper transcription

The SDK provides the shared C++20 transcription interface in
`<planb/whisper.hpp>`. Link `PlanB::Whisper` independently of the text targets.

```cmake
find_package(PlanBAI CONFIG REQUIRED COMPONENTS Whisper)
target_link_libraries(my_client PRIVATE PlanB::Whisper)
```

Use the corresponding `planb::whisper::open()` overload with already resolved
model paths, or construct a `Batch` with a custom backend factory. Read
`identity()` after successful setup for the
backend, admitted device and model path. The device is a runtime selection,
while measured operator placement requires separate evidence.

Open a fresh `File` for each input and use the batch serially. Pass
mono normalized float PCM at 16 kHz, in windows of up to 30 seconds. Supply
the media offset and original duration independently of the PCM sample count.
Use an empty span for a window discarded by the application's silence detector.
Language accepts automatic detection, a lowercase language code such as
`ja`, or a legacy token such as `<|ja|>`. The selected backend checks
language support. The interface always transcribes.

A successful call returns a complete cue batch with absolute media timestamps,
the original bounded window text and the source window end. The SDK pads short,
nonempty windows for each backend's minimum and clips cues to the unpadded source interval and media
time zero. Use the returned source end when committing a window, including
when no cues were returned. Supply each new offset after a source gap or
resampling discontinuity. The application owns decoding, silence detection,
text normalization and the output transaction.
The window text stays available for filtering even if clipping removes every
cue. A backend must supply timestamps when it returns speech text.

Pass a stop token to batch setup, file setup or transcription. The SDK
checks it around synchronous backend calls and discards results from stopped
calls. Backends check the same token while generating when their native
interfaces permit it. A stopped operation throws `planb::whisper::Cancelled`.
Invalid requests and malformed backend results throw before a cue batch
is returned.

## ONNX

Configure the SDK with the pinned `PLANB_LLM_ONNXRUNTIME_PACKAGE` to enable
`Backend::onnx`. Choose it explicitly with the `open(OnnxOptions)` overload.
Pass the absolute path to the SDK's ONNX Runtime library and select
`OnnxTier::turbo` or `OnnxTier::tiny`. Supply a complete model directory,
or leave the directory empty to look up that exact profile in local caches.
Lookup and setup are offline.

The default provider is CPU. Pass the
[shared ONNX provider options](cpu-inference.md#typed-onnx-sessions)
for an explicitly requested accelerated provider or a hardware preference.
The optional observer receives the encoder and decoder's selection reports
after admission and metadata checks. `Batch::identity()` reports the admitted
device for each graph if they differ. Forced provider modes require both
graphs to admit that provider. A failed runtime or graph setup raises
`OnnxInitializationError`. Model verification errors remain
`planb::llm::ModelError`, and a failed graph run raises `planb::onnx::Error`.

The native adapter pads each window for feature extraction, keeps prompt
and decoder cache state within that window, and emits segment timestamps
from Whisper's timestamp tokens. Select an export-supported language code
or use automatic language detection. Stop requests discard the complete
window. The caller can replay it with fresh state.

### Export profiles

The export profiles identify Fangjun Kuang's k2-fsa/sherpa-onnx INT8
exports of OpenAI's multilingual Whisper checkpoints.
[The publisher's export guide](https://k2-fsa.github.io/sherpa/onnx/pretrained_models/whisper/export-onnx.html)
identifies each original model and its ONNX distribution. The full revisions,
relative paths, byte counts and SHA-256 pins are in `src/whisper_onnx_profile.cpp`.

| Tier | Pinned export | Model type | Mel bins | Decoder width | Languages | Vocabulary |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Large-v3 Turbo | [csukuangfj/sherpa-onnx-whisper-turbo](https://huggingface.co/csukuangfj/sherpa-onnx-whisper-turbo/tree/2ca6ff69fc878651b770880507669577ac41c2ff) | `whisper-turbo` | 128 | 1280 | 100 | 51866 |
| Tiny | [csukuangfj/sherpa-onnx-whisper-tiny](https://huggingface.co/csukuangfj/sherpa-onnx-whisper-tiny/tree/65176e2deb88badc814a94058666cadccc29b61c) | `whisper-tiny` | 80 | 384 | 99 | 51865 |

Use the encoder and decoder with the `.int8.onnx` suffix and the accompanying
`-tokens.txt` table. These INT8 exports embed their initializers. The full-precision
Turbo encoder has a separate `.weights` file and is outside this profile.
Each tier has its own registry and Hub repository identity. Lookup verifies a
complete explicit directory, the pinned registry selection, or the exact Hub
snapshot. A missing or mismatched file fails lookup.

The model weights originate from [OpenAI Whisper](https://github.com/openai/whisper/tree/v20240930),
which releases its code and weights under the [MIT license](https://github.com/openai/whisper/blob/v20240930/LICENSE).
The Hub export snapshots have no separate license file or model-card license.
The profile notice attributes the original weights to OpenAI and the ONNX
conversion to Fangjun Kuang. Review the applicable notice before exposing
acquisition or redistribution.

For a metadata-only pin check, query
`https://huggingface.co/api/models/<owner>/<repo>/revision/<commit>?blobs=true`.
Check the full revision and the selected files' published sizes and LFS
SHA-256 values. Compare each graph entry with its small Git LFS pointer at
`https://huggingface.co/<owner>/<repo>/raw/<commit>/<file>`. The raw
`-tokens.txt` file at that revision has 50,257 rows of base64-encoded token
bytes and integer IDs from 0 to 50,256. The final row `= 50256` represents
empty token bytes. Both tables match OpenAI's multilingual vocabulary byte
for byte.
Hash the raw table with SHA-256 and compare its Git blob ID with the API.
These checks use the API, raw pointers and text metadata only.

The [publisher's export source at Turbo support](https://github.com/k2-fsa/sherpa-onnx/blob/66feecb2b5/scripts/whisper/export-onnx.py)
describes layout version 1. Both profiles use mono 16 kHz PCM padded to
480,000 samples for a 30-second input. OpenAI's [log-Mel frontend](https://github.com/openai/whisper/blob/v20240930/whisper/audio.py)
uses a periodic Hann window, a centered 400-point STFT with reflection
padding, a hop of 160 samples and Slaney mel filters. It drops the final STFT
frame, takes squared magnitudes, applies `log10(max(mel, 1e-10))`, floors
the result at the peak minus 8 and applies `(value + 4) / 4`.

The full-window encoder takes float32 `mel` at shape `[batch, mel_bins, 3000]`
and produces float32 `n_layer_cross_k` and `n_layer_cross_v`, each at
`[4, batch, 1500, decoder_width]`. The decoder takes those two cross-attention
caches, int64 `tokens` at `[batch, token_count]`, and int64 `offset` at `[1]`.
It also takes float32 `in_n_layer_self_k_cache` and `in_n_layer_self_v_cache`
at `[4, batch, 448, decoder_width]`. It returns float32 `logits` at
`[batch, token_count, vocabulary_size]` and updated caches
`out_n_layer_self_k_cache` and `out_n_layer_self_v_cache` at the same self-cache
shape. The decoder uses its internal causal mask for the prompt and updates
the cache at the supplied offset. Cached steps feed one new token at a time.
The adapter checks named tensor declarations before decoding and checks
concrete output shapes on every call.

The [Whisper tokenizer](https://github.com/openai/whisper/blob/v20240930/whisper/tokenizer.py)
defines control and timestamp IDs beyond the base token table. Both profiles
use EOT 50257 and SOT 50258. Tiny uses transcribe 50359, no-speech 50362 and
first timestamp 50364. Turbo uses transcribe 50360, no-speech 50363 and first
timestamp 50365. The 1,501 timestamp IDs represent 0 through 30 seconds in
20 ms steps. Segment tokens are part of `logits`.

Model-free tests validate the profile and run the native pipeline with
generated ONNX graphs. Real speech quality and hardware qualification
require separate testing with the exact installed export and runtime.

## OpenVINO GenAI

On native Windows or Linux x64, set `PLANB_WHISPER_GENAI_ROOT` to the verified,
extracted OpenVINO GenAI 2026.5.1.0 SDK and
`PLANB_WHISPER_JSON_ARCHIVE` to the pinned nlohmann/json source archive in the
[source map](provenance.md). The runtime is supplied separately; consumer builds
point `OpenVINOGenAI_DIR`, `OpenVINO_DIR` and `TBB_DIR` at the matching
bundle and deploy its native libraries together.

`OpenVinoOptions` accepts the local IR export directory, the application's
compiled-cache root, its ordered device requests, and the matching
`planb::openvino::RuntimePins`. Include the core, GenAI, tokenizers,
device libraries and TBB in the runtime pins. Keep the existing application
cache root when migrating. For example, on Windows use
`%LOCALAPPDATA%/local-ai-transcribe/cache/openvino`. The driver profile ranks
GPU adapters when the request is `GPU` and stores DRIVER-compiled NPU state
under `NPU/driver`. The legacy profile keeps the unranked GPU request and
original NPU cache. CPU initialization can retry without a static pipeline
under `CPU/fallback`. Retries keep the selected export and device preferences.
Use the optional attempt observer to record initialization and retry details.
The adapter passes existing IR files directly to GenAI. It uses the export's
`n_fft` or the default 400 to compute its short-window minimum. An unfinished
segment is clipped to the original source end.

## whisper.cpp

Set `PLANB_WHISPER_CPP_ARCHIVE` to the pinned v1.9.6 source archive. The
backend provides CPU by default. Set `PLANB_WHISPER_CPP_GPU=metal` on macOS
or `PLANB_WHISPER_CPP_GPU=vulkan` on native Linux or Windows with the
Vulkan development tools and loader. Keep the native
`planb-whisper-cpp-private` library with the consuming application. It contains
the linked speech-specific GGML implementation with private symbols. The musl
profile links whisper.cpp and its CPU dependencies statically.

`WhisperCppOptions` takes the exact local GGML file and the desired device
mode. GPU mode accepts an ordinal into whisper.cpp's GPU list starting at
zero and refuses a GPU that fails to initialize. Use `available()` to query
the enabled backends and modes before selecting one. Setup cannot interrupt
the upstream synchronous model load. Generation checks both encoder and graph
abort callbacks. Each file gets its own state. The minimum length for nonempty
PCM passed to the C API is 1,920 samples.

The SDK's window and lifecycle behavior references Local AI Transcribe at
`26503a2`, including `native/whisper_runtime.cpp`, `native/whisper_backend.cpp`,
`native/openvino_runtime.cpp`, `native/runtime_policy.cpp` and `native/transcript.cpp`.
This is an independent GPL-3.0-or-later implementation of the behavior.
