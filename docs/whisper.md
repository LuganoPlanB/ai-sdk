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
