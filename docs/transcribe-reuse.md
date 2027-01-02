# Local AI Transcribe reuse points

Compared with `local-ai-transcribe` at `26503a2`.

| Transcribe code | Potential future reuse |
| --- | --- |
| `native/models.{hpp,cpp}` | Use `model_storage`, `hub_offline`, and `hub_token` for shared environment settings. Use `find_hub_export` with the app's required Whisper export filenames. Keep bundled model selection and device-specific defaults with Transcribe. |
| `native/ggml_models.{hpp,cpp}` | Validate local files with the pinned manifest and `resolve_model`'s explicit path. Use `resolve_hub_model` with its pinned-only policy for an explicit Hub selector, or allow older verified copies for automatic selection. |
| `native/hub_download.{hpp,cpp}` | Use `acquire_model` with `ModelDestination::hub` and the trusted pinned manifest. Preserve the app's consent dialog. Map the stop token and install progress to the app's status callbacks. The SDK coordinates with legacy writers through `.native-download.lock` and publishes verified files in the original Hub layout. |
| `native/runtime_policy.{hpp,cpp}` | Supply the existing cache root and requested order to the OpenVINO Whisper adapter. Use the attempt observer for initialization diagnostics and read the selected identity after setup. |
| `native/openvino_runtime.cpp`, `native/whisper_backend.cpp` | Use [`PlanB::Whisper`](whisper.md) to open the existing IR or GGML files and pass stop tokens through batch setup, per-file setup and window generation. |
| ONNX speech session | Use `PlanB::ONNX` for verified graph and external data loading, provider selection, cancellation and named tensor execution. See [Typed ONNX sessions](cpu-inference.md#typed-onnx-sessions). |

Both projects can reuse verified Hub snapshots without moving existing cache
directories. Preserve separate compiled caches and distinguish cancellation
during download from cancellation during synchronous runtime setup. Audio
decoding, preprocessing and transcript output stay with Transcribe. This
extraction moves no Transcribe code.

## Candidate SDK components

Use the native archive for the target ABI. A project can request the
`Models`, `ONNX`, `OpenVINO`, `Whisper`, or `LLM` component through
`find_package(PlanBAI CONFIG REQUIRED COMPONENTS …)` and link the
matching `PlanB::` target. `PlanB::AI` remains the text target used by
older clients. The model-only source profile uses
`-DPLANB_AI_MODELS_ONLY=ON` and exports only model storage and its link
dependencies. Both existing detail headers remain installed in complete SDKs.

| Candidate profile | Speech in `PlanB::Whisper` | Other available components |
| --- | --- | --- |
| Windows x64 | whisper.cpp CPU and Vulkan, ONNX, OpenVINO GenAI | Models, ONNX, OpenVINO, LLM |
| Native Linux x64 | whisper.cpp CPU and ONNX | Models, ONNX, OpenVINO, LLM |
| Static Linux musl x64 | Static whisper.cpp CPU | Models, LLM query fallback |
| macOS 15 arm64 and x86_64 | whisper.cpp CPU and Metal | Models, LLM query fallback |

For Windows GenAI speech, point `OpenVINOGenAI_DIR`, `OpenVINO_DIR`,
and `TBB_DIR` at the matching separately supplied OpenVINO GenAI
2026.5.1.0, OpenVINO 2026.5.1 and oneTBB 2021.13.3 packages. Deploy
their matching runtime files together according to the downstream packaging
contract. The Vulkan loader and drivers come from the host. Vulkan remains
an explicit source build option for native Linux when its Vulkan SDK and
loader are available. macOS consumers need matching OpenSSL development
libraries for Models. The musl profile requires static OpenSSL and a musl
toolchain and rejects dynamic inference providers.

Keep the private whisper.cpp DLL or dylib with the relocated application
when using a shared speech profile. CMake consumers can locate it through
`$<TARGET_FILE:PlanB::WhisperCppPrivate>`. For final macOS app deployment,
the app must provide an rpath that resolves the companion's `@rpath` install
name. The manifest inventories all SDK files, native runtime locations,
component availability, speech capabilities and exact input pins. Installed
model-free checks cover linking and loader origins with synthetic inputs.
Real transcription and acceleration still require hardware qualification.
