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
