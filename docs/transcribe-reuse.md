# Local AI Transcribe reuse points

Compared with `local-ai-transcribe` at `26503a2`.

| Transcribe code | Potential future reuse |
| --- | --- |
| `native/models.{hpp,cpp}` | Use `model_storage`, `hub_offline`, and `hub_token` for shared environment settings. Use `find_hub_export` with the app's required Whisper export filenames. Keep bundled model selection and device-specific defaults with Transcribe. |
| `native/ggml_models.{hpp,cpp}` | Validate local files with the pinned manifest and `resolve_model`'s explicit path. Use `resolve_hub_model` with its pinned-only policy for an explicit Hub selector, or allow older verified copies for automatic selection. |
| `native/hub_download.{hpp,cpp}` | Use `acquire_model` with `ModelDestination::hub` and the trusted pinned manifest. Preserve the app's consent dialog. Map the stop token and install progress to the app's status callbacks. The SDK coordinates with legacy writers through `.native-download.lock` and publishes verified files in the original Hub layout. |
| `native/runtime_policy.{hpp,cpp}` | Share device candidate enumeration, setup cancellation and an observer for the selected device and fallback outcome. Transcribe retries device initialization under its ordered device preference while PlanB AI tracks each embedding and reranking session independently. Keep model-specific retries and each product's compiled cache path. |

Both projects can reuse verified Hub snapshots without moving existing cache
directories. Preserve separate compiled caches and distinguish cancellation
during download from cancellation during synchronous runtime setup. Whisper
inference, audio decoding, preprocessing and transcript output stay with
Transcribe. This extraction moves no Transcribe code.
