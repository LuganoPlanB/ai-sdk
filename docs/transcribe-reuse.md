# Local AI Transcribe reuse points

Compared with `local-ai-transcribe` at `26503a2`.

| Transcribe code | Potential future reuse |
| --- | --- |
| `native/models.{hpp,cpp}` | Share Hub root precedence, offline settings and explicit-path resolution tests. PlanB AI resolves pinned manifests with byte counts and digests. Transcribe also recognizes Whisper export layouts and has device-specific model defaults. Keep those rules with Transcribe. |
| `native/hub_download.{hpp,cpp}` | Share a future consent-gated transfer interface for pinned inputs, origin-scoped credentials, staged verification and atomic publication. Transcribe has cancellable libcurl transfer, retry and lock waits. PlanB AI has stop-token-aware import and a Windows WinHTTP acquisition path. Reuse an interface once the platform and redistribution requirements are agreed. |
| `native/runtime_policy.{hpp,cpp}` | Share device candidate enumeration, setup cancellation and an observer for the selected device and fallback outcome. Transcribe retries device initialization under its ordered device preference while PlanB AI tracks each embedding and reranking session independently. Keep model-specific retries and each product's compiled cache path. |

Both projects can reuse verified Hub snapshots without moving existing cache
directories. Preserve separate compiled caches and distinguish cancellation
during download from cancellation during synchronous runtime setup. Whisper
inference, audio decoding, preprocessing and transcript output stay with
Transcribe. This extraction moves no Transcribe code.
