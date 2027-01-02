# SDK releases

Download the archive and `SHA256SUMS` from the same versioned release.
Release assets keep stable filenames under the tag, for example
`releases/download/v0.2.0/planb-ai-sdk-windows-x64.zip`.
Verify the archive against the published SHA-256 before extraction and pin
both the tag and digest in downstream CI.

| Archive | Contents |
| --- | --- |
| `planb-ai-sdk-windows-x64.zip` | MSVC static SDK, CPU ONNX Runtime DLLs, SentencePiece and llama.cpp static libraries, OpenVINO C loader support for an externally supplied runtime |
| `planb-ai-sdk-linux-native-x64.zip` | Native Linux static SDK with glibc ONNX Runtime libraries, SentencePiece and llama.cpp static libraries |
| `planb-ai-sdk-linux-musl-x64.zip` | Static SDK for musl consumers, with model storage and query fallback |

The archives contain headers, CMake files, static libraries, licenses and a
`manifest.lock`. The manifest identifies the source commit, version, profile,
dependency pins, installed runtime paths and full per-file SHA-256 inventory.
ONNX Runtime is loaded from `bin/onnxruntime.dll` on Windows and
`lib/planb-ai-sdk/libonnxruntime.so` on native Linux. Keep each runtime with its
provider support library. Native HTTPS uses the included pinned static curl
transport. Linux consumers also need matching OpenSSL SSL and Crypto
development libraries. Use musl OpenSSL static libraries for fully static links.
Model weights are distributed separately. Each ZIP includes dependency notices.
The release includes the pinned llama.cpp source. GitHub provides the SDK
source under **Source code** for the release tag. The curl source archive
and digest are recorded in [the source map](provenance.md) and the ZIP's
manifest. For
[Google SentencePiece v0.2.1](https://github.com/google/sentencepiece/releases/tag/v0.2.1),
use the [exact source distribution](https://files.pythonhosted.org/packages/source/s/sentencepiece/sentencepiece-0.2.1.tar.gz)
and verify its [pinned digest](cpu-inference.md).

Starting with v0.2.0, all three ZIPs include `<planb/detail/llm_internal.hpp>`
and `<planb/detail/models_internal.hpp>`. Applications using cancellation or
model file verification can include them through `PlanB::AI` without a source
checkout. These are implementation details. Pin the matching SDK version and
rebuild consumers when upgrading.

Configure the consumer with `CMAKE_PREFIX_PATH` set to the extracted ZIP and
link `PlanB::AI` as shown in the [README](../README.md). For local release checks
on Linux x64, run `python3 -B -m ci.build --mode release --version 0.2.0` from
the SDK repository. Set `CC` and `CXX` to the pinned Dyne musl tools and add
`--musl --work build/musl` to build the static profile. Each check verifies the
ZIP and compiles fixture clients against the relocated installation in a fresh
directory. The musl check also inspects the linked clients for dynamic loader
segments. Windows CI uses the x64 MSVC developer environment.

The first release is `0.1.0`. After that, breaking Conventional Commits bump
major, `feat` bumps minor, and `fix` or `perf` bumps patch. Main commits with no
bump skip the release build. Documentation-only pushes are excluded. Pull
requests run the fast model-free suite. Releases also check the packaged native
and musl profiles. Changed-main nightlies run the existing model-dependent AI
fixtures with their pinned weights in runner scratch.

For host ONNX Runtime coexistence, supply a pinned E5 INT8 fixture and set
`PLANB_TEST_HOST_ORT` and `PLANB_TEST_HOST_ORT_INCLUDE` at configuration to the
separate architecture-matching ONNX Runtime 1.21.0 binary and headers. The
`ai.installed-consumer` CTest runs `ai.distribution-host-ort-coexistence` using
the installed 1.32.0 runtime at its relocated path.
