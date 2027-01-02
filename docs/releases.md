# SDK releases

Download the native archive and `SHA256SUMS` from the same versioned release.
The Windows and Linux binary asset names used in v0.2.0 stay stable in v0.3.0.
Pin the release tag and the archive SHA-256 before extraction.

| v0.3.0 archive | Speech in `PlanB::Whisper` | Native text and model support |
| --- | --- | --- |
| `planb-ai-sdk-windows-x64.zip` | whisper.cpp CPU and Vulkan, ONNX, and separately supplied OpenVINO GenAI | Models, ONNX Runtime, SentencePiece, llama.cpp, and the OpenVINO loading API |
| `planb-ai-sdk-linux-native-x64.zip` | whisper.cpp CPU and ONNX | Models, glibc ONNX Runtime, SentencePiece, llama.cpp, and the OpenVINO loading API |
| `planb-ai-sdk-linux-musl-x64.zip` | Fully static whisper.cpp CPU | Models and query fallback |
| `planb-ai-sdk-macos-arm64.zip` | macOS 15 Arm64 whisper.cpp CPU and Metal | Models and query fallback |
| `planb-ai-sdk-macos-x86_64.zip` | macOS 15 Intel whisper.cpp CPU and Metal | Models and query fallback |

Each ZIP includes a relocatable CMake package, SDK and dependency notices,
headers, and `manifest.lock`. The manifest identifies the source revision,
version, profile, available components, speech capabilities, and per-file
SHA-256 inventory. Both `<planb/detail/llm_internal.hpp>` and
`<planb/detail/models_internal.hpp>` remain available to consumers pinned to
the matching SDK version. Set `CMAKE_PREFIX_PATH` to the extracted SDK and
link `PlanB::AI` for existing text clients. See the [component table and
runtime requirements](transcribe-reuse.md#candidate-sdk-components) for
other consumers.

ONNX Runtime is loaded from `bin/onnxruntime.dll` on Windows and
`lib/planb-ai-sdk/libonnxruntime.so` on native Linux. Keep each runtime with its
provider support library. On macOS keep the private speech dylib with the
application and provide an rpath that resolves its `@rpath` install name.
Windows uses the system Vulkan loader and the driver's runtime. Supply the
matching Windows OpenVINO GenAI, OpenVINO and oneTBB SDK separately if the
consumer uses GenAI speech. Models uses the packaged curl transport and the
platform's TLS libraries. Linux and macOS consumers need matching OpenSSL
SSL and Crypto development libraries. Use musl OpenSSL static libraries for
fully static links. Model weights are provided separately.

## Candidate verification and pins

The model-free candidate workflow builds and runs clean consumers across all
five profiles. It checks Search at its captured source revision twice with
fresh build directories. The first build uses Search's v0.2.0 pin. The second
uses the same Search source with the candidate version and digest in its
isolated fixture. Each build takes one SDK ZIP. The release payload contains
five ZIPs, the retained llama.cpp corresponding source archive, and a single
`SHA256SUMS` file. Rechecking an assembled payload verifies every existing
checksum against the same bytes.

The `sdk-dependency-table-<attempt>` Actions artifact contains
`dependency-table.json`. Each profile records the exact source SHA, package
version, producing run and attempt, archive artifact ID, archive and manifest
SHA-256 digests, byte length, and capability flags. Download the recorded
Actions artifact with access to that run, extract the named SDK ZIP from the
outer Actions archive, and verify its SHA-256. Use the resulting ZIP as the
immutable candidate input while the hosted artifact is available. The table
is separate from the SDK ZIPs so each digest refers to the actual hosted bytes.
Once released, use the corresponding versioned release URL and verified digest.

For a local native Linux candidate, run
`python3 -B -m ci.build --mode candidate --version 0.3.0 --revision "$(git rev-parse HEAD)"`
from the SDK repository. Set `CC` and `CXX` to the pinned Dyne tools and add
`--musl --work <fresh-dir>` for a static candidate. Use Xcode and native
OpenSSL on macOS, or an x64 MSVC developer environment and the pinned Vulkan
build tools on Windows. The clean consumer executables run outside the source
tree with a Python-free `PATH`. No candidate verification uses model weights.

## Corresponding source and release versions

GitHub provides the SDK source under **Source code** for the release tag.
The release retains the pinned `llama.cpp-b12169.tar.gz` corresponding source
asset. The exact [whisper.cpp source archive](https://codeload.github.com/ggml-org/whisper.cpp/tar.gz/96ec4d9823e9d0211944172da35f9f29134af990)
and the [SentencePiece source archive](https://files.pythonhosted.org/packages/source/s/sentencepiece/sentencepiece-0.2.1.tar.gz)
are linked with their pinned digests in the SDK [source map](provenance.md)
and [CPU inference build instructions](cpu-inference.md). The source map
also records curl, JSON and the SDK's build-time adaptations. Source archives
are for corresponding source and SDK rebuilds. Linking a released SDK uses
its single binary ZIP and the documented platform prerequisites.

The first release is `0.1.0`. After that, breaking Conventional Commits bump
major, `feat` bumps minor, and `fix` or `perf` bumps patch. Main commits with no
bump skip the release build. Documentation-only pushes are excluded. The
separate changed-main nightly uses its existing pinned text fixtures.

For host ONNX Runtime coexistence, supply a pinned E5 INT8 fixture and set
`PLANB_TEST_HOST_ORT` and `PLANB_TEST_HOST_ORT_INCLUDE` at configuration to the
separate architecture-matching ONNX Runtime 1.21.0 binary and headers. The
`ai.installed-consumer` CTest runs `ai.distribution-host-ort-coexistence` using
the installed 1.32.0 runtime at its relocated path.
