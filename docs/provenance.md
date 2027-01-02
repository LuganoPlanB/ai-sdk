# Source mapping

The standalone SDK was extracted from `LuganoPlanB/search-sdk` at
`ce0fb2d59758ce6710824d5df8c6fd1cfe5c25bd`, the `v0.1.0` base. The original
AI-only build was selected with `PLANB_BUILD_SEARCH=OFF`.

| Source paths | SDK destination |
| --- | --- |
| `CMakeLists.txt` AI-only setup and test registration | `CMakeLists.txt` |
| `CMakePresets.json`, `cmake/llm*.cmake`, `cmake/version.cmake`, `cmake/ort_runtime_pin.hpp.in` | Same paths |
| `cmake/PlanBLLMConfig.cmake.in` | `cmake/PlanBAIConfig.cmake.in` |
| `include/planb/{commands.h,llm.h,llm.hpp,models.hpp}` | Same paths |
| `src/{botpsy,commands,e5,llm_*,mmarco,model*,openvino_session,ort_cpu,provider_selection,utf8,xlmr}.*` | Same paths |
| `tests/{e5*,llm_c_api.c,mmarco*,model_acquisition.cpp,models.cpp,ort_cpu.cpp,providers.cpp}`, `tests/fixtures/{e5-*,mmarco-*}` | Same paths |
| `tests/installed.cmake.in`, `tests/installed/CMakeLists.txt` AI consumer | Same paths |
| AI parser assertions from `tests/query_commands.cpp` | `tests/query_commands.cpp`; Search retains its predicate integration assertions |
| `tests/distribution/cpu.cpp` and its registrations in `tests/distribution/CMakeLists.txt` | `tests/distribution/cpu.cpp` and `tests/installed/CMakeLists.txt` |
| `docs/{command-filters,cpu-inference,model-storage}.md`, `LICENSE`, `NOTICE` | Same paths |
| `ci/build.py`, `ci/musl.sh`, `ci/windows.cmd`, `ci/{test-packaging,verify-release}.py`, `cmake/sdk-{zip,lock}.cmake*`, `.github/workflows/{checks,nightly,release}.yml` | Adapted `ci/{build,inputs,package,release,test_package}.py`, `ci/windows.cmd`, `cmake/ai-{manifest,package}.cmake*` and AI SDK workflows |

The existing dependency and model pins remain in the build scripts, model
manifests and backend source. The install includes the enabled backends’
third-party licenses. The original copyright and SPDX declarations are retained.

The SDK moved its original ONNX runtime setup from `src/ort_cpu.cpp` into
`src/onnx_session.cpp`. The external-data checks and synthetic fixture builder
use public field numbers from the [ONNX protobuf schema](https://github.com/onnx/onnx/blob/v1.21.0/onnx/onnx.proto).

The standalone OpenVINO selection policy and GenAI probe are SDK implementations.
They use the matched native bundle identified by Local AI Transcribe's
`cmake/NativeSDK.cmake` at `26503a2` as a compatibility reference. The GenAI
probe verifies the native archive before configuration and computes its
individual runtime member pins from those verified bytes. It ships no Intel
runtime libraries. [OpenVINO GenAI source](https://github.com/openvinotoolkit/openvino.genai/tree/2026.5.1.0)

| x64 SDK bundle | SHA-256 | oneTBB version |
| --- | --- | --- |
| `openvino_genai_ubuntu24_2026.5.1.0_x86_64.tar.gz` | `82448ac2dd1f89af7e69eb53885ef176ca3aae59e2c23d875fa23271116577b3` | 2021.13.1 |
| `openvino_genai_windows_2026.5.1.0_x86_64.zip` | `2b256746069443dacf4e90437ee824a6f0ae2a0ff691fefdda20f4df23aa3b64` | 2021.13.3 |

Both bundles identify OpenVINO 2026.5.1, including the Intel device plugins,
and GenAI 2026.5.1.0. The native tokenizers extension is identified by its
member digest in each matching archive. [Tokenizers 2026.5.1.0 source](https://github.com/openvinotoolkit/openvino_tokenizers/releases/tag/2026.5.1.0)

The Hub transport links the unmodified curl 8.24.0 source archive.
Its SHA-256 is `fc2186817a3966cc99567da5d7284bcd5ed0538d654a634f666ebeeeebe4b174`.
The original curl license is installed under `share/planb-ai-sdk/curl/LICENSE`.
[curl source archive](https://curl.se/download/curl-8.24.0.tar.xz)

The optional whisper.cpp adapter uses [whisper.cpp v1.9.6](
https://github.com/ggml-org/whisper.cpp/tree/96ec4d9823e9d0211944172da35f9f29134af990)
at commit `96ec4d9823e9d0211944172da35f9f29134af990` with source archive SHA-256
`4d46e659151f31535b3947e322a58b0c604d3cbe93dfb284294e989a19d25ad7`.
The build applies SDK changes to refuse failed explicit GPU initialization,
disable external GGML plugin loading, and guard driverless Windows Vulkan
registration. The MIT license ships under `share/planb-ai-sdk/whisper.cpp`.
The SDK adapter submits normalized windows with zero backend offset and duration.
The pinned upstream offset advisory remains unresolved.

GenAI Whisper uses [nlohmann/json 3.12.0](
https://github.com/nlohmann/json/tree/v3.12.0) from source archive SHA-256
`4b92eb0c06d10683f7447ce9406cb97cd4b453be18d7279320f7b2f025c10187`.
The MIT license ships under `share/planb-ai-sdk/nlohmann-json`.
