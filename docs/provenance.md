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

The Hub transport links the unmodified curl 8.24.0 source archive.
Its SHA-256 is `fc2186817a3966cc99567da5d7284bcd5ed0538d654a634f666ebeeeebe4b174`.
The original curl license is installed under `share/planb-ai-sdk/curl/LICENSE`.
[curl source archive](https://curl.se/download/curl-8.24.0.tar.xz)
