# PlanB AI SDK

PlanB AI SDK provides local model storage, embeddings, reranking, optional
BotPsy query filters and optional Whisper transcription. Its text library
supports C and C++20 consumers.

```sh
cmake -S . -B build/native -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/native
ctest --test-dir build/native --no-tests=error --output-on-failure
cmake --install build/native --prefix "$PWD/build/prefix"
```

On Linux, build and consume the SDK with the OpenSSL SSL and Crypto development libraries.
Point CMake at the install prefix with `CMAKE_PREFIX_PATH` when configuring a consumer.

```cmake
find_package(PlanBAI 0.2.0 CONFIG REQUIRED)
target_link_libraries(my_client PRIVATE PlanB::LLM)
```

The text and model headers include `planb/llm.h`, `planb/llm.hpp`,
`planb/models.hpp` and `planb/commands.h`. The package preserves the existing
`planb_llm_*` ABI and the `PlanB::AI` compatibility target.
The base build provides model storage and query fallback. To enable inference,
supply the pinned [CPU provider archives](docs/cpu-inference.md) or
[llama.cpp archive](docs/command-filters.md) at configure time. Applications
provide the [model files](docs/model-storage.md) separately.

Applications that only need verified model storage can link `PlanB::Models`
from the SDK or install it on its own with `-DPLANB_AI_MODELS_ONLY=ON`.
Speech clients use [`PlanB::Whisper`](docs/whisper.md) and `<planb/whisper.hpp>`
with their configured OpenVINO GenAI or whisper.cpp backend.

The SDK is GPL-3.0-or-later. See [NOTICE](NOTICE), [LICENSE](LICENSE),
and the [source mapping](docs/provenance.md). See the [release guide](docs/releases.md)
for download names, runtime locations and standalone package checks.
