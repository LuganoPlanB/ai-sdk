# Shared model storage

Use the C++20 `<planb/models.hpp>` API from `PlanB::Models`. The library
uses Windows CNG for SHA-256 on Windows and
OpenSSL Crypto for the portable build. Point `CMAKE_PREFIX_PATH` at the
installed SDK prefix when configuring your application.

```cmake
find_package(PlanBAI CONFIG REQUIRED COMPONENTS Models)
target_link_libraries(my_client PRIVATE PlanB::Models)
```

The full SDK includes `PlanB::Models` and links it through `PlanB::AI`. To
install only model storage and its headers from source, configure with
`-DPLANB_AI_MODELS_ONLY=ON`, then build and install into a fresh prefix.

Give `resolve_model` a trusted manifest with a full lowercase Hub commit ID
and each file's portable relative name, byte count and lowercase SHA-256.
The result contains verified canonical paths in manifest order. File names
use ASCII letters, digits, hyphens, underscores and dots within path components,
joined with `/`. Native selection and storage paths support Unicode.

An explicit path is authoritative. Select a file for a single-file model
or a directory for a complete set. Otherwise the resolver checks the
configured shared registry, then the pinned Hub snapshot. Both use
`models--owner--name/snapshots/<commit>/`. The registry can also hold
additional disjoint selections from the same commit, each in its own
directory under `models--owner--name/.planb-selections/<commit>/`.
Resolution verifies all requested files in a single directory. A complete pinned snapshot
that fails integrity checking reports an error. For a missing Hub snapshot,
the resolver can reuse a digest-named blob for a single-file manifest, or
a complete older snapshot, after checking every expected byte count and
digest. It reports the actual snapshot revision when known. A ref or blob
name by itself establishes no integrity.

For an exact Hub selector, use `resolve_hub_model` with its default
`HubSnapshotPolicy::pinned_only`. It checks the specified Hub snapshot
directly. A caller selecting a default model can opt into
`allow_verified_older` to reuse an identical verified blob or older snapshot.
Applications can check a local legacy export with `complete_model_export` or
find one in a Hub repository with `find_hub_export`. Supply the required
relative file names. Hub discovery tries the portable `refs/main` target first
and then the newest complete snapshot. Symlinked files in Hub snapshots must
resolve within the repository. Legacy checks establish that all required
regular files are readable. Use a digest manifest when verifying pinned
bytes.

The Windows registry defaults to `%LOCALAPPDATA%/local-ai/models`. On Linux
it defaults to `$XDG_DATA_HOME/local-ai/models` or
`$HOME/.local/share/local-ai/models`. The Hub precedence is an explicit
override, `HF_HUB_CACHE`, `HUGGINGFACE_HUB_CACHE`, `HF_HOME/hub`, then
`.cache/huggingface/hub` in the user's home. Windows uses `USERPROFILE`, then
`HOMEDRIVE` plus `HOMEPATH`. POSIX uses `HOME`, then the process account's
home directory. Use `model_storage` for
defaults and configure explicit roots when applications share storage.
Resolution only reads local files. It does not create, copy or alter weights.
Treat its paths as local files that must stay stable from verification through
use. A cache miss tells callers to select or import a pinned file set.

`compiled_cache` returns the provider's directory below the separate
`local-ai/compiled` root by default. Keep application-owned indexes in your
application's data directory and manage their lifetime separately from weights
and provider state.

## Import and acquisition

Put the model's applicable license and attribution text in the manifest
`notice` before offering installation. Display the notice to the user before
requesting download consent. `import_model` takes an explicit local file or
directory and verifies both the selected input and the staged copy. It works
offline. The registry publishes the license text as `.planb-notice.txt` alongside
the verified weights.

`acquire_model` first tries to reuse verified local data. On a cache miss the
SDK fetches the exact manifest files from the pinned Hugging Face revision over
native HTTPS after the caller passes `DownloadConsent::granted`. Turning on
`offline`, `HF_HUB_OFFLINE` or `TRANSFORMERS_OFFLINE` prevents acquisition and
returns local remediation for a miss. `hub_offline` combines these settings for
all callers. A true value in either variable keeps the operation offline.
An explicit bearer token takes precedence over `HF_TOKEN`, then
`HUGGINGFACE_HUB_TOKEN`. `hub_token` resolves the two environment variables.
The optional credential goes to the Hugging Face origin only and is omitted
from progress, notices and diagnostics.

The default acquisition destination is the SDK registry. Select
`ModelDestination::hub` to acquire the exact pinned file set under the
existing Hub `models--owner--name/snapshots/<commit>/` layout. Pass
`publish_hub_main = true` only when the pinned manifest represents the
repository's main ref. The SDK writes the ref atomically after verifying and
publishing every requested file. An offline cache hit reads the verified set
in place. Legacy export callers can pass one manifest containing their full
file set, with one byte count and SHA-256 per file.

Hub writers use the same persistent `.native-download.lock` as legacy
Transcribe. Interrupted prefixes stay under `.planb-downloads` inside the
repository and resume using a validated byte range. If the server ignores
the range, the file starts again at zero. Integrity failures discard the
bad staged file. All requested files are verified before any publication.
A new revision is published with one directory rename. Extending an existing
revision preserves its verified files and publishes only missing files.

The shared registry must be separate from the Hub and compiled-state directories.
Installs of the same revision coordinate through an OS file lock. The installer
checks available space, bounds transfer by the manifest byte counts, verifies
SHA-256 for the complete file set and publishes the snapshot with a single
directory rename. The first selection keeps the original snapshot path.
Later disjoint selections have their own directory and license notice. An
already verified selection is reused in place. The installer refuses a new
selection with paths that overlap a published set, including case aliases
and file/directory conflicts. Failed or cancelled operations
remove their staging directory. A process killed during staging can leave an
inert `.planb-partial-*` directory. Resolve and acquisition never load from it.
Keep lock files in place so multiple applications coordinate on the same entry.

`ModelInstallOptions` accepts a stop token and a progress observer. The observer
receives phase changes and throttled byte counts for the pinned file set. Observer
exceptions are ignored. Request cancellation through the stop token. An active
transfer checks for cancellation while waiting for network data. When a server
ignores a saved byte range, the byte count resets for that file's next attempt.
Keep the shared registry outside application installation paths
so removing an app or its provider state preserves reusable snapshots.

Cache semantics reference `native/models.cpp`, `native/hub_download.cpp`
and the pinned GGML resolution path in `native/ggml_models.cpp` from Local AI
Transcribe at `26503a2` (GNU Affero General Public License version 3, see that
repository's `NOTICE.txt`). The implementation contains no Transcribe source
or model files. Model licenses and notices come from the respective model owners.
