# Security policy

## Supported versions

Tetanus is a research project. Security fixes target the current `main` branch. Older commits are kept for research reproducibility and receive no backports.

## Reporting a vulnerability

Use [GitHub private vulnerability reporting](https://github.com/thomasmmarshall/tetanus/security/advisories/new). Include the Tetanus commit, macOS and hardware details, and the affected model ID and revision or llama.cpp version where relevant. Describe the impact and include the smallest reproducible example using synthetic data. Share sensitive details only through the private report. Keep credentials, private inputs, model weights and raw local traces out of reports.

Maintainers will triage reports privately and coordinate disclosure with the reporter. If the issue belongs to a dependency, coordinate with that project's maintainers before public disclosure. Keep vulnerability details private until maintainers and the reporter agree on publication.

## Native CLI chat vocabulary

Use a trusted local Clang, pkg-config, llama.cpp 1.2.0 and GGML 1.4.0,
including their environment, dynamic libraries and temporary directory.
The CLI compiles the embedded C helper privately at runtime and sends
text over a local socket. The helper receives a duplicate of the verified
model descriptor and shares its cursor. Keep the file stable throughout
verification and use. The helper loads only the vocabulary and creates
no inference context. Its version checks do not authenticate local software.

## Study 002 native generation

The [Study 002 live adapter](experiments/002/live/protocol.md) compiles a local dynamic library with Clang and loads that library and its native dependencies into Python. They execute with your account's permissions. Use a trusted checkout, Python, `PATH`, Clang, `pkg-config`, llama.cpp and GGML installations, headers, dynamic libraries, backend plugins and process environment. Build in a private directory and pass the absolute path of your own build output. Version and build checks establish the expected versions for research reproducibility. The runtime still depends on a trusted installation.

Use verified checkpoints from a trusted model directory. The adapter loads the verified open model descriptor, checks the loaded template against the pinned fingerprint and maps the model for the session. Keep the file stable through verification, mapping and execution. Keep raw diagnostics and traces in ignored local storage.

The vocabulary-only inspection loads the same trusted native library into Python and parses the verified GGUF metadata and vocabulary. It selects no device and skips model tensors and context allocation. Keep the same checkout, toolchain, dependency and file trust boundaries for this inspection.

## Native inference and replay

The native picker option, `tetanus chat` and `tetanus replay` require the
pinned Qwen3 1.7B checkpoint. They hash the loaded bytes with macOS
CommonCrypto SHA-256 and compare the digest and size with the embedded
manifest before passing those bytes to the Metal engine. Keep the file and
its directory trusted and stable. Chat retains the conversation in memory
and sends it to the local vocabulary helper on each turn. Reset discards
the active history without guaranteeing memory erasure. Native chat filters
terminal control characters other than tabs and newlines. Treat generated
text as untrusted. Replay consumes IDs directly and prints IDs and timings.

## Model provenance and local execution

The optional `scripts/tetanus` development symlink builds and runs the local checkout with your privileges on each invocation. Trust the working tree, including uncommitted changes, its parent directories, build configuration, dependencies, toolchain and environment. Review updates before launching. Avoid using this checkout for untrusted pull requests.

- Use [the model lock](experiments/baseline-models.lock) for pinned source revisions, filenames, sizes and SHA-256 hashes. Run `scripts/models fetch` or `scripts/models verify` from the repository root before use. Keep the same absolute `TETANUS_MODELS_DIR` for verification, inspection, chat and benchmarking if you override the default. The picker, inspector and benchmark launcher check file sizes. The inspector parses bounded GGUF metadata directly. Run the verification script for content hashes. A matching hash confirms the file matches the manifest. Use model publishers you trust.
- The [Study 002 preflight](experiments/002/preflight/protocol.md) uses its [candidate lock](experiments/002/candidates.lock) for the two fixed-mode 4B checkpoints. It checks the length and SHA-256 of an opened regular GGUF file and rejects a symlink at the checkpoint filename. The optional Darwin verification mode disables read caching on that descriptor during hashing and restores normal caching before returning it. A cache-control failure aborts verification. Load via the same verified stream. The preflight checks the loaded chat template bytes against the matching converter revision's pinned hash before preparing requests. Use a trusted checkout and model directory, and keep the file stable through verification, loading and use.
- The [Study 002 token inventory](experiments/002/inventory.md) opens the verified descriptor through the native vocabulary-only path and retains runtime diagnostics in a new private local directory. Trust the checkout, model directory, native libraries and toolchain. The inventory has no inference approval authority.
- Chat and inference benchmarks launch `llama-cli` and `llama-bench` from your `PATH` with `--offline`. Use trusted executables and a trusted model directory, including when setting `TETANUS_MODELS_DIR`. The subprocesses run with your account's permissions. Offline mode provides no OS sandbox. Model fetching accesses the network separately.
- The macOS benchmark monitor samples system conditions and can stop its own child process. It cannot enforce a hard memory cap. The interactive chat process has no benchmark monitor. Avoid oversized models when the machine is under load.
- The Study 001 pilot starts a trusted offline `llama-server` on ephemeral IPv4 loopback with a random per-process API key and no web UI. Use a trusted local machine and environment. It verifies the selected file against the lock before loading. Model commands go only to the Rust virtual dispatcher. The runner and server retain host privileges. Redirect diagnostics to ignored local storage.
- Tetanus filters terminal control characters from llama-cli stdout in formatted and plain chat. `TETANUS_CHAT_NATIVE=1` hands terminal I/O directly to llama-cli. Treat model output as untrusted text. Use synthetic inputs and keep transcripts, raw diagnostics and local traces out of Git. Review aggregate results and any other artifacts before publication.
- The Phase 2B example runs from the checked-in shell script with your account's permissions. Its documentation check compares the protocol as text. Run repository checks from a trusted checkout.

- The Qwen3 GGUF parity experiment verifies the manifest length and SHA-256 on its opened input before loading weights. Use a trusted checkout, macOS CommonCrypto, Python/PyTorch and GGML shared library. The experiment runs them with your account's privileges. Keep the GGUF file stable during the run and store raw traces under the ignored `runs/` directory.

- The E01 replay adapter compiles local code with Clang and runs the binary with your account’s permissions. Use a trusted checkout, Homebrew installation and package receipts, `clang`, `pkg-config`, and ambient environment, headers and shared libraries. The launcher verifies the size and SHA-256 of an open GGUF descriptor and passes that same descriptor to the child. Use a trusted model directory and keep the file stable through mapping and execution. Store receipts and diagnostics in ignored local storage.
- The offline E05 calibration and embedding generators check the exact local Homebrew GGML 1.4.0 library path and SHA-256 before loading it to decode synthetic rows. Use a trusted local installation and filesystem, including its dependencies. The generators run with your account's privileges. Each opt-in Metal test checks the fixed SHA-256 of a bounded local fixture archive using macOS `/usr/bin/shasum` before GPU upload. It does not load the GGML library. Keep archives and raw output local. [Calibration protocol](experiments/engine/e05/float-calibration.md)
- The E00 supervisor starts the local E01 adapter and its native child with your account's permissions. Use a trusted checkout, Python, Git, macOS system tools and inherited environment, in addition to the E01 toolchain. The supervisor uses process groups to stop its children on SIGTERM, keyboard interruption or timeout. Run only in an authorized physical-host slot. Use a trusted, new local output directory and keep the GGUF stable for the entire series. Provenance files contain local paths, toolchain details, binaries' hashes and machine configuration. Keep these files and raw logs local.

- The pinned first-token harness builds a trusted local release test and verifies the size and SHA-256 of the exact in-memory bytes before parsing or decoding them. Keep the model directory, checkout, compiler, Python and macOS system tools trusted. The worker runs with host privileges and holds a full checkpoint in memory. The archived reference and its verification receipt are trusted local inputs. Keep raw logits, activations, provenance, build output and resource diagnostics under ignored local `runs/` storage.

### Study 002 launch receipts

Only run the reviewed launcher from a private, clean checkout with trusted
local models, tools, Python imports, dynamic libraries and environment. Keep
the ignored runs directory and its ancestors under your control. Preflight
builds executable code in a private directory. Generation loads that exact
shim after checking the separately approved receipt digest and local package
inventory. A matching hash identifies bytes. It cannot authenticate the
operator or protect against concurrent changes to files or loader settings.
Keep inputs and dependencies stable between phases. Never accept another
party's run directory, shim, receipt or worker connection. Local process
messages use Python serialization and assume trusted workers. Keep process
logs, token fingerprints, per-case events and raw outcomes private.
