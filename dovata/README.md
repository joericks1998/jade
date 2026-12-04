# `dovata/`

## Purpose

dovata is Jade's model memory layer: a Rust library that reads a model's GGUF file, binds its layout and plans where every tensor lives on a target machine. It is also the one process per user that holds models in memory, and the compiler reads that process's records at build time so a compiled program can map a model's memory and run its own kernels on it; dovata never runs a model's math. It has its own version in `Cargo.toml` and its own releases, tagged `dovata-v<version>`, and each capability under `src/` that can be compiled out sits behind a cargo feature, all on by default.

## Dependencies

- Rust and a C compiler: `ring`, which `ureq` uses for HTTPS, compiles a little C. dovata needs no LLVM.
- `serde`, `serde_json` with `float_roundtrip`, and `toml`: plans and run directory records as JSON, read back exactly, and layout files as TOML.
- `sha2`: hashes each GGUF part's header and the plan's table.
- `hf-hub` 0.4.3 over `ureq`, behind `hf-hub`: downloads models from the Hugging Face Hub with no tokio.
- `ureq` 2, behind `quantize`: downloads llama.cpp's release for `dovata setup` and dovata's releases for `dovata upgrade`.
- llama.cpp's `llama-quantize`: the one pinned build `dovata setup` installs into `~/.dovata/llama.cpp`, run only when a model is quantized; nothing of llama.cpp is compiled or linked.
- `tokenizers` 0.23 with `fancy-regex`, behind `tokenize`: runs a model's `tokenizer.json`.
- `minijinja` and `minijinja-contrib`, behind `template`: render chat templates.
- `libc`, Unix only, behind `host`: memory mapping, shared memory and signals for the process.
- `objc2-metal`, macOS only, behind `machine`: Metal's memory limits.
- NVIDIA's driver, `libcuda.so.1`: opened at run time when a model goes in VRAM.

## Files

- `Cargo.toml`: the `dovata` package, its version, the `gguf-inspect` and `dovata` programs, the `host-process` test, and the features `moe`, `quantize`, `hf-hub`, `machine`, `host`, `tokenize` and `template`.
- `install.sh`: installs the newest released `dovata` and `gguf-inspect` for Apple Silicon macOS or x86_64 Linux, checked against the release's `checksums.txt`, then runs `dovata setup`, and on Linux `sudo dovata setup huge-pages`; `DOVATA_INSTALL_DIR` picks the directory, `/usr/local/bin` by default.
- `.gitignore`: build output, model files and local state.
- `docs/layout-format.md`: the layout file format, every symbol and op a layout may use, and how to add an architecture.
- `docs/moe-expert-offload.md`: the design of the 2.x MoE expert pager.
- `src/lib.rs`: declares the capability modules.
- [`src/gguf/`](src/gguf/README.md): the GGUF header reader and writer, and the `gguf-inspect` program.
- [`src/load/`](src/load/README.md): preflight, which refuses a file that cannot be planned, and `Model`, which treats a split GGUF as one model.
- [`src/hf_hub/`](src/hf_hub/README.md): gets one model's GGUF files from a local path or the Hugging Face Hub.
- [`src/quantize/`](src/quantize/README.md): quantizes a GGUF with `llama-quantize`, and installs the llama.cpp build that holds it.
- [`src/layout/`](src/layout/README.md): each supported architecture's compute graph as data in ggml's op names, and the binder that resolves one against a model.
- [`src/target/`](src/target/README.md): the machine a plan is for and its kinds of memory.
- [`src/window/`](src/window/README.md): splits a mapped model file into page-aligned windows no larger than one GPU buffer.
- [`src/arena/`](src/arena/README.md): packs a step's short-lived tensors into shared memory.
- [`src/memplan/`](src/memplan/README.md): the planner, which gives every tensor a region and offset on one target.
- [`src/repack/`](src/repack/README.md): weight layouts the GPU kernels read better than GGUF's, and the lossless repacking into them.
- [`src/tokenize/`](src/tokenize/README.md): finds and checks a model's `tokenizer.json` for its plan, and runs it.
- [`src/template/`](src/template/README.md): the Jinja environment chat templates render in, and each model's turn format.
- [`src/moe/`](src/moe/README.md): ranks each MoE layer's experts by use.
- [`src/machine/`](src/machine/README.md): the current machine's memory, GPUs and their use.
- [`src/host/`](src/host/README.md): the dovata process, and the library calls that start it, read its records, map models and stop it.
- [`src/cli/`](src/cli/README.md): the `dovata` program.
- [`src/chat_template/`](src/chat_template/README.md): `dovata-chat-template`, an optional crate that builds prompts from a GGUF's chat template.
- [`src/refback/`](src/refback/README.md): `refback`, the test-only crate that sets up a plan's memory for real and checks every tensor.

## Build and test

```sh
cargo build -p dovata                                    # from the repo root; a bare cargo build is the compiler
cargo run -p dovata --bin dovata -- setup                # llama.cpp, for the quantize tests
cargo test -p dovata -p dovata-chat-template -p refback
cargo test -p dovata --lib --no-default-features         # every capability compiled out
cargo test -p dovata --test host-process                 # the real program, a model added, mapped and stopped
cargo test -p refback --features metal                   # on a Mac
cargo clippy -p dovata -p dovata-chat-template -p refback --all-targets  # no cargo fmt: dovata is not rustfmt-formatted
cargo run -p dovata --bin gguf-inspect -- /path/to/model.gguf
cargo run -p dovata --bin dovata -- plan /path/to/model.gguf

# Install the newest release
curl -fsSL https://jadelang.org/dovata/install.sh | sh
dovata upgrade                                           # later, over the installed one
```

## Who uses it

- `compiler/`: takes dovata with default features off and calls `host::connect` and the record readers to find the model a prompt runs and its plan, in `compiler/src/infer/` and `compiler/src/codegen/infer/`.
- `dovata-ci.yml`: builds, tests and lints dovata, `dovata-chat-template` and `refback` on Linux and macOS, and tags a release when the version is new.
- `dovata-release.yml`: builds and publishes `dovata` and `gguf-inspect`.
- `ci.yml`: runs the compiler's checks when dovata's library changes.
- `deploy-docs.yml`: copies `install.sh` to `https://jadelang.org/dovata/install.sh`.
