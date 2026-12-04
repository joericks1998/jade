# `dovata/src/`

## Purpose

src is the source of the `dovata` package: `lib.rs` is the library, with one module folder per capability, and two of those folders also hold a program, `cli/` the `dovata` program and `gguf/main.rs` the `gguf-inspect` program, which `dovata/Cargo.toml` builds against the library. `chat_template/` and `refback/` are packages of their own in the workspace, `dovata-chat-template` and `refback`, kept beside the modules they use but not declared in `lib.rs`.

## Files

- `lib.rs`: declares the capability modules, `template` and `moe` only with their features, and tests that each feature-gated half is built under the default features.
- [`load/`](load/README.md): opens a model's GGUF for planning, refusing one that cannot be planned, and reads its shape.
- [`gguf/`](gguf/README.md): reads and writes GGUF headers, and the `gguf-inspect` program.
- [`hf_hub/`](hf_hub/README.md): turns a local path or a Hugging Face Hub link into one model's GGUF files.
- [`quantize/`](quantize/README.md): quantizes a GGUF with llama.cpp's `llama-quantize`.
- [`layout/`](layout/README.md): each supported architecture's forward step as data, and its binder.
- [`target/`](target/README.md): the machine a plan is for, as `Target`.
- [`window/`](window/README.md): splits a mapped model file into windows no larger than one GPU buffer.
- [`arena/`](arena/README.md): packs a step's short-lived tensors into one shared region.
- [`memplan/`](memplan/README.md): the planner, which gives every tensor a region and offset.
- [`repack/`](repack/README.md): the `q4_K_r` and `q6_K_r` weight layouts NVIDIA's kernels read, and the conversion into them.
- [`tokenize/`](tokenize/README.md): a model's tokenizer for its plan, and running it.
- [`template/`](template/README.md): the Jinja environment chat templates render in.
- [`moe/`](moe/README.md): each MoE layer's experts ordered by use.
- [`machine/`](machine/README.md): the current machine's memory, GPUs and their use.
- [`host/`](host/README.md): the dovata process and the library calls that start it, read its records, map models and stop it.
- [`cli/`](cli/README.md): the `dovata` program.
- [`chat_template/`](chat_template/README.md): the `dovata-chat-template` package.
- [`refback/`](refback/README.md): the test-only `refback` package.

## Build and test

```sh
cargo build -p dovata
cargo test -p dovata -p dovata-chat-template -p refback
cargo test -p dovata --lib --no-default-features   # every capability compiled out
cargo clippy -p dovata -p dovata-chat-template -p refback --all-targets   # no cargo fmt: dovata is not rustfmt-formatted
```

## Who uses it

- `dovata/Cargo.toml`: builds the library from `lib.rs`, the programs from `cli/main.rs` and `gguf/main.rs`, and the `host-process` test from `host/process_test.rs`.
- The root `Cargo.toml`: makes `chat_template/` and `refback/` workspace members.
- `compiler/`: uses the library with default features off.
- `.github/workflows/dovata-ci.yml`: builds, tests and lints this source on Linux and macOS.
