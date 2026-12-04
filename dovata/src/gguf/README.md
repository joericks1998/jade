# `dovata/src/gguf/`

## Purpose

gguf reads a GGUF model file's header, its typed metadata and its tensor index, with no llama.cpp, no GPU and no tensor data, and holds `ggml_type_layout`, the table of each `ggml_type`'s block size that every tensor's byte size comes from. Everything dovata decides about a model starts here: `load/` vets and opens models through it, and the planner and layout binder read tensor names, shapes, types and file offsets from what it parses. It also writes small GGUF files for test fixtures, and is the library behind the `gguf-inspect` program.

## Dependencies

- `layout/`: `gguf-inspect` says whether the file's architecture has a built-in layout.

## Files

- `mod.rs`: `Gguf::parse` over a byte slice, with `Value` for metadata, `TensorInfo` for the index, `Split` for the parts of a split model, `Report`, which lists the keys llama.cpp needs that the file lacks, and `ggml_type_name` and `ggml_type_layout`. Every read is bounds-checked, and a header cut short inside the tensor index still parses, with `Gguf::truncated` set.
- `write.rs`: `Writer`, a GGUF v3 writer for test fixtures that works out each tensor's aligned offset itself; its output round-trips through `parse`.
- `main.rs`: the `gguf-inspect` program. It reads at most the first 64 MB of a file and prints its architecture, hyperparameters, quantization mix, split keys and layout support; `--all` prints every metadata key. It exits 0 when no required key is missing, 1 when one is or the file cannot be read, and 2 with no path.
- `sample-qwen3-coder-30b.txt`: real `gguf-inspect` output for Qwen3-Coder-30B at Q4_K_M, from the first 40 MB of the file.

## Build and test

```sh
cargo test -p dovata
cargo run -p dovata --bin gguf-inspect -- /path/to/model.gguf
cargo run -p dovata --bin gguf-inspect -- /path/to/model.gguf --all
```

## Who uses it

- [`load/`](../load/README.md): preflight checks every model's header, and `Model` gathers the parts of a split file; the planner and layout binder read tensors through it.
- `layout/`, `tokenize/` and `hf_hub/`: read metadata, the vocabulary, and a split model's part count.
- `quantize/`, `host/tests.rs`, `host/process_test.rs` and `refback`: write fixture models with `Writer`; `quantize/` checks sizes against `ggml_type_layout`.
- `dovata-chat-template`: reads the chat template and vocabulary from a GGUF.
- `dovata-release.yml`: builds and ships `gguf-inspect` beside `dovata`.
