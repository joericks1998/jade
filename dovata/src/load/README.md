# `dovata/src/load/`

## Purpose

load reads a model file's header, refuses one that cannot be planned, gathers the parts of a split model into one `Model`, and reads the model's shape; everything else in dovata starts from what it returns. It is the policy above `gguf/`, whose reader reports what any file says, even a truncated one: preflight reads at most `HEADER_BUDGET`, 64 MB, and checks the keys llama.cpp requires and that the tensor index is complete, and `Model` checks that the later parts of a split model belong to the first without ever merging them, so each tensor keeps its part and its offset in that part's file. The checks take byte slices, so they are tested on any machine against synthetic GGUF headers built by `preflight::tests::header` and `header_with`.

## Dependencies

- `gguf/`: the GGUF reader, its `Gguf`, `TensorInfo` and `Split`.
- `sha2`: the SHA-256 of each part's header, recorded in `PartIdentity` so a program can refuse a file other than the one its plan was made from.

## Files

- `mod.rs`: re-exports `KvType`, `ModelDims`, `Model`, `PartIdentity`, `TensorRef` and `Preflight`.
- `preflight.rs`: `Preflight`, which reads the header, refuses missing required keys, a cut-off tensor index or a later part of a split model, and reports through `ctx_exceeds_native` a context longer than the model's `<arch>.context_length`; `HEADER_BUDGET`; and the shared test header builders.
- `model.rs`: `Model`, opened from a first part with `open`, which finds the others by llama.cpp's `-00001-of-00003` naming rule, from a list of files with `from_parts`, or from header bytes with `from_headers` for tests; `PartIdentity`, `TensorRef` and `split_paths`.
- `dims.rs`: `ModelDims`, the model's shape read from keys namespaced by `general.architecture`, with `kv_bytes_per_token`, which prices keys and values by their own types in whole numbers through `kv_elem_bytes_x32`; and `KvType`, the KV cache element types under the names llama.cpp's `--cache-type-k` takes.

## Build and test

```sh
cargo test -p dovata -p dovata-chat-template -p refback
cargo clippy -p dovata -p dovata-chat-template -p refback --all-targets
```

## Who uses it

- `layout/`: binds a layout's symbols to a `Model`'s tensors and dims.
- `memplan/`: plans a `Model`'s tensors and sizes its KV cache from `ModelDims`.
- `hf_hub/`: opens a downloaded model with `Model::from_parts` and finds split parts with `split_paths`.
- `quantize/`: opens the input model and its parts.
- `tokenize/`: `describe` takes a `Model`.
- `host/` and `cli/`: open each model that is planned or added; `cli/plan.rs` parses `--kv`, `--kv-k` and `--kv-v` with `KvType`.
- `chat_template/` (`dovata-chat-template`): reads a header within `HEADER_BUDGET`.
- `refback/`: checks each part against `PartIdentity` and plans with `KvType` and `Model`.
