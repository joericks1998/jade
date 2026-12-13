# `dovata/src/layout/`

## Purpose

A layout is one model architecture's forward step written as data: a TOML file of the weights it expects, the state it declares and the ggml ops one step runs, translated line by line from llama.cpp's graph code at a pinned commit. `Layout::bind` binds a layout to a model's GGUF header into a `BoundGraph` with every tensor's concrete shape, type and size, and refuses anything that does not match. The planner places the bound graph's tensors and the compiler generates one kernel per op, so a layout is the contract between dovata and the kernels, and a new architecture needs a new layout, with Rust changes only for a new op or symbol.

## Dependencies

- `toml`, `serde`: reading layout files, and the bound graph's parameters in the plan's JSON.
- `load/`: the `Model` a layout binds to, and `KvType` for the KV cache types in `BindOptions`.
- `gguf/`: the hparams symbols read, and `ggml_type_layout` for every byte size.

## Files

- `mod.rs`: `SUPPORTED`, `builtin`, which panics if a built-in layout fails to parse, `for_model`, which takes a caller's layout only when its `arch` matches the model's, and `LayoutError`.
- `format.rs`: `Layout`, `SCHEMA_VERSION` and `Layout::from_toml`, which reports each mistake with its place in the file.
- `expr.rs`: the expression language dims, parameters and `when` conditions are written in.
- `symbols.rs`: `SYMBOLS`, the names expressions may use, each reading a GGUF key or a bind option; [`docs/layout-format.md`](../../docs/layout-format.md) lists them.
- `ops.rs`: the ops a layout may use, with their ggml enum, their parameters and the shape rule ported from each op's constructor in `ggml.c`; [`docs/layout-format.md`](../../docs/layout-format.md) lists them.
- `bind.rs`: `Layout::bind` and the bound types `BindOptions`, `BoundGraph`, `BoundOp`, `BoundTensor`, `TensorId`, `TensorKind` and `Param`.
- `builtin/`: the built-in layouts, one `<arch>.layout.toml` each for `llama`, `llama4`, `qwen2`, `qwen3`, `qwen3moe`, `deepseek2`, `nemotron`, `nemotron_h`, `nemotron_h_moe` and `deci`, compiled in with `include_str!`.
- `ggml-ops.txt`: ggml's graph node types, copied from `ggml.h` at the pinned llama.cpp commit; every layout op is checked against it.
- `testutil.rs`: synthetic GGUF headers for each built-in architecture, following its `load_arch_tensors`, so every layout binds with no model file; `memplan/`'s tests use them too.
- `tests.rs`: tests that read and bind the layouts, including one that `docs/layout-format.md` names every symbol and op in backticks, and `a_real_header_binds_its_builtin_layout`.

## Build and test

```sh
cargo test -p dovata -p dovata-chat-template -p refback
cargo clippy -p dovata -p dovata-chat-template -p refback --all-targets

# Bind a real model, from a GGUF file or its first 25 MB
DOVATA_TEST_HEADER=<file> cargo test -p dovata --lib a_real_header -- --nocapture
```

## Who uses it

- `memplan/`: takes a layout and a `BindOptions`, binds it, and places the `BoundGraph`'s tensors.
- `cli/plan.rs` and `host/server.rs`: `for_model` picks the layout for `dovata plan` and for each model the process adds, or takes the caller's.
- `gguf/main.rs`: `gguf-inspect` says whether a file's architecture has a built-in layout, and lists `SUPPORTED`.
- `refback/`: plans with `for_model`.
- `compiler/src/infer/plan.rs`: reads each step op's `Param` values from the plan.
