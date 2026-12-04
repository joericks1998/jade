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
- `symbols.rs`: `SYMBOLS`, the names expressions may use, each reading a GGUF key or a bind option: `n_layer`, `n_embd`, `n_head`, `n_head_kv`, `n_embd_head_k`, `n_embd_head_v`, `n_embd_k_gqa`, `n_embd_v_gqa`, `n_rot`, `n_ff`, `n_expert`, `n_expert_used`, `n_ff_exp`, `n_vocab`, `n_ctx_train`, `f_norm_rms_eps`, `f_norm_eps`, `freq_base`, `freq_scale`, `ext_factor`, `attn_factor`, `beta_fast`, `beta_slow`, `n_ctx_orig`, `n_ctx`, `n_kv`, `n_tokens`, `n_outputs`, `kv_k_quantized`, `kv_v_quantized`, `kv_k_f32`, `kv_v_f32`, `attn_rot_k`, `attn_rot_v`, `n_attn_rot_k`, `n_attn_rot_v`, `n_moe_layer_step`, `n_no_rope_layer_step`, `n_swa`, `is_swa`, `freq_base_swa`, `freq_scale_swa`, `n_ctx_swa`, `n_kv_swa`, `n_layer_dense_lead`, `q_lora_rank`, `kv_lora_rank`, `is_mla`, `n_embd_head_k_mla`, `n_embd_head_v_mla`, `n_expert_shared`, `n_expert_groups`, `n_group_used`, `expert_gating_func`, `expert_weights_norm`, `expert_weights_scale`, `f_attn_temp_scale`, `mscale`.
- `ops.rs`: the ops a layout may use, with their ggml enum (`ggml_enum`), their parameters, and the shape rule ported from each op's constructor in `ggml.c`: `add`, `sub`, `mul`, `div`, `sqr`, `sqrt`, `scale`, `clamp`, `sum_rows`, `norm`, `rms_norm`, `mul_mat`, `mul_mat_id`, `cpy`, `cont`, `reshape`, `view`, `permute`, `transpose`, `get_rows`, `set_rows`, `soft_max`, `rope`, `flash_attn_ext`, `argsort`, `top_k`, `silu`, `gelu`, `relu`, `sigmoid`, `tanh`, `exp`, `softplus`, `swiglu`, `geglu`, `reglu`, `concat`, `fill`, `repeat`.
- `bind.rs`: `Layout::bind` and the bound types `BindOptions`, `BoundGraph`, `BoundOp`, `BoundTensor`, `TensorId`, `TensorKind` and `Param`.
- `builtin/`: the built-in layouts, one `<arch>.layout.toml` each for `llama`, `llama4`, `qwen2`, `qwen3`, `qwen3moe`, `deepseek2`, `nemotron` and `deci`, compiled in with `include_str!`.
- `ggml-ops.txt`: ggml's graph node types, copied from `ggml.h` at the pinned llama.cpp commit; every layout op is checked against it.
- `testutil.rs`: synthetic GGUF headers for each built-in architecture, following its `load_arch_tensors`, so every layout binds with no model file; `memplan/`'s tests use them too.
- `tests.rs`: tests that read and bind the layouts, including one that this README names every symbol and op in backticks, and `a_real_header_binds_its_builtin_layout`.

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
