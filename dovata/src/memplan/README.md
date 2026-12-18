# `dovata/src/memplan/`

## Purpose

memplan, short for memory plan, takes a model, its bound layout, the size of one step and a target machine, and returns a `Plan`: every tensor's region and byte offset, the step's ops in order, the tokenizer and a `table_hash` over the whole plan. The compiler bakes each region and offset into the program as constants, so `Plan::check` refuses a misaligned, overlapping or out-of-region entry before a plan is returned. Weights stay in the mapped GGUF on Apple and the CPU and are copied into VRAM on CUDA, where only offloaded experts may go in host memory and a model whose other weights do not fit is refused, the KV cache and recurrent state get their own regions, and inputs, scratch and outputs share one arena by lifetime.

## Dependencies

- `layout/`: binds the layout to the model, giving the tensors, views and ops in order.
- `load/`: the `Model`, its tensors, dims and `PartIdentity`.
- `target/`: the machine planned for, and the kinds of memory a region can be.
- `window/`: splits each mapped part file into windows on Apple and CPU targets.
- `arena/`: packs short-lived tensors into shared memory.
- `repack/`: the repacked layouts and row sizes of q4_K and q6_K weights on CUDA.
- `tokenize/`: `TokenizerPlan`, which the plan carries and hashes.
- `serde`, `serde_json`: the plan's JSON, which the compiler reads.
- `sha2`: `table_hash`.

## Files

- `address.rs`: `place` and `place_with`, which build the regions and entries for a target and check them; the `Plan` types, including `Placement`, `Experts`, `KvTiers`, `InstanceRegions`, `Spill` and `Piece`; `Plan::check` and `Plan::weight_pieces`.
- `experts.rs`: `ExpertPool`, the region of VRAM offloaded experts are paged through: each layer's pages, the tables of what is in them, and the buffers prompts stage the others in.
- `grow.rs`: the KV cache and recurrent state as rows with memory behind the first of them: `Grown`, how many, and the addresses that get memory when it grows.
- `record.rs`: `KvRecord`, the layout of the record of the KV cache and recurrent state that every program on a model shares, which `plan_graph_with` puts in the plan: the page size, which dovata picks with `page_cells` and `fitting_page`, the pages of the pool and the swap file, the rows of state, and where each part of the record starts, the conversations last since they grow. See design/dovata-shared-kv.md.
- `graph.rs`: `plan`, `plan_with`, `plan_graph` and `plan_graph_with`, which turn a bound layout into tensors with lifetimes and put the step and tokenizer in the plan; `plan_to_fit` and `plan_to_fit_with`, which size the KV cache to the user's `n_ctx`, or the model's trained length up to `DEFAULT_CTX_MOST`, and only on a target whose cache cannot grow into host memory to the longest multiple of 256 cells that fits; `Step`, `StepOp`, `trained_ctx` and `ContextBound`, what the cache's length comes from.
- `mod.rs`: re-exports.

## Build and test

```sh
cargo test -p dovata -p dovata-chat-template -p refback
cargo clippy -p dovata -p dovata-chat-template -p refback --all-targets

# Plan a real model on every target, from a GGUF file or its first tens of megabytes
DOVATA_TEST_HEADER=model.head.gguf cargo test -p dovata --lib a_real_header -- --nocapture
```

## Who uses it

- `cli/plan.rs`: `dovata plan` plans a model and prints the plan.
- `host/`: plans each model the dovata process adds with `plan_to_fit_with` and keeps the plan in its run directory.
- `moe/`: `placement` returns the `Experts` a plan places.
- `compiler/src/infer/plan.rs`: reads the `Plan`'s entries, regions and step to generate the kernels and constants of a program.
- `refback/`: sets up a plan's regions for real and checks every entry against the GGUF bytes.
