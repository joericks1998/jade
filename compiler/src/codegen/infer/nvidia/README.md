# `compiler/src/codegen/infer/nvidia/`

## Purpose

nvidia is the NVIDIA half of [`../`](../README.md): the kernels a program runs a model's forward step with, built as LLVM IR from Rust and written out as PTX by LLVM's NVPTX backend, and the host code that opens the VRAM dovata holds and launches them through CUDA's driver API. It answers the questions `metal.rs` and `map.rs` answer on a Mac: open the model's memory, set up the GPU, run a step, and say where the logits are. The kernels compute what `src/infer/kernels.metal` computes, op for op, and a program carries their PTX for the driver to compile for the card, so it needs NVIDIA's driver but never the CUDA toolkit.

## Dependencies

- `inkwell`, with LLVM 18's NVPTX backend: building the kernels, optimizing them with `default<O3>` for `sm_86`, and writing PTX 7.1.
- `sha2`: the key the kernels' object is cached under.
- [`src/infer/`](../../../infer/README.md): `infer::plan`, for the op table, the kernel numbers, `mv_layout`, `norm_threads` and the expert tensors.
- [`../../libcache/`](../../libcache/README.md): `shared::Slot` for the model's state, and `write_atomic` for caching the kernels' object.
- NVIDIA's driver, `libcuda.so.1`, at run time: opened with `dlopen`, so a program that never runs a model links nothing more.
- The VRAM dovata holds, handed over as a file descriptor through the socket dovata's record names, after the program writes its lease in the model's clients directory. Regions of weights are mapped read-only.

## Files

- `kernels.rs`: every kernel, one per op in `infer::plan::KERNELS` plus the NVIDIA-only tensor-core and attention kernels, `k_expert_picks`, which sorts a step's picks by expert for `k_mul_mm_id`, `k_expert_swap` and `k_expert_fetch`, which give the offloaded experts a token picked pages of VRAM and copy them in, `k_mul_mm_blocks` and `k_mul_mm_id_blocks`, a prompt's matmuls in bytes for weights in blocks of 32 values, `k_flash_attn_join`, which adds up the pieces `k_flash_attn_tc` cut a long prompt's cache into, and `k_pick`, the token pick, which takes each row's largest logit among the tokens its grammar state's mask allows, all taking the same `abi` parameters; `ptx`, and `object`, which keeps the PTX's object in the library cache under the SHA-256 of the kernels' IR.
- `mod.rs`: `map`, which opens the driver, writes the lease, maps each VRAM region dovata hands over, read-only for weights, and registers host-memory weights with `cuMemHostRegister`; `setup`, which loads the PTX and allocates the page-locked staging buffer; and `step`, which copies the inputs and each row's grammar state up, launches a kernel per op and then `k_pick`, or replays a CUDA graph of them for a step of one token, and copies only the picked tokens down. `setup` also puts the grammars' masks in VRAM, with a row after them that allows every token.
- `experts.rs`: the pages of VRAM a mixture of experts' offloaded experts go in, in the region dovata holds for them: where they are, for the kernels that page them in, and the staging buffers a step of many tokens reads offloaded experts through.
- `grow.rs`: the memory dovata hands over as file descriptors: each VRAM region as the program maps the model, weights read-only, and the KV cache and Mamba states as they grow, asked for ahead of a reply on a thread of its own.
- `tests.rs`: runs each kernel on this machine's GPU and checks it against a CPU reference in f64 that decodes ggml's blocks on its own; every test skips, saying why, without NVIDIA's driver.

## Build and test

```sh
cargo test nvidia::                                            # PTX built and loaded; every kernel checked on the GPU
cargo test --release bench_mul_mat -- --ignored --nocapture    # kernel timings, registers and spills
cargo test --release bench_mul_mat_layouts -- --ignored --nocapture  # every one-token matmul layout, the plan's rule's data
```

## Who uses it

- `../mod.rs`: picks these functions when the plan's GPU is `Gpu::Nvidia`, and calls `kernels::ptx` and `kernels::object` for `--emit kernels` and for the object `codegen::objects` links.
