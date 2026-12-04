# `src/codegen/infer/nvidia/`: running a model on an NVIDIA GPU

## What this subtree is

This directory is the NVIDIA half of [`../`](../README.md): the kernels a program runs a model's forward step with, and the host code that opens the VRAM dovata holds and launches them. It answers the same questions `metal.rs` and `map.rs` answer on a Mac: open the model's memory, set up the GPU, run a step, and say where the logits are.

```
kernels.rs  every kernel, written as LLVM IR from Rust, optimized, and written out as PTX
mod.rs      the driver, the lease, the VRAM opened by IPC handle, setup, and the step
tests.rs    each kernel run on this machine's GPU and checked against the CPU
```

## Why it is built this way

*The kernels go through LLVM, not CUDA C.* LLVM 18, which jade already links, has the NVPTX backend built in, so `kernels.rs` builds the kernels into a module of their own, runs LLVM's `default<O3>` pipeline over it for an `sm_86` target machine, and has the backend write PTX. A program carries that text and loads it with `cuModuleLoadData`; NVIDIA's driver compiles it for the card. So a program needs only the driver, never the CUDA toolkit, and `jade build --emit kernels` prints exactly what the program runs. `design/v2-gpu-targets.md`, decision 1, weighs this against NVRTC.

*The math is `kernels.metal`'s.* Every kernel computes what its Metal twin does, op for op, so a token is the same on both GPUs up to the order a sum is added in. Where a Metal kernel loops over 32 values with `#pragma unroll`, the loop runs in Rust here, and the IR already holds the 32 copies.

*`sm_86` and PTX 7.1.* Compute capability 8.6 is the RTX 3090's, and the driver compiles 8.6 PTX for any newer card, such as the RTX 2000 Ada's 8.9. PTX 7.1 is the first version that knows `sm_86`, and driver r455 and later read it.

*Every kernel takes the same parameters, all eight-byte words.* The five tensors' device addresses, each tensor's shape, strides and type, then the op's floats and ints: `kernels::abi`. The step packs them into one buffer and passes it with `CU_LAUNCH_PARAM_BUFFER_POINTER`, so a kernel's parameters are registers, never a struct in memory.

*A program opens the driver with `dlopen`.* It looks up each driver function once, so a program that never runs a model links nothing more, and one on a machine without the driver says so.

*The lease comes before the handles.* dovata cannot free VRAM another process has open, since CUDA leaves that undefined, so `map` writes a lease in the model's clients directory, holding when the process started, then reads dovata's record again and checks it still names every handle the program was built with. dovata removes a record before it reads the leases, so either dovata sees the lease and keeps the memory, or the program sees the handles gone and opens nothing. A program built against a model dovata has since added again is refused with a message to build it again.

*The inputs and logits cross PCIe once a step,* through one page-locked staging buffer: the ids, positions, cache cells and the mask's rows up, the logits down.

*A step of many tokens runs on the tensor cores.* Three kernels are NVIDIA's alone, so they sit outside `infer::plan::KERNELS`, which Metal's library answers too, and `setup` finds them by name: `k_mul_mm_tc` multiplies every `mul_mat` over more than one token in 64 by 64 tiles with `mma.sync.m16n8k16`, decoding each weight type into shared memory as f16 and summing in f32, as cuBLAS computes a prompt's matmuls; `k_flash_attn_tc` runs attention the way FlashAttention-2 does, each warp's sixteen queries as f16 fragments in registers, scores and weighted values both with `mma.sync`, the score fragments read as the weights', and the softmax in registers, over an f16 cache packed along each cell; and `k_flash_attn_tile` runs attention over any other cache of narrow heads on the ordinary cores, reading each 16 cells into shared memory once per 32 tokens. The step picks one per op from its shapes, types and strides, and `k_flash_attn` and `k_mul_mm` remain for what none of them takes. `kv.slide`'s in-place shift, `jade.cu.shift`, moves cells with device copies and turns keys back with `k_rope`.

*A KV cache that spills.* When VRAM holds only a cache's first cells, `set_rows` and the attention kernels take the split in int 0 of the op and the spilled cells' addresses in ints 1 and 2, which the step makes from the region and offset the record carries, and `K::cell_at` finds a cell on the right side. The program maps the spill's host region without committing it; `jade.cu.commit` commits and registers its next 1024 cells of every cache tensor with `posix_fallocate` and `cuMemHostRegister` before a step needs them, and gives -3, `kv.MEMORY`, when the system has no memory left. A q8_0 or q4_0 cache's rows are quantized by `set_rows` block by block, read back by the tile and one-token attention through `quant_at`, and its Hadamard rotations are inputs the step fills from constants.

*A step of one token's matmuls read several rows at a time.* A `k_mul_mv` block of four warps works groups of rows next to each other: each thread reads its 32-value chunks of the input once for every row of its group, and decodes every row's quants before it multiplies any, so their loads are in flight together; a group's warps, its slices, each take every so many 1024 values of K, so a matrix of few rows, such as a model's K and V projections, still has enough warps to fill the GPU, and their sums meet in shared memory. The rows and the slices are fixed when a kernel is built, so that the rows' sums stay in registers, which makes nine kernels; `infer::plan::mv_layout` picks one for each matmul from its shape, ints 3 and 4 of the op, and the step runs it when the matmul's rows all read whole and M is a multiple of the block's rows, `k_mul_mat`, a warp for every output, when not. Keeping the rare case in a kernel of its own matters: the fallback inside the same kernel cost the fast path a tenth to a fifth of its speed in registers.

*A step of one token's attention is split along the cache,* as flash-decoding splits it. `k_attn_part` cuts each KV head's cells into `ATTN_PARTS` pieces, a block each, whose threads read a cell's key and value once, 16 threads to a cell and 16 bytes each, and score it against every query head that shares it, up to `SPLIT_GROUP` of them; each block leaves its piece's largest score, sum and weighted values in a scratch buffer the program allocates at setup, and `k_attn_merge` adds the pieces up, each scaled by how far its largest score is below theirs, the same merge a block's warps make. The number of pieces is fixed, so a recorded step replays unchanged as the cache grows, and a piece past the cells in use is empty. It takes an f16 cache packed along each cell with heads at most 128 wide; `k_flash_attn` remains for any other.

*A step of one token replays a CUDA graph.* Every token of a reply after the first launches the same kernels with the same parameters: the position reaches the GPU only through the inputs, and attention reads the cache cells in use from VRAM rather than from a parameter. So the first such step is captured as a graph, the copies and some 510 launches for Qwen3 0.6B, and every later one is one `cuGraphLaunch`.

*A batch step runs a token of each of several replies.* The page table begins with two words a token, where its sequence's table starts and the cells that sequence holds, so `k_attn_part` and `k_attn_merge`, launched over every token, each read their own sequence; a prompt step writes the same header with every token pointing at one table, and a piece of `k_attn_part` takes at least 32 cells, so a short sequence fills a few pieces and the rest leave at once. The logits come back a row a member, and a graph is captured for each size of batch. Every matmul of up to 32 tokens, one included, runs as `k_mul_mv_q8` then `k_mul_mv_cols`: the first rounds each 32 values of each column to signed bytes and a scale, once, into planes a warp reads 512 bytes at a time, and the second, `k_mul_mv`'s rows for 1, 2, 4 or 8 columns, decodes each 32 weights once and meets every column in `dp4a`s, reading all its columns at once with no shared memory and no barrier. Staged in shared memory behind a barrier, the columns kept a block's warps in step, and a branch per column kept their reads from being in flight together; each cost the kernel about half its speed. A column's arithmetic does not depend on the columns beside it, so a reply's tokens are the same bits alone or in a batch, which the batch matmul test checks.

## How the kernels are tuned

What made a token fast, in the order it mattered, measured on an RTX 3090 with Qwen3 0.6B at Q4_K_M:

| change | ms a token |
|---|---|
| a straight port of `kernels.metal` | 14 |
| `mul_mat` reads quants 16 or 2 bytes at a time and turns them into floats without the GPU's int-to-float conversion; index math in 32 bits | 11.3 |
| attention splits each head's cache cells among 16 warps, which then merge their softmaxes | 3.7 |
| a step of one token replays a CUDA graph | 3.2 |

For Qwen3 14B, whose 8.4 GiB of weights bound a token at some 9 ms, the matmuls are what a token costs at short context. One layer's for a token, `bench_mul_mat_layouts`:

| | a warp an output | `k_mul_mv`, as the plan picks |
|---|---|---|
| q and o, 5120 × 5120, q4_K | 56 µs | 29 µs |
| gate and up, 5120 × 17408, q4_K | 167 µs | 75 µs |
| down, 17408 × 5120, q6_K | 211 µs | 118 µs |
| a layer's seven | about 690 µs | about 360 µs |

And at long context, where a token's attention reads the whole cache, Qwen3 0.6B's reply tokens, measured end to end on the same card:

| cache in use | `k_flash_attn` | split |
|---|---|---|
| 720 cells | 5.7 ms | 4.0 ms |
| 7,920 cells | 23.1 ms | 5.2 ms |
| 25,920 cells | 67.5 ms | 8.0 ms |
| 39,420 cells | 101 ms | 10.1 ms |

With the matmuls below as well, Qwen3 14B goes from 36.6 ms to 21.9 at 720 cells and from 172 to 37.3 at 39,420.

*Norms.* `k_rms_norm` gave each row one warp, which walked a 5120-wide row of Qwen3 14B's 160 loads at a time, one after another, twice: 53 µs a norm, 4.2 ms of a token's 21.8. It now gives each row a block, about four values a thread up to 1,024 threads (`plan::norm_threads`), whose warps' sums meet in shared memory: about 4 µs. And the plan folds the ops around each norm into it (`plan::fuse_norms`): the residual `add` before it, whose sum it writes as well for the next `add`, and the multiply by its weight after it. A layer launches 17 kernels rather than 23. Measured end to end, Qwen3 14B goes from 21.8 ms a token to 18.9 at 720 cells and from 24.4 to 21.5 at 7,920; Qwen3 0.6B from 3.8 to 3.4, 5.0 to 4.6 and 7.7 to 7.3 at 25,920.

At 18,432 cells, one layer's attention takes 1.79 ms with `k_flash_attn`, 16 blocks of 512 threads, and 0.12 ms split, 512 blocks of 128 and the merge: some 650 GB/s of the card's 936. Qwen3 14B's heads, five query heads to a KV head, take 0.20 ms (`time_one_token_attention`).

- *Mixture of experts.* `k_mul_mat_id` is `k_mul_mat`'s warp-per-output dot product, over the row of the expert the token picked. `k_mul_mm_id` is `k_mul_mm`'s tile, one block per expert and 32 of its rows: warp 0 finds the (slot, token) pairs that picked the block's expert 32 ids at a time, with `vote.ballot.sync` and a count of the set bits below each thread, and each 32 found are a tile of columns. Both share their inner loops with the dense kernels, `K::warp_dot` and `K::mm_tile`.
- *Reading blocks whole.* A q4_K or q5_K block is 144 or 176 bytes, a multiple of 16, so in a row that starts on 16 bytes its quants load 16 bytes at a time. q8_0, q4_0 and q6_K blocks are even but not multiples of 16, so every other q6_K row starts 8 bytes off 16; theirs load two bytes at a time. `K::row_ok` checks a row's start, and a kernel reads a row that fails it one value at a time.
- *Small integers as floats.* A quant's bits are put under 2^23's exponent and 2^23 taken away, an `or` and an add, where the GPU's conversion instruction runs at a quarter of the rate.
- *32-bit division.* A 64-bit division is a long software routine on the GPU. Every count and index of the models these kernels run fits in 31 bits.
- *Attention.* One warp per query head and token left a step of one token with 16 warps on the whole GPU, each walking the whole cache: 168 microseconds a layer at 100 cells, 1.6 milliseconds at 1,000. A block of 16 warps per head, each taking every 16th cell, takes 9.5 and 59.

*A mixture of experts' slots.* `experts.rs`: when dovata offloads experts, every expert
tensor is whole in host memory and the program keeps some of each layer's experts in VRAM
slots it allocates, re-ranked by the picks the expert matmuls count (each layer's first
`mul_mat_id` adds them up with atomics). The matmuls find every expert through a table of
addresses, slot or host memory, so moving one is a copy and a table write between steps.

## Who uses it

*Used by:* `../mod.rs`, which picks this directory's functions when the plan's GPU is `Gpu::Nvidia`, and `../../mod.rs`'s `kernels`, for `--emit kernels`.

*Depends on:* `crate::infer::plan` for the op table and the kernel numbers, and at run time on NVIDIA's driver, `libcuda.so.1`, and the VRAM dovata holds.

## What it does not do yet

- *A spilled cache's replies.* Every reply token reads every spilled cell across PCIe, which bounds a token at the cells' size over PCIe's bandwidth however the kernel reads them.
- *A quantized cache on the tensor cores.* `k_flash_attn_tc` reads only an f16 cache, so a q8_0 or q4_0 cache's prompt runs on `k_flash_attn_tile`, at about half the speed.
- *More fused ops.* Each layer still launches its ropes, its two cache writes, its swiglu, and q, k and v, gate and up, as kernels of their own. Each costs about 4 µs in the graph, some 1.4 ms of Qwen3 14B's 18.9 ms token: skipping every small kernel, wrongly, gives 17.5. The rest of the gap to the weights' 9 ms is the matmuls, at about 650 GB/s of the card's 936.
- *Picking the token on the GPU.* The step brings back all 151,936 logits, 593 KiB, and the host finds the largest.
- *AMD.* `design/v2-gpu-targets.md`, decision 8.

## Building and testing

```sh
cargo test nvidia::                                            # PTX built and loaded; every kernel checked on the GPU
cargo test --release bench_mul_mat -- --ignored --nocapture    # kernel timings, registers and spills
cargo test --release bench_mul_mat_layouts -- --ignored --nocapture  # every one-token matmul layout, the plan's rule's data
```

The GPU tests skip, saying why, on a machine without NVIDIA's driver. `tests.rs` decodes every block type from ggml's definitions on its own, so a kernel that reads a block wrong disagrees with it.
