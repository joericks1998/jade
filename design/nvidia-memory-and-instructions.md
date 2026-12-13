# NVIDIA: how weights are read, and which instructions multiply them

Status: an inventory and measurements, 2026-12-13, on an RTX 3090 (GA102, sm_86) with Qwen3
8B Q4_K_M. Nothing in "What to change" is built. It extends `weight-layouts.md`.

## Where the weights go

| step | who | how |
|---|---|---|
| file to RAM | dovata, `host/server.rs` | `read_exact_at`, up to 64 MiB at a time |
| repacking | dovata, `repack/` | q4_K and q6_K rows into `q4_K_r` and `q6_K_r`, one thread, into ordinary memory |
| RAM to VRAM | dovata, `host/cuda.rs` | `cuMemcpyHtoD`, waiting for each copy; from page-locked memory for weights kept as they are, from ordinary memory for repacked ones |
| VRAM to a program | the program, `nvidia/mod.rs` | `cuIpcOpenMemHandle`: the same VRAM, nothing copied |
| weights that do not fit | the program | RAM registered with `cuMemHostRegister`, read by kernels over PCIe |

All of that happens once. What a token costs is the reads below.

## What a token reads

A token reads every weight but the embedding table, 4.67 GB, through `k_mul_mv_c1`:

| matmul | GB a token | speed reached | of the 893 GB/s the card can read |
|---|---|---|---|
| output | 0.51 | 882 GB/s | 99% |
| gate and up, one launch | 2.04 | 849 | 95% |
| q, k and v, one launch | 0.53 | 759 | 85% |
| every matmul together | 4.67 | 811 | 91% |

The card runs its memory at 9501 MHz while it computes, not the 9751 of its specification, so
its bus carries 912 GB/s; a kernel that only reads got 893. At 893 the matmuls would take 5.23
ms of a token. They take 5.76, and the token 7.31.

### How each kernel loads

| kernel | when | loads of weights |
|---|---|---|
| `k_mul_mv_c1` to `c8` | a reply, alone or in a batch | `q4_K_r`: 16 bytes of quants and a 16-byte header for 32 values. `q6_K_r`: 16, 8, 2 and 2 bytes |
| `k_mul_mm_tc` | a prompt | 16-byte pieces into shared memory for 256 values at a time, then unpacked to f16 in shared memory |
| `k_mul_mat_id`, `k_mul_mm_id` | experts | by one row, or staged as a prompt's |
| `k_mul_mv_r*`, `k_mul_mat` | float weights, odd shapes | 2 or 4 bytes a value |
| `k_get_rows` | the embedding | one value at a time |

How wide a load is does not change what VRAM delivers, as long as a warp's loads lie side by
side: 16-byte loads read 893 GB/s, 4-byte 892, 2-byte 887, 1-byte 848. Nor do the cache
operators: `.cg`, `.cs` and `ld.global.nc` all read 890 to 893. Wide loads save instructions,
not bandwidth.

## What each instruction costs

Measured with eight independent chains on one multiprocessor, by `%clock64`. A warp is 32
threads.

| instruction | clocks a warp | note |
|---|---|---|
| `fma`, `mul`, `add` f32 | 0.26 | |
| `shr`, `lop3`, `mad.lo.s32` | 0.5 | |
| `dp4a.u32.s32` | 0.5 | 256 multiply-adds a clock |
| `fma.f16x2` | 0.5 | no faster than f32 a value |
| `cvt.f32.s32`, `cvt.f32.f16` | 0.5 | |
| `cvt.rni.s32.f32` | 2 | a float to an integer is four times the cost of the way back |
| `ex2.approx`, `sqrt.approx`, `div.approx`, `shfl` | 2 | |
| `div.full` | 2.2 | |
| `sqrt.rn` | 2.9 | what the kernels use |
| `div.rn` | 4.3 | what the kernels use |
| `mma` m16n8k16, f16 into f32 | 8 | 256 multiply-adds a clock: what the prompt kernels use |
| `mma` m16n8k16, f16 into f16 | 4 | 512 |
| `mma` m16n8k32, u8 and s8 into s32 | 4 | 1,024 |
| `mma` m16n8k64, u4 and s4 into s32 | 4 | 2,048 |

The compiler folded the chains of `and`, `add.s32`, `add.s64` and `rcp.approx`, so those were
not measured. A published test of an RTX 3070 Ti found the same for `mma`: 253, 509, 1,023 and
2,014.

## What it means

- *A reply's matmuls use the right instruction.* VRAM gives each multiprocessor about 10 q4
  weights a clock, and `dp4a` multiplies 256. The tensor cores would wait for the same bytes.
- *A prompt's do not.* A prompt reads each weight once for up to 64 tokens, so it is bound by
  arithmetic, and `k_mul_mm_tc` unpacks 4-bit weights into f16 and multiplies them on the
  slowest path the tensor cores have. `mma` with u8 and s8 does four times as many
  multiply-adds a clock. At the peak rates, 8.2 billion weights cost 0.20 ms a prompt token
  now and 0.05 ms in bytes; scaling each 32 values' sums takes part of that back.
- *It would also make a prompt and a reply agree to the bit.* A reply rounds its inputs to
  bytes and a prompt does not, which is why reading a conversation again can change the reply.
- *Small launches are most of the rest.* About 580 of a token's 691 launches are not matmuls of
  weights, and most take 1.5 to 2.7 us however little they do. Together with attention they are
  1.56 ms, 21% of a token.

## What to change, in order

1. `k_mul_mm_tc` in bytes: `mma.sync.m16n8k32` with u8 weights and s8 inputs, the inputs
   rounded as `k_mul_mv_q8` rounds them, each 32 values' sums scaled as `meet_q8` scales them.
   A q6_K scale covers 16 values, so its sums are taken in halves. Check replies against
   llama.cpp, since a prompt's rounding changes.
2. Fewer launches: the rounding inside the kernel before it, the norm of q and k with the rope
   after it, and the two cache writes in one.
3. `div.rn` and `sqrt.rn` to `div.full` and `sqrt.approx`, and rounding by adding 1.5 * 2^23 in
   place of `cvt.rni`. These are small, and the first two change the last bit of a result.
4. q, k and v, at 85% of what the card can read.
5. Loading a model: repack on several threads, into page-locked memory.

## Sources

- [PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html): `dp4a`, the
  cache operators as hints, and the stated errors of `div.full` (2 ulp) and `sqrt.approx`
  (2^-23).
- [CUDA best practices](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html),
  12.1.1: the table of instruction throughput. Its columns could not be read reliably, so the
  numbers above are measured instead.
- [Ampere tuning guide](https://docs.nvidia.com/cuda/ampere-tuning-guide): 48 warps, 16 blocks,
  64K registers and 128 KB of L1 and shared memory a multiprocessor on 8.6.
- [Dissecting Tensor Cores via Microbenchmarks](https://ar5iv.labs.arxiv.org/html/2206.02874):
  the RTX 3070 Ti's `mma` rates.
