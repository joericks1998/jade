# NVIDIA: how weights are read, and which instructions multiply them

Status: an inventory and measurements, 2026-12-13, on an RTX 3090 (GA102, sm_86) with Qwen3
8B Q4_K_M. Step 1 of "What to change" is built: see "As built". It extends
`weight-layouts.md`.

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
| `k_mul_mm_tc`, `k_mul_mm_id` | a prompt's other matmuls, and its experts | each thread one row, unpacked to f16 in shared memory |
| `k_mul_mat_id` | a reply's experts | by one row |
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
- *It does not make a prompt and a reply agree to the bit.* Both round their inputs to bytes,
  but they add each output's parts in a different order, and a prompt's attention is computed
  in f16. Reading a conversation again can still change a reply.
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

## As built: step 1, prompts in bytes

A prompt of 11,924 tokens is read in 4.2 s where it took 7.2, and one of 2,924 in 1.05 s where
it took 1.7.

- `k_mul_mm_q8` multiplies `q4_K_r` and `q6_K_r` rows by columns `k_mul_mv_q8` rounded. Value
  `j` and value `j + 16` of a row share a byte, and those are the two halves of a thread's
  fragment for `mma`, so nothing is unpacked into shared memory.
- It is bound by moving data, not by `mma`. Starting the loads of the next 256 values before
  multiplying the current ones took its time from 847 ms to 622 on the 2,924 tokens. Blocks
  next to each other share rows rather than columns, so L2 serves most of the weights: 551 ms.
  `k_mul_mm_tc` took 1,195. Tiles of 128 rows by 32 columns did no better than 64 by 64.
- `k_flash_attn_tc` had two faults. It loaded each 64 cells in eight passes, waiting for each;
  they are eight loads in flight now. And a warp's writes of the turned values all fell in one
  bank of shared memory, because eight rows were a multiple of 128 bytes apart; a skew of 8
  bytes every eight rows spreads them. On the 11,924 tokens it went from 1,808 ms to 1,239.
  Loading behind the arithmetic, which helped the matmul, spilled registers here.
- Replies: nine of twelve chat answers were the same word for word as before, and the others
  worded differently. On five plain prompts llama.cpp's greedy reply matched two of the new
  ones and one of the old.

## As built: a prompt's experts

Measured 2026-12-14 on Nemotron 3.5 Lightning 30B-A3B, Q4_0: 128 experts, 6 picked for each
token, so a step of 512 tokens gives an expert 24 columns on average. Reading 5,607 tokens, the
GPU's time by kernel, in ms:

| kernel | before | now |
|---|---|---|
| `k_mul_mm_id` | 7,118 | 972 |
| `k_expert_picks` | | 20 |
| `k_mul_mm_tc` | 764 | 745 |
| `k_ssm_scan` | 228 | 231 |
| every kernel | 8,440 | 2,303 |

At the 1,845 MHz the card runs at, that is 15.6 billion cycles before and 4.2 billion now. A
step of 512 tokens takes 195 ms where it took 705.

- `k_mul_mm_id` multiplied 32 by 32 tiles in f32 with `fma`, all 32 columns however few an
  expert had, and each of its blocks searched every pick of the step for its own.
- `k_expert_picks` now sorts the picks by expert first, one warp an expert, and `k_mul_mm_id`
  shares `k_mul_mm_tc`'s loop, which leaves out each 8 columns a tile has none of.
- Both kernels copied a repacked tile's raw rows into 15 KB of shared memory first, which every
  block paid for, whatever its weights. Without it more blocks fit on a multiprocessor: other
  layouts take 11 to 21% less time, and repacked ones 6 to 10% more.
- Tiles of 128 rows by 32 columns did no better than 64 by 64, and neither did asking for four
  or five blocks a multiprocessor.

## As built: blocks of 32 in bytes

Lightning's file has `q4_0`, `q4_1`, `q5_0` and `q8_0` weights, which `k_mul_mm_q8` does not read
and which went through f16. `k_mul_mm_blocks` and `k_mul_mm_id_blocks` multiply all four in bytes
as the file has them, so dovata repacks nothing. The same 5,607 tokens, in ms of GPU time:

| | f16 | bytes |
|---|---|---|
| expert matmuls | 972 | 718 |
| other matmuls | 745 | 562 |
| every kernel | 2,303 | 1,900 |

That is 3.5 billion cycles, and a step of 512 tokens takes 161 ms.

- `K::block_tile` goes 32 values of K at a time, a block of a row, as `tc_tile` does, with a loop
  for each type. One loop that asked the type at each block took 16% longer on the experts.
- Teaching `k_mul_mm_q8` to read `q4_0` came first, and experts ran slower than in f16: 1,423 ms
  in tiles of 64 by 64 and 1,901 in 128 by 32. It holds the next 256 values' loads in registers,
  which took all 255 and spilled, so 2 blocks fit on a multiprocessor. The new kernels take 79
  and 126 and spill nothing.
- A longer step helps experts a little. At 1,024 tokens, 48 columns an expert, `k_mul_mm_id` in
  f16 took 28% less time a token than at 512; at 2,048 it took no less than at 1,024.

## How reading a prompt grows

Measured on Lightning before the kernels above, over 40,358 tokens. A step's attention took 0.8 ms
and 1.23 more for each 1,000 cells before it, over 6 layers, and the rest of the step 189 ms
however long the prompt. So attention is 12% of 40,000 tokens, and by this line would be about
half of 300,000.

## As built: the tokenizer's tables

The tokenizer runs on the CPU, in the prelude. Encoding was never the cost: 40,002 tokens took
35 ms. Starting was: every program built dicts of the vocabulary and the merges, 139 million
cycles and 44 ms. `src/infer/vocabulary.rs` finishes three tables at build time instead, and
the prelude works on token ids rather than the pieces' text:

- the symbol each byte starts as, 256 ids;
- a hash table from a pair of ids to its merge's rank, 8 bytes a place, and the id each rank
  makes;
- every token's bytes, for decoding.

A program starts in 0.23 million cycles and 0.4 ms. A one-token reply takes 74 million cycles
and 179 ms where it took 201 million and 252. Encoding is twice as fast. The program is 1.4 MB
larger than with the tables as text. Every id of 105,040 tokens of the project's own text, and
of 312 odd strings, is the same as before.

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
