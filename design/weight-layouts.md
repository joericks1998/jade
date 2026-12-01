# Weight layouts: every byte a warp fetches is one it uses

Status: proposed 2026-12-01, for review. Nothing here is built. NVIDIA first.

Joe set the direction: a table of layouts, by quantization and by the parts of the model
that read them, so the kernels stop over-requesting bytes and making too many requests,
from VRAM into registers and from RAM over PCIe; transfers sized and aligned to the
hardware's own units; and the PTX's per-access overhead cut down.

## What the hardware moves

- *Registers* are the only place a thread computes. The RTX 3090 has 82 SMs, each with
  65,536 32-bit registers shared by the threads on it: a few hundred bytes a thread, so
  weights pass through registers rather than living in them.
- *The path in:* VRAM (24 GB, 936 GB/s), then L2 (6 MB), then L1 or shared memory
  (128 KB an SM), then registers. RAM is behind PCIe, Gen4 x16 here, about 26 GB/s usable;
  the copy engine measured 21.7.
- *Threads load 32 at a time, a warp.* One load instruction asks for 32 addresses, and
  memory answers in 32-byte sectors. What a load costs is how many sectors its 32
  addresses touch: 32 threads loading 16 contiguous bytes each touch 16 sectors and use
  every byte; 32 threads loading 2 bytes each from 32 rows touch 32 sectors and use 64
  bytes of 1,024.
- *Over PCIe* a read is a request and a reply of packets, each with about 24 bytes of
  header and framing, at most the max payload long (256 bytes on most desktop platforms).
  A 32-byte read keeps about 57% of the link carrying data, 128 bytes 84%, 256 bytes 91%,
  and every request is a round trip.

Page tables, the GPU's own and the operating system's, decide which physical page a byte
is in, not where in the page it sits, so they do not change any of this; the arrangement
of bytes inside pages does.

## What we measured

Qwen3-30B-A3B at Q4_K_M: gate and up are q4_K, 864 KiB an expert, 216 pages of 4 KB;
down is q4_K in half the layers and q6_K, 1,260 KiB and 315 pages, in the rest.

Loads per 32 weights, the inner loop of every matmul:

| type | load instructions | bytes asked for | bytes of weights |
|---|---|---|---|
| q4_K | 7: d, dmin, 3 scale bytes, 2 of 16 bytes of quants | 39 | 18 |
| q6_K | 35: 16 and 16 of 2 bytes of quants, d, 2 scales | 69 | 26 |

q6_K's 210-byte blocks are only 2-byte aligned, so its quants load 2 bytes at a time, and
both types read a block's header again for each 32 of its 256 weights.

How fast each expert kernel reads (`bench_experts_over_pcie`):

| kernel | from VRAM | from RAM over PCIe |
|---|---|---|
| one token, `k_mul_mat_id`: a warp along one row | 190 to 250 GB/s | 16 GB/s |
| a prompt, `k_mul_mm_id`: a warp across 32 rows | 19 to 33 GB/s | 0.9 to 1.4 GB/s |

Along a row, neighboring threads share sectors. Across rows each thread is 1,152 bytes
from the next, so every load touches 32 sectors, and over PCIe each is a request of its
own. The prompt kernel also reads each expert's rows again for every 32 tokens that
picked it. Staging a prompt's offloaded experts with the copy engine
(`dovata-vram-cache.md`) removed the PCIe half of that; the tile kernel is still slow
from VRAM, and it is most of a long prompt's time.

## The layout table

*Keyed by quantization and by access pattern.* Experts, attention and the dense FFN run
through the same few matmul kernels, so what decides a tensor's best arrangement is its
type and how its kernels read it: along a row, for a step of one token, or across a tile
of rows, for a prompt. Each part of the model gets its layout from the kernels it runs.

*Struct of arrays, by groups of rows, on 16 bytes.* For a group of 32 rows (a tile's
height), each block's quants go in one array and its scales and mins in another, both
aligned to 16 bytes, ordered so that

- a warp along a row loads 16 contiguous bytes a thread, 512 a warp, as it does today
  for q4_K, and now for q6_K too;
- a warp across a tile also loads 512 contiguous bytes: the quants of 32 rows for the
  same 32 weights sit next to each other;
- a block's scales are read once, not once for each 32 of its weights.

q6_K goes from 35 loads per 32 weights to about 4, q4_K from 7 to about 3, and every
sector fetched is used. No padding: each array is a multiple of 16 bytes for the shapes
these models have.

*Scales stay as the file packs them.* q4_K and q5_K pack each block's scales and mins in
6 bits, and a kernel unpacks them for each 32 weights. Decoding them when the model is
loaded was measured and turned down (2026-12-01): a build that skipped the unpacking
entirely, the most any decoding could gain, ran the one-token q4_K matmuls 2 to 11%
faster and the expert matmuls 3 to 6%, while 8-bit scales would add 2.8% to the bytes
every kernel reads and f16 ones 11%, in kernels bound by those bytes. The layout already
reads a block's scales once rather than eight times. Weights stay the size of the file;
if the kernels are bound by arithmetic once their loads are fixed, this is measured again.

*Lossless.* The same values in another order. dovata repacks as it loads, since it
already copies every weight into VRAM or page-locked RAM; the plan records each tensor's
layout; `dovata check` compares against the repacked bytes.

## Transfers sized and aligned to the hardware

| unit | size | rule |
|---|---|---|
| sector, cache line | 32 B, 128 B | every warp load covers 512 contiguous bytes, whole lines |
| PCIe max payload, read request | likely 256 B, 512 B | direct reads come in whole lines; copies go through the copy engine |
| OS page | 4 KB | every expert a whole number of pages, which they are |
| GPU large page, OS huge page | 64 KB, 2 MB | experts start on 64 KB in RAM and VRAM; RAM on huge pages where the system has them |
| copy | at least about 1 MB | whole experts, 864 to 1,260 KB, one copy each |

Offloaded experts already start on 64 KB (built with the staging). Huge pages for the
host regions, which cut IOMMU and TLB misses when the GPU reads RAM, are on by default
(built 2026-12-01; Joe: "basically a requirement for our system to run well"):

- dovata asks for them on each of its shared memory regions with `madvise`, and makes a
  region of 2 MB or more a whole number of huge pages.
- Linux gives shared memory huge pages only when
  `/sys/kernel/mm/transparent_hugepage/shmem_enabled` allows it, and most distributions
  ship it `never`. dovata wants `within_size`, which also covers memory committed with
  `fallocate`, as a model's is, and `madvise` for ordinary memory.
- `dovata start` sets them when it may; `sudo dovata setup huge-pages` sets them and keeps
  them at every boot through `/etc/tmpfiles.d/dovata-huge-pages.conf`; the install script
  runs that with sudo on Linux. `dovata machine info` says what is in effect.
- A Linux built without `CONFIG_TRANSPARENT_HUGEPAGE`, like the 3090 box's, keeps 4 KB
  pages, and dovata says so. Jade's own operating system turns them on.

## PTX overhead

Each matmul kernel today handles every weight type in one body, through generic element
loads, with 64-bit address arithmetic and a type switch inside its loops: `k_mul_mm_id`
is 10,543 PTX instructions, 1,115 branches and 824 global loads, of which one type's
path runs. With a layout per tensor known when the step is planned:

- one kernel per layout and access pattern, straight-line decode, no type switch;
- 32-bit offsets from a 64-bit base, which the layouts' fixed strides allow;
- an expert's address from its table once per tile, not once per row;
- vector loads of 16 bytes for quants and scales alike.

Each is measured by the instruction and load counts `ptxstat.py` gives and by the kernels'
GB/s, before and after.

## What changes

- *dovata:* a layout per weight in the plan, chosen from its type and the kernels its ops
  run; the repack in the load, VRAM and host alike; `check` against the repack; huge
  pages for host regions where available.
- *The compiler:* the plan's layout per tensor; kernels per layout; the step picks the
  kernel by layout as it picks by shape today.
- *Apple:* reads weights where they sit in the mapped file, so it keeps the file's layout
  until it gets its own repack.

## Order

1. q6_K first, the worst (built, above): its layout and its two kernels, measured against today's at
   Qwen3-30B-A3B's and Qwen3-14B's shapes, from VRAM and from RAM.
2. q4_K (built, above); q5_K, q8_0 and q4_0 when a model uses them.
3. The PTX cleanup with each.
4. Huge pages for host regions (built).
5. Every model measured end to end against the numbers above.

## q6_K, built (2026-12-01)

`dovata::repack` defines `q6_K_r`: each row's low nibbles, high bits, scales and factors
in parts of their own, every 32 values' share at a fixed place, rows on 16 bytes (padding
0 to 1.6%). 32 values take 4 loads, 16, 8, 2 and 2 bytes, rather than 35. The prompt
kernels' tiles are staged: every 256 values of K a block's threads copy the tile's raw
rows into shared memory together, each part as whole runs, and each row's thread decodes
from there. On CUDA dovata repacks every q6_K weight as it loads it (a weight a view reads
keeps the file's layout), the plan names it, type 1014, and `dovata check` compares with
the file repacked.

Kernels against q6_K (`bench_q6k_layouts`): one token 1.2 to 1.6x, to 851 GB/s of 936; a
512-token prompt on the tensor cores 3.4x; Qwen3-30B-A3B's down experts over a prompt from
RAM 10.6x, for one token from RAM 1.6x.

End to end, replies unchanged:

| | before | q6_K_r |
|---|---|---|
| Qwen3-14B, reply at 720 cells | 19.0 ms a token | 17.8 |
| Qwen3-14B, reply at 7,920 cells | 21.7 | 20.4 |
| Qwen3-14B, prompt of 7,920 tokens | 11.8 s | 9.9 s |
| Qwen3-30B-A3B, half offloaded, reply at 720 cells | 15.9 | 15.6 |
| Qwen3-30B-A3B, half offloaded, prompt of 7,920 tokens | 20.4 s | 18.5 s |

The expert prompt kernel from VRAM gains only 1.1x: it multiplies its tile with plain FMAs
where the dense one uses the tensor cores, and that is what bounds it now.

## q4_K, built (2026-12-01)

`q4_K_r`: every 32 values' 16 bytes of quants together, the row's quants first and then
each block's 16 bytes of factors and packed scales, unchanged; a row is q4_K's size, no
padding. Its prompt tiles are staged as q6_K_r's are, 144 bytes a row.

Kernels against q4_K (`bench_q4k_layouts`): one token 1.09 to 1.13x, to 679 GB/s; a
512-token prompt on the tensor cores 1.37x; Qwen3-30B-A3B's gate experts over a prompt
from RAM 8.8x, for one token from RAM 1.57x.

End to end with q4_K and q6_K both repacked, replies unchanged:

| | before | repacked |
|---|---|---|
| Qwen3-14B, reply at 720 cells | 18.9 ms a token | 16.1 |
| Qwen3-14B, reply at 7,920 cells | 21.7 | 18.7 |
| Qwen3-14B, prompt of 7,920 tokens | 11.8 s | 8.0 s |
| Qwen3-30B-A3B, half offloaded, reply at 720 cells | 15.9 | 14.8 |
| Qwen3-30B-A3B, half offloaded, prompt of 7,920 tokens | 20.4 s | 18.5 s |

## Questions for Joe

None open.
