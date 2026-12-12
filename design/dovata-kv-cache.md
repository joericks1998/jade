# dovata: a KV cache that grows, overflows to RAM, and keeps the right cells in VRAM

Status: phase 1 built in jade 2.0.18 and dovata 3.2.5, with `kv.slide` shifting in place
since 2.0.19; phase 2 built in jade 2.0.20 and dovata 3.2.7, its read-once decode
attention in 2.0.21 (split along the cache, each cell read once for the query heads that
share it); a cache for each of several instances of a model, and programs taking turns on
a shared one, in jade 2.0.22 and dovata 3.3.0 (see *Instances*); phase 3 proposed. "As built" notes below say
where the build differs from the plan. Phases 1 and 2 are
lossless; phase 3 trades a bounded error for speed and is off by default. It builds on
the weight spill of dovata 3.2.4 and fits under [`dovata-vram-cache.md`](dovata-vram-cache.md),
whose lever 2 says the KV cache should move in blocks of tokens.

Joe set the direction:

- *The cache grows with the conversation,* up to the model's trained context length,
  and takes memory only for the tokens it holds.
- *VRAM holds the KV cache up to a ceiling,* and past it RAM becomes the main store.
- *What stays in VRAM is chosen by what the model will read next,* with the model's own
  tokenizer as one source of that prediction.
- *A full cache interrupts inference at once,* and what happens next is the program's
  decision, never the scheduler's or the compiler's.
- *That decision is made through a dovata library separate from the standard library,*
  modelled on Unix signals in C: a program installs handlers for the cache's signals, and
  the compiler builds them and the signals into the binary. A sliding window is one
  thing a handler can do, not a configuration option.

## Today

- `--ctx`, 4096 by default, fixes the cache's length when the model is added. Every cell
  is allocated then: in VRAM on an NVIDIA GPU, in shared memory elsewhere, which on Linux
  `posix_fallocate` commits in full.
- A conversation that fills the cache ends its reply silently (`__infer.next` returns
  -1), and a longer prompt fails with a `RuntimeError`.
- Each layer's cache is `[n_embd_k_gqa, n_ctx]`: one row per cell, so the cells in use
  are always a prefix of each layer's K and V. Writes are already indirect: the step
  gives `set_rows` each token's cell, chosen on the host.
- On NVIDIA, `k_flash_attn` walks only the cells in use (`min(ne1, cells)`). It runs one
  block per query head and token, so a KV head is read once per query head sharing it,
  4 times per token for Qwen3-8B (32 query heads over 8 KV heads), and once per token of
  a prompt step.
- The host fills the mask, `[n_ctx, n_tokens]` of f16, for every cell of the cache on
  every step: 80 KB a token at 40k cells, and 40 MB for a 512-token prompt step.

Since 2026-12-12 the limits and the errors are as
[`dovata-context-limits.md`](dovata-context-limits.md) says.

## The limit

Exact attention reads every cell it holds, in every layer and KV head, on every step:
softmax needs every score. So per decode token:

```
time ≥ VRAM bytes read / VRAM speed  +  RAM bytes read / PCIe speed
```

and a cell costs the same whichever token it holds. Two consequences shape the design:

- *Under exact attention there are no misses.* Which cells are in VRAM changes nothing;
  only how many do. Prediction pays only once attention reads a subset of the cells,
  which is phase 3.
- *A byte of KV and a byte of weights cost the same from RAM,* per decode token and,
  once attention reads each cell once per step, per prompt step too. So no ceiling is
  better than "everything VRAM has left after the weights": giving KV room that weights
  had moves the same bytes across PCIe the other way.

Per token, with an f16 cache on the RTX 3090 (936 GB/s VRAM, about 25 GB/s of PCIe in
practice):

| model | KV per token | at 40k tokens | from VRAM | from RAM |
|---|---|---|---|---|
| Qwen3-8B | 144 KiB | 5.6 GiB | 6 ms | 240 ms |
| Qwen3-32B | 256 KiB | 10 GiB | 11 ms | 430 ms |

Qwen3-8B's 5 GB of weights and its whole 40k cache fit the 3090 together, and nothing
spills. Qwen3-32B's 19.8 GB of weights leave about 3.5 GiB, some 14k cells: at 40k tokens
6.5 GiB of cache is in RAM, about 280 ms a token. Phase 3 is what brings that down.

## Phase 1: the cache grows

### Capacity

The cache's capacity becomes the model's trained length, `<arch>.context_length` (40960
for Qwen3, 131072 for Llama 3.1); `--ctx` becomes a cap below it. The plan places the
whole capacity, so every address stays a constant of the program, as now: because the
cells in use are a prefix of each layer's K and V, growing the cache only backs more of
each buffer, and nothing moves.

### Backing memory as the cache grows

- *Shared memory* (Apple, the CPU, and phase 2's RAM cells on NVIDIA). dovata sizes the
  object for the capacity but commits none of the KV range. Each time the conversation
  crosses a chunk boundary, 1024 cells, the program commits the next chunk of every
  layer's K and V: `posix_fallocate` on the range on Linux, 2 × layers calls a chunk. A
  commit that fails is the memory case of `ContextFull`, never a `SIGBUS` later. macOS
  cannot preallocate shared memory and backs it lazily with its compressor and swap, so
  there the commit is only counted against the budget.
- *VRAM* (NVIDIA). The KV cells under the ceiling are allocated when the model is
  added, as now: VRAM is a budget given to the model anyway, and growing device memory
  across processes needs CUDA's virtual memory API and handles passed between processes,
  which buys nothing here. Until phase 2, an NVIDIA model's capacity is what fits under
  the ceiling.

dovata counts committed bytes, not capacity, against the machine, and holds back no
room for growth: models load while their current memory fits, and one that cannot grow
later gets the memory signal below.

### The mask and the cells in use

The host fills the mask for the cells in use only, and every attention kernel takes the
count, as `k_flash_attn` does on NVIDIA today; the Metal kernel learns to. A step's mask
then costs what the conversation holds, not the capacity.

### Signals and handlers: `use dovata::kv`

Whenever the cache reaches its capacity, or a chunk cannot be committed, inference stops
at once, in the middle of a prompt or a reply, and the cache raises a signal. The program
decides what happens through `dovata::kv`, a library of its own beside `std::`, as C
programs decide what a Unix signal does with `signal(2)`:

```jade
use dovata::kv

fn on_full(sig) {
    // sig.held, sig.capacity, sig.partial: the reply so far
    kv.slide(4, sig.held / 2)   // keep the first 4 cells, drop the oldest half after them
    return kv.RESUME            // carry on with the interrupted reply
}

kv.handle(kv.FULL, on_full)

answer = ?chat
```

- *Signals.* `kv.FULL`, the capacity is reached; `kv.MEMORY`, a chunk could not be
  committed. Each carries `held`, `capacity` and `partial`.
- *Dispositions.* A handler returns `kv.RESUME`, inference continues on the cache as the
  handler left it, or `kv.STOP`, the dereference raises. With no handler installed, the
  default is `kv.STOP`, as a signal's default action ends a C program: `?chat` raises a
  `ContextFull { held, capacity, reason, partial }` that `try` and `catch` handle like
  any exception. So a program that does nothing gets the hard error, and a program that
  compacts its prompt itself catches it and sends again.
- *What a handler can do to the cache.* `kv.held()` and `kv.capacity()` read it;
  `kv.slide(keep, drop)` drops `drop` cells after the first `keep` and moves the rest
  down; `kv.clear()` empties it. These run only inside a handler or between dereferences,
  with the model's lock held, so a handler never races a step.
- *Built in, not looked up.* `kv.handle` installs a handler by name; the compiler writes
  the handler table, the signal checks in the step, and the cache operations into the
  binary, as it writes the step now. Nothing is decided at run time by dovata or by
  configuration.

`kv.slide` drops tokens from the conversation, and the model forgets them, so its
answers change; the handler that calls it is where a program says it accepts that. On
NVIDIA the cache shifts in place, as llama.cpp's context shift (`n_keep`, `n_discard`)
does: the kept cells move down, in device copies no longer than the drop so none overlaps
where it lands, and `k_rope` turns their keys back by the distance they moved, reading one
position at stride 0. The later tokens keep what they read from the dropped ones. That
covers llama, qwen2, qwen3 and qwen3moe with an f16, bf16 or f32 cache. Elsewhere the
prelude drops the tokens and empties the cache, so the next step reads what is left from
the start: exact for the shortened text, at the cost of reading up to a capacity's worth
of tokens once per slide. Apple's in-place shift is still to come.

## Phase 2: a ceiling in VRAM, RAM past it

### The ceiling

On NVIDIA, the ceiling is the VRAM free when the model is added, less the 1 GiB reserve,
the weights placed in VRAM and the scratch. Weights keep VRAM first, as the spill does now;
if weights already spill, the whole cache is in RAM. By the limit above, no other split
reads fewer bytes from RAM.

### One cache, two places

Each layer's K and V become split tensors: cells `[0, C_vram)` in VRAM, `[C_vram,
capacity)` in RAM, in the shared memory object the program maps and registers with
`cuMemHostRegister`, as weights are now, writable this time. A kernel finds row `r` at
`r < C_vram ? vram + r·nb1 : ram + (r − C_vram)·nb1`. The op record gains the second base
and the split for each of K and V; `set_rows` and attention are the only kernels that
touch them. The RAM part grows by phase 1's chunks, each registered with the driver as it
is committed.

### Attention that reads each cell once per step

Over PCIe, today's kernel would pay 4 times per decode token for Qwen3-8B and 512 times
per prompt step. The new `k_flash_attn` runs one block per KV head and tile of tokens:
each warp streams a share of the cells once and scores them against every query head of
the group and every token of the tile, keeping a running softmax for each. Every cell then
crosses once per step from wherever it is, which in VRAM also cuts the L2 traffic of
today's kernel.

Whether the SMs read RAM cells in place or a copy engine streams them into a VRAM staging
ring while the previous layer computes is to be measured on the 3090; in-place reads are
simpler and need no staging, copies may get closer to PCIe's peak.

### As built

- *The split.* `memplan::place` gives the weights VRAM first, then the KV cache what is
  left: each cache tensor's first `cells` cells, the same number for all, and its later
  ones in one host region, `AddressEntry::spill`. A plan that fits has no spill and the
  same table hash as before. `dovata add --vram SIZE` caps the VRAM a model may use.
- *The kernels.* `set_rows` and every attention kernel take the split in int 0 of the op
  and the spilled cells' addresses in ints 1 and 2, which the step turns from a region
  and an offset into addresses, and find a cell past the split there. `jade.cu.shift`
  copies in pieces that never cross the split and turns keys back in two launches.
- *Growth.* dovata leaves the host region uncommitted; before a step reaches past what is
  committed, `jade.cu.commit` takes the next 1024 cells of every cache tensor with
  `posix_fallocate` and registers them with `cuMemHostRegister`. A failure is `-3` from
  `__infer.next`, which the prelude raises as `kv.MEMORY`, and with no handler as
  `ContextFull` with reason `"memory"`.
- *Measured* on the RTX 3090 with Qwen3 0.6B held in 600 MB of VRAM, 1,400 cells of
  cache in VRAM and the rest in host memory: answers match, but reading an 18,000-token
  prompt takes 50 s rather than 7, since every block of a prompt step reads its head's
  spilled cells over PCIe again, and a token of reply at that length takes about 90 ms
  rather than 12. Streaming the spilled cells into VRAM once per step, and the read-once
  decode attention, are what bring those down; both belong to the decode work.

### Smaller cells

A q8_0 cache halves the bytes and a q4_0 cache quarters them, at a small cost in quality;
llama.cpp offers both. As built, on NVIDIA: `set_rows` quantizes each row's 32-value
blocks as ggml does, every attention kernel but the tensor-core one reads the blocks back,
and the step fills the Hadamard rotations llama.cpp turns Q, K and V by first. Qwen3 14B
answers as with f16 at q4_0; Qwen3 0.6B does at q8_0 and with q4_0 values, but not with
q4_0 keys, which are too coarse for a model that small. Apple refuses a quantized cache
still.
Going further, about 2 bits a value, is known to hold up when keys are quantized per
channel, across a block of tokens, before RoPE is applied, values per token, and the
newest tokens stay in f16 until they age out
([KIVI, Liu and others, 2024](https://arxiv.org/abs/2402.02750);
[KVQuant, Hooper and others, 2024](https://arxiv.org/abs/2401.18079)). At 2 bits Qwen3-32B's
6.5 GiB of cache in RAM at 40k tokens is about 0.9 GiB, some 35 to 40 ms a token over
PCIe rather than 280. It needs kernels that dequantize inside attention and apply RoPE as
they read a key, and a check of quality for each model family, so it follows q8_0 and
q4_0 once those are measured.

## Phase 3: read only the cells that matter, keep those in VRAM

### Bounded-error sparse attention

The cache is cut into blocks of 32 cells. For each block and KV head, a summary in VRAM
holds the elementwise minimum and maximum of its keys, 2 × head width values. For a query
`q` the largest score any key in the block can give is

```
ub = Σ_i max(q_i · min_i, q_i · max_i)
```

Attention scores every summary first, which reads a few percent of the cache, all in
VRAM. A block whose bound sits so far under the best score that its whole weight cannot
move the output by more than ε is skipped; the rest are read in full and attended exactly.
The skipped blocks' weight is bounded by `Σ 32 · exp(ub_j − m) / Z`, so the error in the
output is at most that times the largest value magnitude, and a program picks ε. With ε =
0 nothing is skipped and the answer is exact. The default is 10⁻³ for long contexts;
below the length where skipping pays, attention stays exact. This is the Quest method
([Tang and others, 2024](https://arxiv.org/abs/2406.10774)) with its top-k replaced by a
bound, so the error has a ceiling rather than a budget.

Now a block read from RAM is a real miss, and placement decides how many there are.

### What stays in VRAM

Each block gets a score, and the highest-scoring blocks fill the VRAM part of the cache:

- *From the tokenizer, before any step runs.* The first tokens and the beginning of the
  sequence are attention sinks, heavily attended in nearly every head; the chat
  template's special tokens, such as role markers, are attended at every turn. Their
  blocks are pinned. The tokenizer is what tells the planner which ids these are, for any
  model.
- *From attention itself.* The kernel already computes every read block's softmax mass;
  adding it into a per-block total costs one atomic per block and head. A block's score
  is a decaying average of that mass, the "heavy hitter" signal of
  [Zhang and others, 2023](https://arxiv.org/abs/2306.14048).
- *From recency.* The newest window, 1024 cells, stays, since a new token attends most to
  its neighbours.

Between steps, the program swaps the lowest VRAM block for the highest RAM block on a copy
stream, a few blocks a step, following the policy dovata wrote in the record, as
[`dovata-vram-cache.md`](dovata-vram-cache.md) recommends for who issues copies. The split
tensor of phase 2 becomes a block table: one base address per block, VRAM or RAM, which
the kernels read.

### Testing the tokenizer theory first

A token's key depends on the token and everything before it, separately in every layer
and head, so the same id can be crucial in one place and ignored in another. How much the
id predicts beyond sinks and special tokens is a question data answers: before phase 3,
log each cell's attention mass over real prompts on the 3090, and measure how well token
id, recency and past mass each predict the next step's mass. The placement score keeps
whichever signals earn their place.

### Prefixes the compiler plans (built in 2.0.19)

The cache keeps the token ids it holds, and a dereference whose prompt starts with them
keeps those cells, as far as they are pure, and reads only the rest. The compiler finds
the text every prompt of the program starts with, from string literals, the literal start
of an f-string and the left side of a `+`, and compiles it into the program; the program
reads it into the cache when it sets the model up and pins it, so `kv.slide` never drops
it and `kv.clear` keeps it. Reuse is always decided by comparing ids, so a wrong guess
about a prefix costs only the reuse, never a wrong answer.

## What changes

- *dovata.* The planner places capacity rather than `--ctx`, and phase 2's split tensors
  and ceiling; the process leaves the KV range of its shared memory uncommitted; the
  record carries the chunk size, the split and, in phase 3, the placement policy.
- *The compiler.* `dovata::kv`: its signals, handler table, `ContextFull` and cache
  operations, the RoPE shift kernel behind `kv.slide`; the step commits
  chunks and fills the mask for the cells in use; the op record's second base and split;
  the new attention kernel, and in phase 3 the summaries, the
  block table and the copies.
- *Programs.* Unchanged, unless they install `dovata::kv` handlers or catch
  `ContextFull`. A reply that used to end silently at a full cache now raises, so a
  program that relied on that sees an exception.

## Order

1. Phase 1 on both GPUs: capacity, growth, the mask, `dovata::kv` and `ContextFull`.
2. The new attention kernel, measured in VRAM alone, since it pays there too.
3. Phase 2's ceiling and split tensors, measured against the table above.
4. The attention-mass measurement, then phase 3 if the numbers support it.

## Instances (built in 2.0.22)

Programs on one model shared its one KV cache and scratch, which dovata allocated once,
while each kept its own record of what the cache held: two at once overwrote each other's
steps, and even taking turns one trusted cells the other had overwritten (measured: a
program asked for primary colors answered "France"). Now:

- `dovata add --instances N` holds the weights once and, for each instance, a KV cache,
  its spilled cells and a scratch arena; the VRAM the weights leave is split among the
  caches. The kernels change nothing: a program maps its instance's regions where
  instance 0's would be, since every address is a region's base plus an offset.
- A program claims a free instance with a lock on `instance-<i>.claim` in the model's
  directory, held until it exits; with every one claimed it shares one.
- Every step and cache operation holds `instance-<i>.lock`, whose first 8 bytes mark the
  program that used the cache last; a program that finds another's mark forgets what it
  thought the cache held and reads its conversation again.

A cache that grows by blocks, for each conversation, from a pool every instance draws on,
is the paged cache, still to come.

## Decided

- *Room for growth:* dovata counts committed cache only.
- *A full cache:* inference stops at once, wherever it is, and the program decides.
- *The sliding window:* an operation of `dovata::kv`, a library separate from `std::`
  in the manner of Unix signals, not a configuration option or a decorator.
- *The `dovata::kv` surface:* `handle`, `FULL`, `MEMORY`, `RESUME`, `STOP`, `slide`,
  `held`, `capacity`, `clear`, and handlers returning a disposition, as above.
- *Quantized cache:* phase 2 adds q8_0 and q4_0 cache kernels first. Lower precision,
  2-bit in the manner of KIVI, with keys quantized per channel before RoPE, values per
  token, and a recent window in f16, comes after measuring quality per model family
  (perplexity and needle retrieval) and the bytes saved over PCIe. Precision may then
  follow placement: f16 for recent and sink cells, q8_0 in VRAM, 2-bit in RAM.
- *Phase 3's ε:* on by default for long contexts, at 10⁻³, and a program may set it,
  0 for exact attention. Below the length where skipping blocks pays, attention stays
  exact; that length is to be measured on the 3090.

## Questions for Joe

None open.
