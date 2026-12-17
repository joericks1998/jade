# dovata: VRAM as a cache over RAM

Status: proposed 2026-11-15; Joe answered its questions on 2026-12-01 (see *Decided*) and
chose MoE experts as the first build, below. Nothing here is built yet. It covers discrete
GPUs, NVIDIA first; on Apple, RAM and the GPU's memory are already one pool.

Joe set the direction:

- *dovata treats RAM and VRAM as one pool*, and manages it aggressively enough to come as
  close as the hardware allows to running from VRAM alone.
- *The GPU does all the computation.* Joe's experiments found that the CPU's slowness
  outweighs what running part of a model on it saves, so there are no CPU kernels.
- *Programs and the compiler decide nothing about memory.* A program's addresses are
  virtual; dovata decides what is in VRAM.

So the job is a cache: VRAM holds the bytes the GPU reads most, RAM holds everything, and
dovata decides what moves when. This doc replaces decision 4 of
[`v2-gpu-targets.md`](v2-gpu-targets.md), which put counted holds in the prelude.

## The limit

Each token, the GPU reads every weight it uses. A byte already in VRAM comes at VRAM
speed; a byte that is not must cross PCIe first. With copies running while the GPU
computes, a token takes the longer of the two:

```
time per token ≥ max( resident bytes / VRAM speed,  missing bytes / PCIe speed )
```

| | RTX 2000 Ada, product | RTX 3090, demo and test |
|---|---|---|
| VRAM | 16 GB | 24 GB |
| VRAM speed | 224 GB/s | 936 GB/s |
| PCIe | 4.0 x8, about 16 GB/s | 4.0 x16, about 32 GB/s |
| one GB missing from VRAM costs, per token | about 62 ms | about 31 ms |

Qwen3 32B is 19.8 GB at Q4_K_M. On the product card about 14 GB of it fits beside the
cache, so if every token pulls the other 5.8 GB across again:

```
max( 14 GB / 224 GB/s,  5.8 GB / 16 GB/s ) = max( 62 ms, 362 ms ) = 362 ms a token
```

That is the number to beat. Every lever below does one of two things: makes fewer bytes
cross per token, or makes each byte that crosses serve more than one token.

`dovata plan` should print this bound for each model on each machine, so every change is
measured against the hardware rather than against the last version.

## The levers

### 1. Each byte that crosses serves several tokens

A layer copied into VRAM serves every token in the step that reads it. Reading a prompt
already runs hundreds of tokens per step, so it pays the copy once for all of them.
Generating a reply runs one token per step, so it pays the copy every token. Two ways to
put more tokens in a generating step:

- *Speculative decoding.* A small draft model, kept wholly in VRAM, guesses the next few
  tokens, and the large model checks all of them in one step, keeping the ones it agrees
  with. Each streamed byte then serves as many tokens as the draft guessed right. It
  gives the same reply the large model alone would; see
  [Leviathan and others, 2023](https://arxiv.org/abs/2211.17192).
- *Batching conversations.* Several conversations on one model step together, so one copy
  serves each of them. Today a model holds one conversation at a time, so this needs a
  cache per conversation first.

### 2. The right things stay resident

The cache's policy, by kind of memory:

- *A dense model's layers are read in the same order every token,* so least recently used
  is the wrong rule. With room for 3 of 4 layers, LRU always evicts the layer needed next:

  ```
  read 1 2 3 → full; read 4, evict 1; read 1, evict 2; read 2, evict 3 ...
  every read misses
  ```

  Instead dovata pins as many whole layers as fit and streams the same remaining layers
  through a few staging slots every token. Three of four layers then hit every time.
- *Experts* in a mixture-of-experts model are kept by how often they are picked. The
  program's kernels count picks in a table in shared memory; that is a signal, and dovata
  makes the decision.
- *The KV cache* moves in blocks of tokens. A live conversation's blocks stay; an idle
  one's go to RAM and come back when it speaks.
- *Whole models* leave VRAM when nothing has used them for a while and another needs the
  room. Weights never change and are already in RAM, so leaving copies nothing back.

### 3. PCIe never idles and runs at full speed

- The layer order is known, so the next missing layer starts copying while the current
  one computes, into a second staging slot.
- Copies run at full speed only from page-locked host memory, so dovata locks its RAM
  copies, with `mlock` in its own process; a program that copies from them registers its
  mapping with `cuMemHostRegister`, which "page-locks the memory range" per the
  [driver API](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__MEM.html).
- Copies go in large pieces, on a stream of their own, so the GPU's copy engine works
  while its compute units do.

### 4. Fewer bytes per weight

The RAM copy stays quantized, so a Q4_K_M weight crosses PCIe as about 5 bits, not 16:
Qwen3 8B's Q4_K_M file is 5.03 GB for 8.2 billion weights.
A colder layer could cross in a smaller quantization still, which trades answer quality
for speed. That is Joe's call; nothing here does it unless he says so.

## Who does what

- *dovata* owns all of it: one VRAM pool from the driver, the RAM copies in locked shared
  memory, the placement table, and every decision about what is resident. It publishes
  the table with a generation number in a small shared page that programs map by name,
  and it frees nothing a program might still read, by the leases below.
- *The program* runs every op on the GPU and follows the table. Before a layer's kernels
  it makes sure the layer is where the table says.
- *The compiler* writes the step and the kernels. It decides nothing about placement.

One question is who issues the copies:

- *The program issues them,* following the table: the copy for layer i + 1 goes on its
  copy stream while layer i computes. Fast and simple, since the program already runs
  everything else on its GPU stream. The program does the copy, but dovata chose it.
- *dovata issues them* in its own process, and the program's GPU waits on dovata's
  events before each layer. CUDA shares events between processes with
  `cuIpcGetEventHandle`, in the
  [driver API's memory functions](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__MEM.html).
  The program then does no copying at all, but each layer needs a handshake in both
  directions: dovata's "layer ready" and the program's "slot free".

The recommendation is the first, measured against the second on the 3090 if the
handshake turns out cheap.

## Leases: freeing nothing a program might read

No CUDA call lets dovata unmap another process's memory or ask who still maps it, and
freeing memory another process has open is undefined, per the
[driver API](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__MEM.html). So the
program says what it holds, and dovata waits for it:

1. Before it opens dovata's memory, a program writes a lease in the model's clients
   directory: a file named by its pid, holding the process's start time, so a pid the
   system reuses is not mistaken for it.
2. When dovata moves something, it bumps the table's generation and signals each program
   with a lease. A thread in the program waits for that signal, takes the model's lock,
   which is free between tokens, closes what the new table no longer uses, and writes the
   generation it has caught up to in its lease. It answers within one token, even while
   the program's own code waits forever on input.
3. dovata frees old memory once every live lease has caught up, and drops the lease of a
   process that has exited.

None of it is the compiler's: the thread and the lease are part of the NVIDIA support code,
as mapping the model is part of Apple's today.

## MoE experts: the first build

A mixture-of-experts model reads only the experts each token's router picks, so most of its
weights sit idle in any one token, and it is the model that most rewards a VRAM cache over
RAM. Qwen3-30B-A3B, the test model, has 48 layers of 128 experts, 8 picked a token; an
expert's three matrices are about 3 MB at Q4_K_M, so a token reads about 1.1 GB of experts
out of some 17 GB.

### What the usage data says

Joe's routing study of Qwen3-Coder-30B-A3B (`dovata/docs/moe-expert-offload.md`) found that
expert use follows roughly a finite exponential distribution: a layer's hottest experts are
picked far more than its coldest, but every expert is picked often. So:

- *Disk is out.* An expert offloaded to disk is pulled back too often to pay.
- *RAM is in.* With fast RAM and PCIe 5.0, an expert in RAM costs a PCIe read when it is
  picked, and the exponential shape means keeping the hottest experts in VRAM and
  offloading from the cold end keeps those reads few.

(That doc calls the distribution near-uniform. That is a misreading of its own numbers,
and this section supersedes it.)

### The contract: a priority order and a proportion

- *Each model that offloads experts supplies a priority order:* for each layer, its expert
  ids, most used first. dovata's `moe::ExpertOrder` already reads and checks this asset
  (`expert_order`, a permutation per layer). A model with no order offloads no experts.
- *The user picks the proportion to offload,* a flag of `dovata add`, and dovata places
  each layer's experts by rank: the first `(1 - P) × n_expert` in VRAM, the rest in RAM.
  The default, proposed: the smallest proportion with which the model fits beside its KV
  cache, 0 when it fits whole; a user who wants more cache, or a smaller card, raises it.
- *Orders are made by counting picks.* A program run over a sample of text counts each
  layer's router picks on the GPU and writes the order; dovata ships orders as model
  assets, as it ships the Qwen3-Coder-30B one today.

### Phase A: a static split, read over PCIe

- *dovata* splits each expert tensor (`ffn_gate_exps`, `ffn_up_exps`, `ffn_down_exps`)
  by expert: the resident ones packed in VRAM in priority order, the rest packed in a
  page-locked host region, as a KV cache tensor's cells are split today
  (`AddressEntry::spill`). The plan records the order and the split.
- *The program* builds, for each expert tensor, a table of every expert's device address,
  VRAM or mapped host memory, and `k_mul_mat_id` and `k_mul_mm_id` find an expert through
  it rather than at `base + e × nb2`. A cold expert is read where it is, over PCIe.
- Nothing is copied while the model runs and nothing waits on the host, so a token is still
  one CUDA graph. It is lossless: the same weights, read from another place.

The cost is the picked cold experts' bytes over PCIe each token: about 1.1 GB times the
share of picks that land on offloaded experts, which the exponential shape keeps well
under the share of experts offloaded. At 50 GB/s, PCIe 5.0 in practice, every 100 MB of
cold picks costs 2 ms a token; at the 3090's PCIe 4.0, about 4.

### Phase A as built, measured (2026-12-01)

Built in jade 2.0.22's branch: the pick counter and `dovata::experts`, the split, the
expert tables, and `dovata add --expert-order FILE --offload-experts P`. Qwen3-30B-A3B at
Q4_K_M on the 3090, PCIe 4.0 x16, 720 cells, a reply counting from 1:

- *Everything in VRAM:* 14.5 ms a token. The expert matmuls are far from the 2 to 3 ms the
  active weights allow; that is kernel work, held back for now.
- *Half of each layer's experts in RAM,* by an order counted over the docs (120k tokens):
  57 ms a token, the replies unchanged, `dovata check` passing. On the docs themselves 7%
  of picks land in RAM; on this reply 69% do, some 760 MB a token at about 18 GB/s. So
  the kernels read RAM at close to PCIe's speed, and the order is what failed.
- *Within one workload the skew is extreme:* a layer uses 58 of its 128 experts in the
  whole 257-token reply, and an order counted from the reply itself would send 0.1% of
  its picks to RAM with half the experts offloaded, 5% with three quarters.

So a fixed order, counted once over one kind of text, does not carry to another: the
working set moves with the task. That is phase B's case: slots that follow the working
set as a conversation goes, from the counts the kernels already keep.

### Phase B as Joe chose it: the ranking follows use (built 2026-12-01)

Rather than a fixed order, the ranking is updated as the program runs, and the order a
model gives, if any, is only where it starts, so any MoE model can be offloaded:

- dovata keeps every offloaded expert tensor whole in host memory and leaves VRAM free
  for `1 - P` of each layer's experts, slots the program allocates itself: slots whose
  contents change belong to the one program that changes them, so two programs on a
  model never rewrite each other's.
- After every prompt step and every 16 steps of one token, the program reads the pick
  counts, decays each expert's score by half every 256 tokens and adds its new picks,
  and while the best expert outside a layer's slots scores more than the worst inside by
  2 picks or a quarter, whichever is more, copies it into that slot in each of the
  layer's tensors and points the tables at it; at most 2 experts a layer after a step of
  one token, any number after a prompt. The copies and the table go on the step's
  stream, so nothing waits mid-step and a token is still one CUDA graph
  (`compiler/src/codegen/infer/nvidia/experts.rs`).

Measured as above, no order given:

| | ms a reply token, 720 cells | 7,920 cells | prompt of 720 tokens |
|---|---|---|---|
| everything in VRAM | 14.5 | 16.4 | 1.8 s |
| half offloaded, fixed order (phase A) | 57.2 | 59.1 | 11.9 s |
| half offloaded, ranking by use | 15.9 | 17.3 | 10.2 s |
| three quarters offloaded, ranking by use | 24.0 | 25.0 | 15.0 s |

Replies are the same in every row. A prompt still pays: it picks nearly every expert of
every layer before the slots can follow, and the first prompt also fills the slots.
Who issues the copies, the program or dovata, is still to be measured against each
other; this is the program's version.

### Staging for prompts (built 2026-12-01)

`bench_experts_over_pcie` measured why a prompt paid: a step of one token reads an
offloaded expert along its rows at 16 GB/s, three quarters of the copy engine's 21.7, but
a prompt's tile kernel reads it across rows, a few bytes a row, at 0.9 to 1.4 GB/s. So a
step of more than one token now copies each layer's experts not in slots into one of two
staging buffers with the copy engine before the layer's first expert matmul, every expert
on 64 KB, and reads them through a second table; the copies for layer l + 2 run on their
own stream while the layers between compute. dovata reserves the two buffers' VRAM and
puts offloaded expert tensors on 64 KB in host memory.

| prompt, half offloaded | before | staged | all in VRAM |
|---|---|---|---|
| 720 tokens | 10.2 s | 3.5 s | 1.8 s |
| 7,920 tokens | 27.2 s | 20.4 s | 18.5 s |

What is left of a long prompt is the tile kernel itself, slow from VRAM too:
`design/weight-layouts.md`.

### Pages filled on the GPU (built 2026-12-17)

Joe's design, which replaces the ranking every 16 tokens above: a fixed pool with a buffer in
it, so that an expert a token needs always has somewhere to go, and the popular ones stay.

*What the picks say.* Qwen3-30B-A3B's picks were recorded for 1,500 reply tokens of five kinds of
text, each token's 384, and replayed against several policies:

| share of picks not in VRAM | 30% of experts there | 50% |
|---|---|---|
| ranking by use, every 16 tokens | 29.7% | 12.4% |
| a buffer of 48 pages for all layers | 30.3% | 11.8% |
| half of each layer's pages a buffer | 14.7% | 4.7% |

Of a token's picks, 49% were picked by the token before and 88% by one of the last 16. So a pick is
the best sign of the next one, and a buffer smaller than one token's misses keeps nothing. Filling
the pages again by score after each prompt cost more copies than it saved, so a prompt leaves them.

*How it works.*

- The plan has a region for the pool (`dovata::memplan::ExpertPool`): each layer's pages, tables of
  what is in them, and the two staging buffers. One page holds one expert, all its tensors side by
  side, at its exact size, so none of the pool is lost to rounding. `dovata add` fills it.
- Before a layer's first expert matmul, `k_expert_swap` scores the layer's experts and gives each one
  picked a page. The best half by score stay, and a missing one takes the page of the one picked
  longest ago among the rest. Nothing is written back, since RAM has every expert.
- `k_expert_fetch` then copies the missing ones in: 4,096 threads, 16 bytes at a time. It reads RAM at
  24.6 GB/s for one expert, against 25.4 for the copy engine and 15 to 16 for a matmul reading it
  where it is. The CPU does nothing, and a token is still one CUDA graph.
- With more experts picked than a layer has pages, the rest are read where they are.

*A program that is killed.* The pages to fill are listed in the region before the tables name their
new experts, and the list is cleared as the step ends. The next step fills what is listed. Killed
at eight moments of a reply, programs left up to 179 pages listed, every other page matched its
expert in RAM, and the next program's replies were the same.

*What it costs.* With nothing missing the two kernels take about 10 µs a layer, half a millisecond a
token for 48 layers. On an RTX 3090, the mean of three 300-token replies, which are the same in
every row:

| ms a token | Qwen3-30B-A3B before | now | Lightning before | now |
|---|---|---|---|---|
| every expert in VRAM | 11.2 | | 8.1 | |
| 50% | 15.7 | 13.5 | 16.6 | 13.3 |
| 30% | 21.5 | 17.4 | 22.1 | 17.3 |
| 7%, 9 of each layer's 128 | 38.1 | 32.1 | | |

Lightning spends about 5 ms a token on PCIe at 50% where Qwen3 spends 2: its experts are twice the
size, and by that time about one pick in six misses.

### Phase B: cache slots filled on the GPU (the first proposal, not built)

Each layer gets `C` slots in VRAM beside its resident experts. A cold expert picked by a
token is read from RAM once and written into a slot in the same pass, so the next tokens
that pick it read VRAM.

- *No host sync.* dovata 2.x's offload engine ran its policy on the host, so it read each
  layer's picks back to the CPU: 48 stalls a token, and it ran slower than offloading whole
  layers. Here a small kernel after each router assigns slots on the GPU, from a table of
  which expert is in which slot and when it was last picked, and rewrites the expert
  address tables; the matmul then reads a missing expert from RAM and writes it to its slot.
  The graph stays one graph.
- *Who copies.* Joe asked that the program issuing copies and dovata issuing them be
  measured against each other. For experts, any copy issued from a host process needs the
  picks on the host, which is the stall above, so experts are filled by the kernels
  themselves. The comparison applies to what moves on a schedule the host knows: a dense
  model's streamed layers, and the KV cache's blocks.
- *Policy.* Slots evict the least recently picked expert; the resident set never moves.
  Whether frequency should count too is measured on long replies.

### Phase C: colder experts in fewer bits, opt-in

There is good evidence that the experts picked least can be quantized further with little
loss. A `dovata add` flag, off unless the user gives it, keeps the offloaded experts in RAM
at a smaller type, which halves or better what crosses PCIe; the kernels read each expert
at its own type. It changes answers, so it is never on by default.

### Order

1. The pick counter and the order for Qwen3-30B-A3B, and the model's baseline whole in
   VRAM on the 3090.
2. Phase A, measured at several proportions with `--vram` capping the 3090: tokens per
   second and bytes over PCIe a token, against the share of picks that miss.
3. Phase B, measured the same way, and on long replies.
4. Phase C, with quality measured per model (perplexity and needle retrieval).

The KV cache per conversation, which Joe chose, comes after; with it, conversations that
step together share each cold expert's read.

## What changes

- *dovata* plans VRAM as resident layers plus staging slots, not one fixed placement, and
  stops refusing models larger than VRAM. Its CUDA plan's note that partial placement is
  deferred, in `dovata/src/memplan/README.md`, is what this settles.
- *The plan's addresses.* Today a tensor's region and offset are constants of the
  program. With a cache, a streamed layer's address is a staging slot that changes from
  token to token. The op table keeps naming tensors, and the program reads each one's
  current address from dovata's table when the step starts.
- *The compiler* writes no CPU kernels, and nothing about memory.

## Decided

- *First build:* MoE experts in VRAM over RAM, as above.
- *Disk:* experts are never offloaded to disk; RAM over fast PCIe only.
- *Offloading contract:* a model supplies a priority order of its experts by index, per
  layer; the user picks the proportion offloaded, with a default dovata sets.
- *Who copies:* measure the program issuing copies against dovata issuing them. Experts are
  filled by the kernels, for the reason in phase B; the comparison is made for streamed
  layers and KV blocks.
- *Colder weights in fewer bits:* yes, opt-in per model, by flags given when the model is
  added to dovata.
- *Conversations:* a KV cache per conversation, so conversations can step together and
  share each streamed byte.
- *Speculative decoding:* not decided; it is not needed for the MoE build.

## Questions for Joe

1. The default proportion: the smallest with which the model fits beside its KV cache, as
   proposed above?
