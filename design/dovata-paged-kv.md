# dovata: a paged KV cache, one sequence per prompt

Status: decided 2026-12-02 with Joe, being built for jade 2.0.25 (PR #162).

## The problem

Each model instance has one KV cache, which holds one conversation at a time. A prompt
that another pushed out reads its whole conversation again on its next turn. Two prompts
on one model, taking turns, pay that every turn. The program's own structure, separate
prompt variables, says these are separate conversations, and the cache should agree.

## The model

Manage KV like heap objects, at a larger scale. The GPU is the CPU, VRAM its cache, DRAM
is DRAM, the disk is the disk.

- **A prompt owns a sequence.** Under the hood a prompt is `{ text, seq }`, where `seq`
  is a handle into the model's table of sequences. To the program it is still a string:
  every prompt operation is a string operation. Nothing above codegen knows pages exist.
- **A sequence owns pages.** The cache memory is split into fixed-size pages. A sequence
  has a page table, its pages in order, and its token ids, length and pinned prefix.
- **Pages are freed with their prompt.** A prompt is reference-counted like any heap
  value; when its count reaches zero its sequence's pages go back to the pool. A live
  prompt's pages are never discarded, only moved between tiers.
- **A move moves the table.** `prompt q = p` hands `p`'s sequence to `q`, which is why
  `p` is unusable afterwards (`typechecker/movecheck.rs`, built in 2.0.25).

## Cases

Each is decided as it comes up and recorded here.

| Program | Sequence |
|---|---|
| `prompt p = "..."` | a new, empty sequence; nothing is read until `?p` |
| `?p` | runs on `p`'s sequence: the longest prefix of the text it already holds is kept, the rest is read |
| `let r = ?p` then `p = p + r` | extends `p`'s sequence in place. The reply's tokens are already in the cache, written as the model made them; only the chat markers around them differ, a few tokens re-read |
| `prompt q = p` | moves `p`'s sequence to `q` |
| `prompt q = p + " more"` | `q` gets a new sequence. *Open:* share `p`'s full pages copy-on-write, or start empty and read. First build: start empty; sharing comes with per-page refcounts |
| `p` freed | its pages return to the pool |
| two sources on one model, `?a, ?b \|> f` | two sequences; neither pushes the other out |

## Pages

- **Size: 256 cells by default**, a plan parameter, a power of two of at least 64.
  - It is a multiple of every attention kernel's tile (the tensor-core kernel loads 64
    cells, the tile kernel 16, split decode cuts a range into 64 parts), so a tile never
    straddles pages and the kernels need one lookup, in `cell_at`.
  - It divides the 1024-cell commit chunk (4 pages) and the planner's 256-cell context
    steps (whole pages).
  - A slide drops whole pages from a sequence's table rather than copying rows; the
    surviving keys are re-roped by the existing kernel.
  - Waste is half a page per live prompt on average: for qwen3-0.6b, a 256-cell page
    across all layers is about 29 MB. A program with many prompts plans 64-cell pages.
- **A physical cell is `page × size + offset`.** Positions and the mask stay logical,
  per sequence; only the K and V addresses go through the table. `set_rows` already
  writes through an index; attention reads through the table.

## Tiers

| Tier | Like | Holds |
|---|---|---|
| VRAM | the CPU's cache | the sequences generating now |
| DRAM | RAM | recently used sequences, and an active one's overflow |
| Disk | swap | idle sequences, when RAM is full too |

- **VRAM and DRAM reuse the spill as built** (phase 2 of `dovata-kv-cache.md`). The pool
  is VRAM pages `[0, P_vram)`, then DRAM pages in the host region, committed by chunk
  (`jade.cu.commit`, `posix_fallocate`, `cuMemHostRegister`). `cell_at`'s test,
  `cell < split ? vram : ram`, works unchanged with `split = P_vram × size`. Kernels only
  ever see VRAM and DRAM pages.
- **Disk** is a swap file per model instance in dovata's directory, written and read with
  `pwrite`/`pread` on a background thread. A sequence must be promoted before it runs:
  disk → pinned DRAM → VRAM, on the copy stream. Consumer GPUs have no direct reads from
  disk.
- **Why KV may go to disk when experts may not.** Experts are shared and picked at random
  every layer of every token: from disk, a seek per layer per token. A KV page is private
  and read only while its sequence runs. An idle sequence costs nothing wherever it is,
  and comes back once, when it speaks. An *active* sequence reads every page every token,
  so it stays in VRAM, or DRAM at worst: measured about 7× slower from DRAM at 18k
  tokens, and a 4096-token context from NVMe would be about 70 ms a token.
- **Out of all three** is the only case that raises `kv.MEMORY`.

## Controls

The two knobs that decide how well this works are how much VRAM the cache gets and which
sequences leave it. Both are explicit.

### The VRAM budget

- **Default:** today's rule. Weights take VRAM first (MoE experts by their offload
  proportion), then the cache gets what is left, less dovata's 1 GiB reserve and the
  scratch.
- **Plan time:** `dovata add --kv-vram SIZE` caps the cache's VRAM; `--kv-vram 0` keeps
  it all in DRAM. `--kv-page CELLS` sets the page size. `--kv-disk SIZE` caps the swap
  file, and `--kv-disk 0` turns the disk tier off.
- **In the program:** `jade.toml`'s model table may lower the budget for one program
  (never raise it past the plan), for a program that shares the GPU.
- `dovata machine info` and `kv.capacity()` report pages per tier.

### The eviction policy

- **Default: least recently run.** When VRAM pages run out, the sequence that ran least
  recently moves down a tier, whole sequences first, VRAM → DRAM → disk. The running
  sequence and its pinned prefix never move.
- **Per prompt, through `use dovata::kv`:**
  - `kv.resident(p)` keeps `p` in VRAM until `kv.release(p)`: for a prompt the program
    knows is hot, such as a chat's history.
  - `kv.demote(p, kv.RAM)` or `kv.demote(p, kv.DISK)` moves it down now: for a prompt the
    program knows is done for a while.
  - `kv.tier(p)` says where it is.
- **Per program:** `jade.toml` may choose `evict = "lru"` (the default) or `"none"`,
  which raises `kv.MEMORY` rather than moving a sequence, for programs that must never
  pay a promotion.
- Phase 3 of `dovata-kv-cache.md`, scoring pages within an active sequence (attention
  sinks, heavy hitters, the recent window), is a later policy over the same table.

## As built: step 2, sequences on the host

- `codegen/infer/pages.rs` keeps the pool and up to 128 sequences per model, each
  with its table, length, pure and pinned counts and last tick. Handles carry a
  generation, so one taken back is caught.
- Until a prompt carries its sequence (step 3), each reply gets one from
  `__infer.conversation()` and ends it when done: its pages stay cached, and a new
  sequence takes whole pure pages from any other whose ids match. A consumer that
  stops a reply early leaves its sequence live until the slot is needed.
- When no page is free, the pool takes back a sequence's pages: an ended one's
  first, then a live one's, least recently run, and the pinned prefix's last. The
  live one reads its conversation again on its next turn. This is the interim
  before tiers (step 6), which move pages instead.
- The kernels are unchanged. Attention reads physical cells up to the highest the
  sequence uses, and the mask, built from its table, hides every other cell; the
  flash kernels already handle a block with every cell masked. Answers on the RTX
  3090 with qwen3-0.6b match the single cache exactly, with gaps between a
  sequence's pages and with two prompts interleaved. The cost is reading masked
  cells, which step 4's lookup in `cell_at` removes.
- A slide moves cells in place only when the sequence's pages lie in order and
  the pages it moves are its own; otherwise it is read again.
- The scripted model plans 16-cell pages, so tests reach several pages per prompt.
- Known cost: the partial page at the end of a shared prefix is read again, up to
  255 tokens of the pinned prefix per new prompt. Copying that page on write
  would remove it.

## As built: step 3, a prompt owns its sequence

- A prompt is still its text at runtime, a string, so every string operation
  works on it unchanged. The string object owns the sequence:
  `codegen/infer/owners.rs` keeps a table per model, a string's address and its
  sequence's handle, guarded by the model's lock. `__infer.seq(text)` gives the
  prelude the sequence, a new one the first time.
- The string carries `STR_OWNS_SEQ`, bit 62 of its trust word. Freeing it calls
  `jade.prompt.hook`, which the program installs at startup, and the sequence
  ends: its pages stay cached for another prompt until the pool needs them.
- `prompt p = ...` gives `p` a string of its own (`__infer.own`), since a
  literal is never freed and could not own one.
- Assigning a prompt variable emits `__infer.adopt(new, old)`: the new string
  takes the old one's sequence. `p = p + r` then continues the same sequence;
  the reply's cells are already there.
- A string dereferenced as it is, `?("...")`, gets a sequence for that reply,
  ended with it.
- The table only says where a conversation is likely cached. `next` keeps only
  cells whose ids match, so a sequence given to the wrong string costs reading
  again, never a wrong answer.
- Measured on the RTX 3090 with qwen3-0.6b: asking a 700-token prompt again
  after another reads only its reply, 30 tokens; a chat loop reads only each new
  turn; text identical to the single cache.

## As built: step 4, NVIDIA attention reads through the table

- The step writes its sequence's page table, an i32 per page, into the staging
  buffer and copies it to a VRAM buffer allocated once, `jade.cu.pages`, with the
  other inputs, so a recorded CUDA graph copies and reads the next step's.
- Every attention op gets the table's address in int 3 and the log2 of a page's
  cells in int 4, ints the attention kernels did not use. `K::paged` turns a
  sequence's cell into the cache's, `table[cell >> shift] << shift | low bits`,
  before `cell_at`, which applies the spill split to the physical cell as before.
  The four kernels, tile, tensor-core, one-token and split, look up each cell
  they load; every lookup is bounds-guarded.
- On NVIDIA the mask is by position again and attention reads the sequence's
  `pos + n` cells, none of another's. Apple keeps step 2's mask until step 5.
- Pages need only be a power of two dividing the cache: each cell is looked up
  on its own, so a page may be smaller than a kernel's tile.
- `attention_reads_cells_through_a_page_table` runs all four kernels over a cache
  with shuffled 16-cell pages, with and without a spill, against the same cells
  in order; it fails with the lookup removed.
- Measured on the RTX 3090 with qwen3-0.6b: a short prompt decoding beside a
  live 3,700-token one, 3.45 ms a token before, 2.72 after; one long prompt
  alone, no change (5.55 against 5.49). Text identical to the single cache.

## As built: step 5, Metal reads through the table

- The step writes its sequence's page table into `jade.infer.mtl_pages` and
  binds it to every attention op with `setBytes` at buffer 6; `i[3]` says it is
  there and `i[4]` is the log2 of a page's cells. `k_flash_attn` turns cell `j`
  into the cache's before it reads K and V. The mask is by position, as on
  NVIDIA; only the scripted model, which reads no cache, keeps the mask by cell.
- `setBytes` takes at most 4 KB, so the plan cuts a cache into at most 1024
  pages (`MAX_PAGES`), using larger pages for a longer cache.
- Not run: this machine has no Mac, and CI runs no Metal kernels. The source
  was checked with clang as C++ through a header standing in for Metal's: the
  same errors, all the header's, before and after. It needs a run on Apple
  Silicon before release.

## Layout

```
dovata/src/memplan/address.rs     KV tensors planned as a page pool: page size and count
compiler/src/infer/plan.rs        InferPlan.pages
compiler/src/infer/prelude.jde    reply / reply_pieces / reply_stream run on a sequence
compiler/src/infer/rewrite.rs     ?p passes the prompt's sequence with its text
compiler/src/mir/                 prompt is a heap object { text, seq }, not a str
compiler/src/codegen/memory/      its layout, and its free releasing the sequence
compiler/src/codegen/infer/
  pages.rs                        new: the pool, the tiers, the table of sequences
  next.rs                         one sequence at a time; kv_owner / kv_len / kv_ids /
                                  kv_pure and the conversation counter go
  mod.rs                          fill_inputs writes physical slots from the table
  nvidia/kernels.rs, mod.rs       the lookup in cell_at; the table in device memory at a
                                  fixed address, so CUDA graph replay still works
  metal.rs, infer/kernels.metal   the same lookup (unified memory: no DRAM tier)
  scripted.rs                     reads the prompt from the sequence
compiler/src/dovata/kv.jde        resident / release / demote / tier, per prompt
```

The allocator is per process, per model instance. Processes sharing one pool would need
a dovata daemon; not in this PR.

## Order

Each lands as its own commit, tested before the next.

1. This note.
2. `pages.rs` and `next.rs` on sequences, on the host, tested with the scripted model.
3. The prompt as `{ text, seq }` through MIR, codegen and the prelude.
4. NVIDIA: the table lookup in `cell_at`, the table in device memory; checked against
   the CPU softmax in `nvidia/tests.rs` with shuffled tables.
5. Metal.
6. Tiers: VRAM/DRAM placement on the spill, then the disk swap file, then the controls.
7. The slide on pages, and instances.
