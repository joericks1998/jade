# dovata: all of a model's memory, reserved when it is added

Status: proposed 2026-12-16. Joe set the rule and when a split is asked for; "Questions for
Joe" lists what is open. Nothing here is built. NVIDIA first.

## The rule

*Every byte a model will use has a physical page when `dovata add` returns, in VRAM and in RAM,
or `add` fails.* During a reply nothing is allocated, mapped or pinned, so nothing can page
fault or run out of memory.

| when | what happens |
|---|---|
| `dovata add` | allocate every block, fill the weights, clear the KV cache and state, pin the RAM |
| a program starts | map those blocks |
| a reply runs | none of it |

A program has to map the blocks itself, since page tables belong to a process. The pages are
there already, so mapping loads nothing.

## Today

| memory | allocated | by |
|---|---|---|
| weights, KV cache, state and scratch in VRAM | at `add` | dovata |
| weights in RAM | at `add`, but not pinned: Linux may swap them out while no program runs | dovata |
| KV cache in RAM | during a reply, 1,024 tokens at a time (`jade.cu.commit`) | the program |
| expert slots and staging buffers | when a program starts | each program |
| buffers for attention, matmuls, picks and the page table | when a program starts | each program |

VRAM does not fault. `cuMemAlloc` takes physical memory at once: 1 GiB allocated and never
touched lowers the card's free memory by 1 GiB. Only CUDA's managed memory is paged in as it is
touched, and neither dovata nor a program uses it.

What the plan leaves out matters as much. Measured on the RTX 3090:

- *The card gives less than its size.* It is sold as 24 GiB, 24,576 MiB, and the driver reports
  24,115. The plan counts 24,576.
- *A program costs 270 MiB that no plan counts.* 256 of it is the CUDA context, which the driver
  takes for any process. About 14 is the program's own buffers.
- *The desktop and other programs* hold VRAM too.

## `dovata add`

### The model fits in VRAM

```sh
dovata add lightning.gguf
```

No flag is needed. All of it goes in VRAM, with a program's buffers and context counted. The
window, the most tokens a conversation may hold, is the trained length, or the longest that
fits when that does not. `add` says which, and the window is fixed from then on.

For Lightning on the 3090 as it is now, by arithmetic: 23,052 MiB for the model, less 18,173 of
weights, 1,714 of state, 76 of scratch and 14 of buffers, leaves about 3,075 for the KV cache.
At 6 KiB a token that is a window of about 520,000 tokens. The trained length is 1,048,576.

### It does not

`add` refuses, loads nothing, and prints splits that fit, each as a command to copy with the
size of every block. The user gives a split in two parts:

- *model parts:* `--offload-experts P`, the share of each layer's experts kept only in RAM. For a
  model without experts, a share of its layers; today dovata chooses them.
- *KV cache:* `--offload-kv P`, the share of the window in RAM, with `--ctx` for the window.

A split is reserved whole, like everything else. One that does not fit is refused, with the
block that did not fit and by how much.

## The blocks

Every block is dovata's. One set per instance, but for the weights, which all programs share.

- *Expert slots and staging* become regions of the plan. One program at a time has an instance,
  for a reply or longer (pull request 185), so no program can refill a slot another is reading.
  The table of which expert is in which slot moves to shared memory with them. The next program
  then finds the slots full rather than copying 8.1 GiB.
- *The table after a crash.* A program killed between a copy and the table leaves the two
  disagreeing. The table is marked before a move and cleared after it, and a program that finds
  the mark fills that layer's slots again.
- *A program's buffers* become a region. Their sizes come from the plan's ops, so the compiler's
  arithmetic for them moves to dovata, in one place.
- *The CUDA context* cannot be allocated ahead. `add` leaves 256 MiB free for each instance.
- *KV cache in RAM* is allocated whole. `jade.cu.commit` goes.

## Pinning RAM

- *dovata pins it,* once, for as long as it holds the model. `mlock` is limited to 8 MiB for a
  user by default, but `cuMemHostRegister` is not bound by that: it pinned 4 GiB here.
- *Each program still registers it,* to give its own GPU context addresses for it. For the 17.3
  GiB of an offloaded Lightning that is 4.5 million pages of 4 KiB. At the 0.05 to 0.14 s a GiB
  measured over 4 GiB, it is 0.8 to 2.5 s.
- *Pages of 2 MiB* make that about 8,900. They must be set aside by the system, best at boot, so
  dovata uses them when they are there and says so when they are not. How much time they save is
  to be measured before it is built.

## What this replaces

`dovata-context-limits.md` decided that dovata sets no window but the trained length, and that
memory is taken as a conversation grows. Here a window that does not fit is shortened or refused
at `add`, and `OutOfMemory` can no longer be raised by a KV cache that could not grow.

## Not covered

- *The swap file* for idle conversations moves pages between replies, not during a token.
- *Moving experts* into slots copies over PCIe while a reply runs. It allocates nothing. How it
  could cost less is a design of its own.
- *Apple's GPU,* whose memory is one pool.

## Order

Each is its own pull request.

1. Count what is really there: the driver's total, the context, and a program's buffers. `add`
   checks the whole sum.
2. KV cache in RAM allocated and pinned at `add`, and weights in RAM pinned.
3. A program's buffers, then the expert slots and staging, as regions of dovata's.
4. The refusal with splits that fit, `--offload-kv`, and the window that fits without flags.
   `jade-dovata-boot` in JadeOS adds models at sign-in and must handle a refusal.
5. Pages of 2 MiB, if measuring shows they pay.

## How it is checked

- *No allocation in a reply:* count the driver's allocation and register calls from a program's
  first token to its last, and the process's page faults. The first must be 0.
- *No late failure:* a model added to within a few MiB of the card's size runs a full window.
- *The heap:* fragmentation inside and between blocks, for each split.
- *Speed:* time to the first token and time per token, before and after each step.

## Questions for Joe

1. *When is a window too short to count as fitting?* With weights that nearly fill the card, what
   is left may hold only a few hundred tokens. Proposed: under 32,768 tokens, or the trained
   length when that is shorter, `add` treats the model as not fitting and asks for a split.
