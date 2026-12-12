# dovata: no context limit but the model's and the user's

Status: direction decided 2026-12-12 with Joe. The reply limit is removed on branch
`context-limits`; the rest is proposed.

## Decided

- *dovata sets no context limit of its own.* A limit is the user's to set, with `--ctx`.
- *Past the model's trained length is an error,* since replies get worse there with no
  sign of it.
- *Memory is dovata's job.* It finds room for a conversation wherever the machine has
  it. When the machine has none left, the program gets one error, at run time, from the
  allocation that failed.
- *A reply has no length limit* unless the program calls `set_max_tokens`. Built: a reply
  that never ends now stops at the first of the two errors below.

## Today

| Limit | Where | What happens |
|---|---|---|
| The trained length, `<arch>.context_length` | `trained_ctx` in `memplan/graph.rs` | `ContextFull`, reason `"capacity"` |
| 4096, when the file gives no trained length | `FALLBACK_CTX` | the same |
| What fits when the model is added | `plan_to_fit_with`'s search | a shorter cache, a note in the plan, then `ContextFull`, reason `"capacity"`, though the cause is memory |
| Host memory, as the cache grows on NVIDIA | `jade.cu.commit` | `ContextFull`, reason `"memory"` |

The third row is the one to remove. On NVIDIA the planner counts the whole cache past
VRAM against the machine's RAM, although dovata leaves that memory uncommitted and the
program takes it 1024 cells at a time. So a cache is cut short at `dovata add` for memory
no conversation has asked for.

## The plan

The cache's addresses stay constants of the program, because the trained length is known
when the model is added. The plan always reserves that many cells, or `--ctx` when it is
set. Reserved cells cost address space; only used ones cost memory.

### Planning

- `plan_to_fit_with` stops searching for a shorter cache. Regions that hold only cells the
  program commits as it runs do not count against the target's memory.
- `FALLBACK_CTX` goes. A file with no trained length is refused by `dovata add` with a
  message asking for `--ctx`.
- `--ctx` above the trained length is refused, since a conversation could never use it.
- `dovata add` still refuses a model whose weights or scratch do not fit: no program
  could run it.
- A target told to use VRAM only has nowhere to grow. Its cache is the part that fits,
  and filling it is the memory error, not the context one.

### The mask

A step's mask is an input of `[n_ctx, n_tokens]` f16 values, in the scratch and again in
the program's staging memory. At 512 tokens a step that is 40 MiB for 40,960 cells, but
1 GiB for a model trained to 1M tokens. Reserving the trained length must not cost that,
so the mask has to stop depending on `n_ctx` before the planner changes. This is the
largest piece of kernel work here.

### Running out

A step needs its conversation in VRAM or RAM. The swap file only makes room, by taking
conversations that are not running. So an allocation tries, in order: a free page; a
finished conversation's page; moving an idle conversation down a tier; more RAM. When all
four fail, that is the memory error.

`posix_fallocate` fails cleanly when `/dev/shm` is full, but can also succeed and leave
the machine so short that Linux kills a process. Before it commits a piece, the program
reads `MemAvailable` and treats too little as a failure.

### The errors

| Class | Means | Fields |
|---|---|---|
| `ContextFull` | the conversation reached the trained length or `--ctx` | `held`, `capacity`, `reason` (`"trained"` or `"limit"`), `partial` |
| `OutOfMemory` | dovata could not get memory for the conversation | `held`, `needed` (bytes), `partial` |

`kv.FULL` and `kv.MEMORY` keep their handlers, so `kv.slide` can still make room in either
case. With no handler, `kv.FULL` raises `ContextFull` and `kv.MEMORY` raises `OutOfMemory`.
A program that catches `ContextFull` and reads `reason == "memory"` must change.

The allocation runs in the program, on memory dovata reserved, so the program raises the
error. A request to the dovata process on each growth would add a round trip and gain
nothing.

## Order

1. The reply limit. Built.
2. `OutOfMemory`, and `ContextFull`'s two reasons, on the scripted model first.
3. The mask no longer sized by `n_ctx`, with the PTX and SASS inspected before and after.
4. The planner reserves the trained length; `FALLBACK_CTX` and the search go.
5. The `MemAvailable` check, then a run on the 3090 that fills VRAM, then RAM, then gets
   `OutOfMemory`, and a look at the heap's fragmentation.

## Open

- *Apple.* macOS backs shared memory lazily with its compressor and swap, so an
  allocation there rarely fails; the machine slows down instead. `OutOfMemory` on a Mac
  needs a threshold of free memory, to be chosen on real hardware.
- *`/dev/shm` is half of RAM by default,* so the cache can run out of room there while
  the machine still has some. `memfd_create` has no such limit, but a program would need
  the descriptor from dovata rather than a name.
