# dovata: one record of the KV cache, shared by every program

Status: proposed 2026-12-17, for Joe to review. Nothing of it is built.

It is step 3 of [`dovata-shared-pool.md`](dovata-shared-pool.md), "the record in shared memory",
worked out. Batching across programs, step 4, is left for later; this note only makes it possible.

## The problem

The cells of the KV cache and the rows of Mamba state are already shared: they are dovata's pool,
and every program maps it. What says what is in them is not. Each program keeps its own *record*:

| record, today in each program | what it says |
|---|---|
| `jade.infer.kv.seqs` | each conversation: free, live or ended, its length, its page table and its flags |
| `jade.infer.kv.refs` | how many conversations list each page, and each page's tier and copy |
| `jade.infer.kv_ids` | the token id in every cell |
| `jade.infer.rs.*` | each row of Mamba state: its conversation, the ids it has read, when it last ran |
| `jade.infer.kv.tick`, `kv.gen` | the clock of last use, and the generations that catch stale handles |

So a program that gets the turn back cannot trust any of it, since another program may have
written the same cells meanwhile. It forgets everything (`kv_forget_all`) and reads its
conversation again. That is why a turn lasts a whole reply, why two programs reading again can word
a reply differently, and why `--instances` exists: to give programs caches of their own.

## The idea

Move the record into a shared memory object that dovata makes at `dovata add`, beside the pool, and
that every program maps read-write at the same offsets. The compiled code that reads and writes the
record stays almost as it is: it already addresses it as words in a table, so only where the table
is changes.

- *A conversation still belongs to one program.* Each carries its owner, the program's process id and
  start time, as leases do. Only its owner runs it or ends it. Joe's rule holds: each conversation's KV
  is its own.
- *A page may be shared,* as it is between conversations of one program today: two conversations that
  start with the same text list the same pages, counted in `refs`. Across programs that means a
  system prompt read by one program is read once for all of them. Joe allowed this for programs of
  one user on 2026-12-16; programs of different users never share a model, since dovata is per user.
- *An ended conversation's pages stay cached* for anyone whose prompt starts the same way, as today,
  whichever program ended it.

## The record

One shared memory object per model, `/dovata.<hash>.record`, fixed in size at `add`. Every word is an
`i64`, and nothing in it is a pointer, since each program maps it at its own address.

| part | size | holds |
|---|---|---|
| header | 64 words | format, the clock, generations, the change under way (below), counts |
| conversations | `SEQS × (11 + pages)` words | as `kv.seqs` today, plus 2 words: the owner's pid and start time |
| pages | `pages × 4` words | as `kv.refs` today |
| token ids | `cells` words | as `kv_ids` today |
| state rows | as `rs.*` today | plus the owner of each |

For Nemotron 3.5 Lightning at its default window, 299,520 cells in 585 pages of 512, that is about
0.6 MiB of conversations and 2.3 MiB of ids, held once rather than in every program. The swap file's cells
need ids too; see "The swap file" below.

`SEQS` is 128 today for each program. Shared, it is 128 for the model, so it should grow: 512
conversations cost 2.3 MiB at Lightning's size.

## Who changes it

Only the program that holds the model's turn, the `flock` on the instance's lock file, which already
makes steps take turns. Everything that changes the record moves inside the turn:

- *A step,* as now.
- *Ending a conversation* when its prompt's text is freed, which today takes only the program's own lock.
  It takes the turn too, briefly. Freeing a prompt then waits for another program's step, at most one step.
- *Asking dovata for memory ahead,* which reads how many pages are used, may read without the turn: a
  number a little out of date only asks for a page too many or too few, and the next step asks again.

Inside one program, the model's mutex still orders its own threads, and the turn is taken inside it,
as now. ThreadSanitizer checks the threads; the turn is the only lock between programs.

## When a program dies

A program can die with the turn, in the middle of changing the record (`SIGKILL`, a crash, or
dovata's 30-second rule for a stopped one). The lock is released by the kernel, so the next program
gets the turn and must find the record whole.

- *A change is marked before it starts.* The header's "change under way" word holds the conversation
  being changed and the owner's pid. The program clears it when the change is done.
- *The next program to take the turn repairs.* If the word is set and its pid is gone, it drops that
  one conversation, counts `refs` again from every conversation's page table (it is derived, so it can
  always be rebuilt), and clears the word.
- *A step cut short* may have written cells past a conversation's length. A length is written only after
  its step, so those cells are not counted, as now.
- *A dead program's conversations* are found the same way, by an owner whose pid is gone, and ended:
  their pages stay cached for prompts that start the same way.

This is the expert pool's pending list again, for the cache.

## Taking turns

With the record shared, a program that gets the turn back finds its conversations as it left them, so
`kv_forget_all` and reading again go. Two things follow:

- *A turn no longer has to last a reply.* It can be a step, or a few, which is fairer between programs.
  Switching still costs the GPU a change of context between processes, so the length is a setting to
  measure, not a rule.
- *`--instances` goes.* Its only purpose was a cache that no other program writes.

## What stays in each program

- *Which string owns which conversation* (`jade.infer.owners`): string addresses mean nothing in another
  process. It maps the program's strings to conversation handles in the shared record.
- *Its batch queue,* until batching across programs.
- *Its saved prompts* (`.jade-cache`), which are files beside the program.
- *The GPU's page table for a step,* built from the record when the step starts, as now.

## The swap file

Today each program has its own swap file, so a page in it is that program's. With a shared record, a
page that moved to disk must be readable by the next program that has the turn. Two choices:

1. dovata makes one swap file per model at `add`, of `--kv-disk` bytes, which every program opens.
2. The disk tier goes on NVIDIA, where RAM already backs VRAM, and stays only on Apple.

The first keeps what exists. Joe to decide.

## Order

Each a pull request, checked before the next.

1. *The record's layout in dovata:* the object made at `add`, its size in the plan, and its name in the
   model's record. Programs ignore it.
2. *Programs use it,* with `kv_forget_all` kept, so nothing changes but where the record lives. Every
   golden example, threadcheck and the GPU checks pass unchanged.
3. *The owner and the repair:* the owner's words, the change-under-way word, ending a dead program's
   conversations. Checked by killing programs in the middle of steps, as for the expert pool.
4. *Turns without reading again:* `kv_forget_all` goes, ending a conversation takes the turn, `--instances`
   goes. Checked with two programs that take turns mid-conversation: each reads its prompt once, and its
   reply is worded as alone.
5. *Shared prefixes across programs:* a program's prompt takes pages another program read. Checked by
   two programs with the same 2,000-token system prompt: the second reads only what is new.
6. *The swap file,* as decided.

## How it is checked

- *Same replies:* every golden example, and two programs at once on Qwen3 0.6B and Nemotron 3.5 Lightning
  give the replies each gives alone, word for word, which today they may not.
- *Read once:* `kv.read()` counts the tokens a program read; with two programs taking turns it equals
  their prompts.
- *Dying:* programs killed at random in the middle of steps while others run; the others' replies do not
  change, `refs` matches the page tables, and no page is lost.
- *Threads:* threadcheck, and the full signal test from 2026-12-17 run again.

## Open questions for Joe

1. The swap file: one per model from dovata, or no disk tier on NVIDIA?
2. How long a turn should be once switching is free: a reply, a few steps, or one?
3. `SEQS` for the model: 512, or set at `dovata add`?
4. Is sharing pages of the same text across programs of one user still wanted? It is what makes a
   common system prompt cheap, and it is also the one way one program's text can affect another's
   cache, though never its answers, since cells are only shared when their ids match.
