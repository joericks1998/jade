# dovata: one record of the KV cache, shared by every program

Status: proposed 2026-12-17, revised the same day after Joe's review: the KV cache is one pool per
model, used by every program and every thread that calls the model. Nothing of it is built.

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

- *One pool per model.* Every program and every thread that calls the model takes its pages from the
  same pool, under one record. Threads of one program already do; the record in shared memory makes
  programs do the same. Programs of different users never share a model, since dovata is per user.
- *Pages belong to the pool, not to a program.* Two conversations that start with the same text list the
  same pages, counted in `refs`, whichever programs they are in. A system prompt one program read is
  read once for every program.
- *Room is made across the whole pool.* The rules in `tiers.rs` stay as they are, but over every
  program's conversations: ended pages are let go first, then the live conversation that ran least
  recently moves down a tier, whichever program it is in. One clock, `kv.tick`, orders them all.
- *An ended conversation's pages stay cached* for any program whose prompt starts the same way.
- *A conversation records the program running it,* its process id and start time, as leases do. It is
  not a wall between programs: it says whose strings name the conversation, so a dead program's
  conversations can be ended and their pages handed back to the pool.

## The record

One shared memory object per model, `/dovata.<hash>.record`, fixed in size at `add`. Every word is an
`i64`, and nothing in it is a pointer, since each program maps it at its own address.

| part | size | holds |
|---|---|---|
| header | 64 words | format, the clock, generations, the change under way (below), counts |
| conversations | `SEQS × (11 + pages)` words | as `kv.seqs` today, plus 2 words: the running program's pid and start time |
| pages | `pages × 4` words | as `kv.refs` today |
| token ids | `cells` words | as `kv_ids` today |
| state rows | as `rs.*` today | plus the program running each |

For Nemotron 3.5 Lightning at its default window, 299,520 cells in 585 pages of 512, that is about
0.6 MiB of conversations and 2.3 MiB of ids, held once rather than in every program. The swap file's cells
need ids too; see "The swap file" below.

`SEQS` is 128 today for each program. Pooled, it is 128 for the model, so it should grow: 512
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

## Settings go through dovata

What a program says about the pool, rather than what a step writes, is a request to dovata over its
socket. dovata takes the turn, writes the record, and gives the turn back. The requests are rare, so
the round trip costs nothing a reply notices.

| request | today |
|---|---|
| `kv.resident`, `kv.release`, `kv.demote` | the `kv` library writes the program's own record |
| the pinned prefix, at setup | the program reads it in itself |
| `evict = "none"` | built into the program from `jade.toml` |
| `kv.clear` | empties every conversation but the pinned ones |

- *dovata applies requests in the order they come.* It sets no caps and keeps no shares: two programs
  whose requests conflict, such as both keeping more in VRAM than fits, are the programmer's to sort
  out, as two threads that fight over a file are. Joe decided this on 2026-12-17.
- *Room is made by least recently run* across all programs, with what requests keep left in place.
- *`kv.clear` ends only the calling program's conversations.* Their pages stay cached in the pool for
  any prompt that starts the same way.
- *`kv.tier` and `kv.pinned` only read,* so they read the record directly.

Steps still write cells, lengths and page tables directly: that happens every token, and a request
for each would cost more than the step.

## Security, later

A program maps the record read-write, so a program built to do harm can skip dovata and write any
flag, or end other programs' conversations, as it can write the weights today. Programs of one user
only, since dovata is per user, but one bad process can still stop every other. Closing it is part of
the security work Joe set for last, with the writable weights.

## When a program dies

A program can die with the turn, in the middle of changing the record (`SIGKILL`, a crash, or
dovata's 30-second rule for a stopped one). The lock is released by the kernel, so the next program
gets the turn and must find the record whole.

- *A change is marked before it starts.* The header's "change under way" word holds the conversation
  being changed and the pid of the program changing it. The program clears it when the change is done.
- *The next program to take the turn repairs.* If the word is set and its pid is gone, it drops that
  one conversation, counts `refs` again from every conversation's page table (it is derived, so it can
  always be rebuilt), and clears the word.
- *A step cut short* may have written cells past a conversation's length. A length is written only after
  its step, so those cells are not counted, as now.
- *A dead program's conversations* are found the same way, by a running pid that is gone, and ended:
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

- *Which string names which conversation* (`jade.infer.owners`): string addresses mean nothing in another
  process. It maps the program's strings to conversation handles in the pool's record. A string in
  another program with the same text finds the same pages through `refs`, not through this map.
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
3. *The running program and the repair:* its words, the change-under-way word, ending a dead program's
   conversations. Checked by killing programs in the middle of steps, as for the expert pool.
4. *One pool:* `kv_forget_all` goes, ending a conversation takes the turn, `--instances` goes, and a
   program's prompt takes pages another program read. Checked with two programs that take turns
   mid-conversation: each reads its prompt once and its reply is worded as alone; and with two programs
   that share a 2,000-token system prompt: the second reads only what is new.
5. *Settings through dovata:* the requests above, and `kv.clear` ending only the caller's conversations.
   Checked with two programs: one keeps a prompt resident while the other fills VRAM, and one clears
   while the other's conversation stays.
6. *The swap file,* as decided.

## How it is checked

- *Same replies:* every golden example, and two programs at once on Qwen3 0.6B and Nemotron 3.5 Lightning
  give the replies each gives alone, word for word, which today they may not.
- *Read once:* `kv.read()` counts the tokens a program read; with two programs taking turns it equals
  their prompts.
- *Dying:* programs killed at random in the middle of steps while others run; the others' replies do not
  change, `refs` matches the page tables, and no page is lost.
- *Room:* programs whose conversations together overflow VRAM; the least recently run moves down a tier
  whichever program holds it, and every reply is still worded as alone.
- *Threads:* threadcheck, and the full signal test from 2026-12-17 run again.

## Open questions for Joe

1. The swap file: one per model from dovata, or no disk tier on NVIDIA?
2. How long a turn should be once switching is free: a reply, a few steps, or one?
3. `SEQS` for the model: 512, or set at `dovata add`?

Answered on 2026-12-17: one pool per model for every program and thread; settings go through dovata,
which applies them in order with no caps or shares; programs that conflict are the programmer's to
sort out; security comes last.
