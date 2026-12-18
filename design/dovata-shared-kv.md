# dovata: one record of the KV cache, shared by every program

Status: proposed 2026-12-17, revised the same day after Joe's review: the KV cache is one pool per
model, used by every program and every thread that calls the model. Nothing of it is built.

It is step 3 of [`dovata-shared-pool.md`](dovata-shared-pool.md), "the record in shared memory",
worked out. Batching across programs, that note's step 4, is not planned: on 2026-12-17 Joe rejected a
program running a step for other programs through shared memory, since batching belongs to one
process that handles everything, as a Jade program does for its own tasks. Whether a separate step
process for each model is ever wanted is open. The pool is worth having without either.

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

One shared memory object per model, `/dovata.<hash>.record`, made at `add`. Every word is an `i64`,
and nothing in it is a pointer, since each program maps it at its own address. Every part is fixed
in size but the conversations, which grow (below).

| part | words | holds |
|---|---|---|
| header | 128 | format, conversations with memory, the clock, generations, the change under way (below) |
| refs | a word for each page, the pool's and the swap file's | as `kv.refs` today |
| twins | a word for each pool page | as `kv.twin` today |
| token ids | a word for each cell, the pool's and the swap file's | as `kv_ids` today |
| row heads | 6 for each row of state | as `rs.len`, `rs.owner`, `rs.last` and `rs.busy` today, plus the program running each |
| row ids | `n_ctx` for each row | as `rs.ids` today |
| conversations | `13 + pool pages` each, as many as are started | as `kv.seqs` today, plus the running program's pid and start time |

The layout is `KvRecord` in `dovata/src/memplan/record.rs`, which the plan carries.

For Nemotron 3.5 Lightning at its default window, 299,520 cells in 585 pages of 512 and 36 rows of
state, the parts before the conversations are 87 MiB, and each conversation is 4.7 KiB. Nearly all
of the 87 MiB is the ids each row of state has read, 36 × 299,520 words, which every Lightning program
holds and touches at its start today; shared, it is held once. Keeping those ids more compactly is
worth a look later.

## How many conversations

No limit but memory. `SEQS`, 128 for each program today, goes: Joe decided on 2026-12-17 that how many
conversations a program starts is the programmer's to limit for their hardware, and neither the
compiler nor dovata sets a number.

- *The table grows.* Each program reserves addresses for a large table at setup and maps only what is
  used. A program that needs a free entry and finds none asks dovata for more; dovata grows the
  object and raises the count in the header. Another program that sees a larger count maps the rest
  before its next step. This is how the pool's VRAM grows today (nvidia/grow.rs).
- *What a conversation costs:* one entry, `13 + pages` words, about 4.7 KiB at Lightning's size, so
  10,000 conversations are 47 MiB of RAM, before any of their cells.
- *Handles change.* A handle today is a slot and a generation packed by `SEQS`
  (`pages.rs`); it becomes a 32-bit slot and a 32-bit generation.
- *Running out:* a conversation that finds no memory for its entry or its cells gets the one runtime
  out-of-memory error, as a prompt does today.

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

A setting a program makes on a conversation, rather than what a step writes, is a request to dovata
over the record's socket, sent before the program takes the turn. dovata takes the turn lock, checks
the handle still names the conversation, writes the setting, and gives the lock back. The requests
are rare, so the round trip costs nothing a reply notices. Built in step 6, on NVIDIA; the scripted
model, and Apple until its programs can reach the socket, write them as before.

| what | where it is made |
|---|---|
| `kv.resident`, `kv.release` | dovata sets the conversation's resident word; the program then brings its pages up |
| pinning the prefix, at setup | dovata sets the conversation's pinned cells, if it holds them whole |
| `kv.demote` | the program: it moves pages with the GPU, an action rather than a setting |
| `evict = "none"` | built into the program: it decides only what that program does when it finds no room |
| `kv.clear` | the program: it acts only on the conversation the program ran last, or names |

- *dovata applies requests in the order they come.* It sets no caps and keeps no shares: two programs
  whose requests conflict, such as both keeping more in VRAM than fits, are the programmer's to sort
  out, as two threads that fight over a file are. Joe decided this on 2026-12-17.
- *Room is made by least recently run* across all programs, with what requests keep left in place.
- *`kv.tier` and `kv.pinned` only read,* so they read the record directly.

Steps still write cells, lengths and page tables directly: that happens every token, and a request
for each would cost more than the step.

## Security, later

A program maps the record read-write, so a program built to do harm can skip dovata and write any
flag, or end other programs' conversations, as it can write the weights today. Programs of one user
only, since dovata is per user, but one bad process can still stop every other. Closing it is part of
the security work Joe set for last, with the writable weights.

## Mamba state

A model with Mamba layers, such as Lightning, keeps rows of state beside the KV cache
(`recurrent.rs`, design/recurrent-state.md). The rows are pooled with the cache: one set per model,
for every program and thread.

- *What moves into the record:* for each row, how many ids it has read (`rs.len`), the ids
  (`rs.ids`), the conversation going on in it (`rs.owner`), when it last ran (`rs.last`), and whether
  a reply is under way in it (`rs.busy`). The rows the next step reads and writes (`rs.from`, `rs.to`,
  `rs.member`, `rs.start`) belong to one step, so they stay in each program.
- *A prompt starts from the row that has read the most of it,* whichever program read it, as it starts
  from shared KV pages. A row left behind is a saved state for any program.
- *How many rows* is dovata's, as it is today: the plan says how many rows there are and dovata grows
  their memory. The record holds a row's entry for every row the plan allows.
- *A row is written in place.* Unlike a KV cell past a length, a row a step was writing when its program
  died is neither its old state nor its new one. So the "change under way" word names the step's whole
  batch, and the repair marks each of its rows as holding nothing (`rs.len` 0). Those conversations
  read again from their last whole KV page, as a prompt does after a row is taken.

## When a program dies

A program can die with the turn, in the middle of changing the record (`SIGKILL`, a crash, or
dovata's 30-second rule for a stopped one). The lock is released by the kernel, so the next program
gets the turn and must find the record whole.

- *A change is marked before it starts.* The header's "change under way" words hold the pid of the
  program changing the record and the conversations it is changing, a step's whole batch. The program
  clears them when the change is done.
- *The next program to take the turn repairs.* If the words are set and the pid is gone, it drops those
  conversations, empties their rows of state, counts `refs` again from every conversation's page table
  (it is derived, so it can always be rebuilt), and clears the words.
- *A step cut short* may have written cells past a conversation's length. A length is written only after
  its step, so those cells are not counted, as now.
- *A dead program's conversations* are found the same way, by a running pid that is gone, and ended:
  their pages stay cached for prompts that start the same way.

This is the expert pool's pending list again, for the cache.

## Taking turns

With the record shared, a program that gets the turn back finds its conversations as it left them, so
`kv_forget_all` and reading again go. Two things follow:

- *How long a turn lasts* is left for the last step of the plan, programs on the GPU at once (below).
- *`--instances` goes.* Its only purpose was a cache that no other program writes.

## What stays in each program

- *Which string names which conversation* (`jade.infer.owners`): string addresses mean nothing in another
  process. It maps the program's strings to conversation handles in the pool's record. A string in
  another program with the same text finds the same pages through `refs`, not through this map.
- *Its batch queue:* a program batches its own tasks, and only those.
- *Its saved prompts* (`.jade-cache`), which are files beside the program.
- *The GPU's page table for a step,* built from the record when the step starts, as now.

## The swap file

Today each program has its own swap file, so a page in it is that program's. With a shared record, a
page that moved to disk must be readable by the next program that has the turn.

dovata makes one swap file per model at `add`, of `--kv-disk` bytes, and hands it to every program, as
it hands over the pool. Programs no longer make swap files. Joe decided on 2026-12-17 that dovata is the
only place that keeps how memory is split between tiers and the swap files.

## Order

Each a pull request, checked before the next. Revised on 2026-12-17 once step 1 was built: a program
cannot use a shared record and still forget it at each turn, since forgetting a shared record ends
every program's conversations; and a swap file of each program's own is unsafe once ids are shared,
since a program could match a page that is in another's file.

1. *The record's layout in dovata:* the object made at `add`, its size in the plan, its name in the
   model's record, and growing the conversations on request. Programs ignore it.
2. *The swap file from dovata:* one per model, made at `add` and handed to every program, which
   stops making its own.
3. *Programs share the record:* they map it, map what the pool grew by when they take the turn, no
   longer zero it as they start or forget it at a turn, and `--instances` goes. A program killed in the
   middle of a change leaves the change-under-way word set, and the next to take the turn empties the
   record, so every program reads again, as all do at every turn today. A prompt takes pages another
   program read. Checked with two programs that take turns mid-conversation: each reads its prompt
   once and its reply is worded as alone; with two that share a 2,000-token system prompt: the
   second reads only what is new; and with programs killed in the middle of steps.
4. *The running program and the repair:* each conversation and row of state records its program; a
   dead program's conversations are ended; a change cut short drops only its batch's conversations
   and empties their rows.
5. *No limit on conversations:* `SEQS` goes, and a program asks dovata for more as the table fills.
6. *Settings through dovata:* the requests above, and `kv.clear` ending only the caller's conversations.
   Checked with two programs: one keeps a prompt resident while the other fills VRAM, and one clears
   while the other's conversation stays.

## How it is checked

- *Same replies:* every golden example, and two programs at once on Qwen3 0.6B and Nemotron 3.5 Lightning
  give the replies each gives alone, word for word, which today they may not.
- *Read once:* `kv.read()` counts the tokens a program read; with two programs taking turns it equals
  their prompts.
- *Dying:* programs killed at random in the middle of steps while others run, on Qwen3 0.6B and on
  Lightning for its Mamba rows; the others' replies do not change, `refs` matches the page tables, no
  page is lost, and no row a dead step wrote is read.
- *Room:* programs whose conversations together overflow VRAM; the least recently run moves down a tier
  whichever program holds it, and every reply is still worded as alone.
- *Threads:* threadcheck, and the full signal test from 2026-12-17 run again.

## Later: programs on the GPU at once

The last step of the plan, after this note is built. Two ways to share the GPU between processes:

- *Time slicing:* the GPU runs one process's work, then another's. This is what happens today, and
  the turn lock makes it one step at a time.
- *Spatial sharing:* processes run on separate parts of the GPU at the same time, through NVIDIA's MPS
  daemon, or MIG on the GPUs that have it.

Both are set up outside the program, so dovata will manage the choice. The plan is to try both as
defaults on real programs and pick one. How long a turn lasts is decided there.

## Decisions

Made by Joe on 2026-12-17:

- One pool per model for every program and thread that calls it.
- Settings on the pool go through dovata, which applies them in order with no caps or shares; programs
  that conflict are the programmer's to sort out.
- dovata alone keeps the split between tiers and the swap files: one swap file per model.
- No limit on conversations but memory; the programmer limits them.
- Turn length waits for the GPU sharing work.
- Security comes last.
