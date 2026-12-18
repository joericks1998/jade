# dovata: one pool of conversations, which grows

Status: decided with Joe 2026-12-16. "Order" says what is built. NVIDIA first.

It builds on [`dovata-reserve-at-add.md`](dovata-reserve-at-add.md), which takes a model's fixed
memory at `dovata add`, and [`dovata-paged-kv.md`](dovata-paged-kv.md), whose pages and sequences
stay as they are.

## The problem

- *A KV cache taken whole is mostly unused.* Qwen3 14B's window of 40,960 tokens is 6.25 GiB at
  160 KiB a token, and few conversations get near it.
- *A cache is lost when programs take turns.* Its cells are in VRAM every program maps, but each
  program keeps its own private record of what they hold. A program that gets its turn back must
  take all of it for lost and read its conversation again. Pull request 185 made turns last for
  a reply, so it happens less; it still happens.
- *Programs do not batch.* On an RTX 3090 with Nemotron 3.5 Lightning, four replies in one program
  run at 229 tokens a second against 122 for one. Four programs wait in line: 21.3 s, against 5.1
  for one.

## What each piece of memory belongs to

| memory | Lightning | belongs to |
|---|---|---|
| weights | 17.7 GiB | the model |
| expert pages and staging, half the experts offloaded | 8.8 GiB | the model |
| scratch | 76 MiB | the step that is running |
| Mamba state | 48 MiB | a conversation |
| KV cache | 6 KiB a token | a conversation |
| CUDA context | 256 MiB | a program |
| program buffers and graphs | 14 MiB, and host memory | a program |

*The rule:* only a conversation's memory grows, its KV cache and its Mamba state, and it grows in one
way, by a program asking dovata for a piece. Everything else is allocated once, at `dovata add`,
and used again by every request and every program:

- *What a step needs* is used by one step at a time, since one program at a time has the turn:
  scratch, the expert staging buffers, which are dovata's, and the buffers for attention, matmuls, picks and the page
  table that each program allocates for itself today. A batch step needs no more of it, since it is
  sized for a prompt step of 512 tokens.
- *The expert pages* hold weights, the same for every program. The table of what is in them is in
  the same region, changed only by the program that has the turn. Built:
  `design/dovata-vram-cache.md`.
- *The tables of token ids* in each program's RAM, about 85 MB for Lightning as it is added by
  default, become the pool's record.

What cannot be shared is the driver's: 256 MiB of VRAM for each program's CUDA context, and the
graphs, in RAM, which belong to the process that built them.

## Size

- *`dovata add` takes 2 GiB of KV cache,* or the whole window when that is less. For Lightning that
  is its window of 299,520 tokens, 1.7 GiB. For Qwen3 14B it is about 13,000 tokens.
- *It grows to 4 GiB of VRAM at most,* `--kv-vram`, so that one model leaves room for others. The cap
  is a ceiling and not a promise: two models may each have one that the card cannot give both.
- *Then to 2 GiB of RAM,* `--kv-ram`, which is also where it goes when the card has no more to give
  before the cap. The GPU reads it over PCIe, about 40 ms a token for each GiB.
- *dovata leaves 1 GiB of the card free,* counted from what is free and so after the desktop and
  other programs, and 1 GiB of RAM.
- *The window is how far one conversation can grow,* when the two limits hold it. For Qwen3 14B they
  hold 37,888 tokens of its 40,960.

RAM is not taken ahead, as Joe decided: how many programs will use a card is known, and how many will
want RAM is not. Its addresses are reserved, which costs nothing: 6 GiB took 14 µs and no memory.
Taking 160 MiB of it costs about 60 ms and a page fault for each of its 40,960 pages however it is
done, on the thread that asks ahead.

## Growing

Measured on the RTX 3090 with CUDA's virtual memory calls:

| | |
|---|---|
| reserving the addresses of a whole window | takes no VRAM |
| the smallest piece | 2 MiB |
| adding a piece, of 2 or of 160 MiB, in one process | about 60 µs |
| the same while the GPU runs a step | the same, and the step is not slower |
| asking another process for 2 MiB and mapping it | 0.22 ms, 0.5 at worst |
| a CUDA graph recorded before the memory grew | still right after |

So each cache tensor gets the addresses of the whole window when a program starts, and memory
behind the first part of them. Growing maps more behind the rest. No address changes, so no
kernel and no recorded graph does.

- *A piece is 2 MiB of every cache tensor.* For Lightning's 12 tensors that is 24 MiB and 4,096
  tokens; for Qwen3 14B's 80, 160 MiB and 1,024 tokens.
- *Mamba state grows a conversation at a time.* Lightning keeps 2 MiB in each of 23 tensors for a
  conversation, one smallest piece of each, and 72 KiB in 23 more, small enough to take for every
  row at once. Today `add` takes 36 rows, 1.7 GiB, for conversations that may never come. It would
  take 8, and a program asks for another when every row has a conversation.
- *dovata takes the memory,* clears it, waits for the GPU to finish clearing it, and only then
  hands it out. Without the wait, 4 runs of 60 in a test read a piece before it was cleared.
- *It hands a piece over as a file descriptor,* through a Unix socket in its run directory, where
  today's requests are files and a signal. Every program on the model maps it before it next
  takes its turn, since a page in it may then belong to any of them.

## When a program asks

The compiler writes the requests into the program. What is known, and when:

| when | known | asked for |
|---|---|---|
| before a prompt is read | the prompt's length | room for all of it, at once |
| as a conversation takes a page | the replies going on, and the pages free | a page for each and one more, on another thread |
| a prompt's text is freed | no one needs its cells | nothing: its pages go back to the pool |

Two requests that were planned are not made. *As the program starts,* for literal prompt text: the
2 GiB holds it unless the program's source has tens of kilobytes of prompt, and asking before it
is read costs the same. *For a reply's limit:* a limit is the most a reply may be, not what it will
be, and asking a page ahead never makes a reply wait.

The last is what the prompt type gives. A prompt owns its sequence for as long as its text lives,
so the program knows when cells are free without being told.

A conversation that is over gives its pages up before the cache grows, so the cache grows only for
conversations that are going on. When the card has no more, idle ones move to RAM or the swap file,
then `OutOfMemory`. Most of these come before a prompt is read, rather than in a reply.

## When VRAM is full

Built, on `dovata-paged-kv.md`'s tiers. Every token reads all the pages of its conversation, so a
page of a reply under way that is in RAM crosses the link again for each of its tokens, about 40 ms
a token for each GiB. A page of an idle conversation crosses it once each way.

- *A reply under way keeps its pages,* and so does any page it shares. Only idle conversations move
  down. A reply is under way from the step that reads its prompt until it ends, its stage stops it,
  or others have run 1,024 steps without it, each member of a batch counting as one.
- *Idle pages are copied ahead.* While VRAM is full, each step copies up to 64 MiB of idle pages to
  RAM beside it, on a stream of its own, until 16,384 tokens of VRAM are free or copied, or half of
  RAM's part is used. The copy counts as free RAM. Moving the page is then a change to the table. A
  page is parted from its copy before it is written, so a copy is never out of date.
- *With nothing idle left,* a reply's new pages go to RAM. With none there, a prompt gives back what
  it got and waits for a reply to end. Only a reply takes another's pages, so one always goes on,
  and a prompt does once the model has run nothing for 100 ms, as when the reply it waits for is
  waiting for it.

*The link is not what was slow.* Measured on the RTX 3090, PCIe 4.0 x16: 23.9 GB/s in one piece,
20.3 for Lightning's pages, 12 pieces of 256 KiB, and 23.1 for Qwen3 14B's, 80 of 512 KiB. Waiting
after each page rather than at the end costs 3% at most.

Checked on the RTX 3090 with Qwen3 0.6B, five prompts of about 2,000 tokens at once and replies of 400:

| the cache | before | now |
|---|---|---|
| room for all | 2.5 s | 2.5 s |
| 768 MiB of VRAM, 256 of RAM | not done in 60 s | 4.4 s |
| 512 MiB of each | not done in 60 s | 8.7 s |

The replies are the same in all three. Three conversations taking turns in 512 MiB wait about 14 ms
longer for a first token than with room for all, where they waited 25. The slowest gap between tokens, with copies beside
the steps, did not grow.

Not built: moving the least used experts to RAM when conversations need more VRAM than idle ones
give. Their memory is one piece, taken at `dovata add`, and would have to be given back a piece
at a time while programs run.

Reading a reply again, as a program does when it loses its turn in the middle of one, can change
its words: a step of many tokens rounds differently from one of each. The record in shared memory
ends that.

## One pool

The record of the cache moves from each program to shared memory beside the pool: the sequences,
their pages, how many share each page, the token ids of every cell, and the rows of Mamba state
with the ids each has read.

- *Taking turns costs no reading.* A program that gets the turn back finds its pages as it left
  them.
- *Text is read once.* A program may start from pages another program of the same user has read, so
  programs that begin with the same system prompt read it once. They are not walled off from each
  other, though each can already map the same VRAM.
- *`--instances` goes.* It gave each program a cache of its own, so as not to lose it.

### When a program dies

- *Its sequences* carry its process id and start time, as leases do. The next program to take the
  turn ends those whose process is gone.
- *A change cut short:* a program marks the record before it changes it and clears the mark after.
  One that finds the mark set rebuilds the counts of shared pages from the sequences, and drops
  the sequence being changed.
- *A step cut short* may have written part of a page. A sequence's length is written only after
  its step, so those cells are not counted as held.

## Batching across programs

*Not planned:* on 2026-12-17 Joe rejected batching across separate programs through shared memory,
which mixes two kinds of runtime. A program batches its own tasks; separate programs share the GPU in turns or by splitting
its SMs. See design/dovata-shared-kv.md.

Every program maps the weights, the pool and the scratch, so any of them can run a step for all.

1. A program posts its next token to a queue in shared memory, with its sequence.
2. The one that has the turn gathers the queue, as a batch's leader does among tasks today, and
   runs one step.
3. It writes each token back and wakes its program.

No program of dovata's runs the model. By what one program's batches gain, four programs would
take about 11 s rather than 21.

- *Grammars:* a program's masks are in VRAM of its own. A step picks tokens for other programs only
  if their masks are in shared memory too.
- *Versions:* two versions of jade may round differently, so only programs whose kernels are the
  same batch together.

## Order

Each is its own pull request.

1. The pool in pieces. Built: dovata takes 2 GiB and 8 states, a program reserves the window's
   addresses, and it grows the pool for a whole prompt before reading it, or for the next token of
   a reply. Programs map pieces another asked for when they next ask themselves. A
   program that was refused does not ask for as much again for half a second. The part of the cache
   in RAM grows the same way, through a socket of its own. Once no program holds the model, the
   pool goes back to what it started with.

   Checked on the RTX 3090. Qwen3 0.6B from 64 MiB of cache, through two prompts of 6,000 tokens
   and 1,500-token replies, and Nemotron 3 Nano 4B with 14 replies at once from 8 states, gave the
   replies of a cache taken whole. With VRAM capped at
   256 MiB, or the card full, the same replies came with the rest of the cache in RAM, 73 s against 9
   for 3,000 tokens with three quarters of it there. A step of growth over 56 tensors took 11 to 12 ms, which a reply waited for until step 2.
2. Built: requests where the table above puts them. Over a 6,000-token reply of Qwen3 0.6B that grew
   its cache five times, the slowest gap between tokens fell from 12 ms to 4, which is what it is
   without growing. A program waits for a request under way before it exits.
3. The record in shared memory, with what happens when a program dies. `--instances` goes.
4. Batching across programs: not planned (above).
5. Batching with experts offloaded, now that their pages are dovata's.

## How it is checked

- *Growing:* a reply that grows its cache several times is the one a cache taken whole gives, and
  no token waits for memory.
- *Turns:* two programs with long prompts, taking turns in mid-conversation, read each prompt once.
- *Dying:* programs killed at random while others run. The others' replies do not change, and no
  page is lost.
- *Speed:* tokens a second for 1, 2, 4 and 8 programs, against as many replies in one.
