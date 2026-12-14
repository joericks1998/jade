# Saved prompts: a KV cache that outlives the program

Status: decided 2026-12-14 with Joe, built the same day on NVIDIA: in a small folder beside
the built program, and with no limit on its size. Apple's GPU is left.

## The problem

A program keeps what it read while it runs, and loses it when it exits. Its swap file is
unlinked as soon as it is open. So a program that asks about a long text reads all of it again
on every run. On an RTX 3090, Nemotron 3.5 Lightning reads 40,358 tokens in 14.3 s, and by
projection 300,000 in about 200 s.

Saved, the same tokens are small for this model and quick to load:

| 300,000 tokens of Lightning | |
|---|---|
| KV cache, 6 KB a token over 6 attention layers | 1.8 GB |
| one row of Mamba state | 50 MB |
| reading both from this machine's disk, at the 1.2 GB/s measured | about 1.6 s |
| reading the text again | about 200 s |

A model with attention in every layer gains less. Qwen3 14B keeps about 160 KB a token, so 40,000
tokens are 6.6 GB and 5.5 s to load.

This helps the second read of a text. The first costs what it did, plus the writing.

## The folder

`.jade-cache/` beside the program, which finds itself through `/proc/self/exe` (on a Mac,
`_NSGetExecutablePath`), so it moves with the folder the program is in.

```
chat                          the program
.jade-cache/
  .gitignore                  "*", so no one commits it
  <model key>/
    <page key>.kv             one page: 256 tokens' ids, then their rows of K and V
    <page key>.state          a row of Mamba state, as it was after that page
```

- *Programs in one folder share it.* The keys say what each file holds, so two programs that
  read the same text with the same model use one copy.
- *`jade run`* builds into a scratch folder that it deletes, so it passes the folder of the
  source file instead, in an environment variable.
- *A folder that cannot be written* means no cache. The program runs as it does today.

## Keys

- *Model key:* a hash of the GGUF header's SHA-256, the file's size, a sample of its weights, the
  KV types, the page size and the jade version. Two fine-tunes can have the same header, hence the
  sample. Kernels change how a prompt rounds, hence the version.
- *Page key:* a hash of the key of the page before it and this page's 256 ids. So a key stands for
  every token up to there, and prompts that start alike share files up to where they part.
- *The hash is SHA-256,* and the ids in a file are compared with the prompt's page too. The pages
  before it are known only by the key, so a wrong match would take two texts with one SHA-256.

## Reading

`claim` finds how much of a prompt the program already holds. Where a saved run of pages goes
further, it walks the chain, one key at a time, until a file is missing.

1. For a model with Mamba layers, it goes back to the last page that has a `.state`, since a state
   cannot be cut back.
2. It takes pages from the pool for them and loads each through the pinned buffer the swap file
   uses.
3. The prompt goes on from there, and reads at least its last token, as now.

A file that is short, or whose ids or checksum differ, counts as missing.

## Writing

- *What:* a prompt's whole pages that are pure, as sharing between sequences asks now. Replies are
  not saved at first.
- *When it is long enough:* 2,048 tokens or more. A shorter one reads in under a second.
- *When:* once the reply is over, so the first read is not slower to answer. Each
  file is written under another name and then renamed, so a program killed part way leaves no
  broken file, and two programs may write at once.
- *States:* at the prompt's last whole page, where one is kept already, and every 16,384 tokens,
  so a text whose end changed does not start from nothing. For 300,000 tokens that is 19 states,
  0.95 GB more.

For 300,000 tokens of Lightning that is about 2.8 GB, or 4 s at the 662 MB/s this disk writes. A
state saved every 16,384 tokens is written as the prompt is read, since the next step writes over
it: about 75 ms each, against 5 s or so to read that many tokens.

## Privacy

The files hold the prompt: its ids are in them as they are, and turn back into text with the
model's tokenizer. So the folder is made for its owner only, mode 0700, and its files 0600.
Nothing is encrypted. Text a program took from outside, such as a user's message, is saved like
any other, so the person who writes the program must be the one to turn this on.

## Size

There is no limit, as Joe decided: disk is the cheap place for this, and keeping it is part of what
running a model costs. The folder grows until someone deletes it. When a write fails, as on a full
disk, the program removes the part file, saves nothing more and goes on.

## Control

```toml
[model]
name = "nvidia-nemotron-3.5-lightning-30b-a3b"
save_prompts = true      # save long prompts beside the program
```

- Without `save_prompts`, nothing is saved.
- `kv.tokens_read()` already shows the saving: a loaded token is not read.
- `jade cache clean` is for the compiler's cache and would not touch this one. Deleting the folder
  is safe at any time.

## Order

Each is its own commit, tested before the next.

1. `jade.toml`'s `save_prompts`, the model key and the folder.
2. Pages saved and loaded on the scripted model, whose pages are only ids, so CI covers the keys,
   broken files and two programs at once.
3. NVIDIA: K and V rows, checked by asking again after a restart and getting the same reply.
4. Rows of Mamba state, with the saves every 16,384 tokens.
5. Apple: the same, straight from shared memory. It needs a run on a Mac.

## Decided

1. *Only with `save_prompts` in `jade.toml`,* for the reason under Privacy.
2. *No size limit.*
3. *A reply is not saved by itself.* One that is part of the next prompt, as in a chat, is saved
   with that prompt.

## As built

Measured on an RTX 3090 with Nemotron 3.5 Lightning 30B-A3B, from the dereference to the first
piece of the reply:

| a prompt of 35,266 tokens | |
|---|---|
| first run | 13.1 s |
| a later run, the files still in memory | 0.3 s |
| a later run, the files read from disk | 0.5 s |

- `saved_load` runs after `claim` has given a prompt its pages, and fills those from the files, so
  nothing else in the paged cache changed.
- A 200-token reply was the same word for word from a saved prompt as from one just read, on
  Lightning and on Qwen3 0.6B, which has attention in every layer.
- `tests/saved_prompts.rs` restarts a program on the scripted model: changed endings, broken
  files, a folder that cannot be made, and eight programs saving at once.
- Saving is on the calling thread when a reply ends. A prompt the compiler pins is saved when it
  is read.
- A write cut short, here by a limit on a file's size, left no file and no error, and the reply was
  right.
- *Not checked:* a cache that spills to RAM, and a disk that is really full.
