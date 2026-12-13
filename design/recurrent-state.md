# Recurrent state: models with Mamba layers

Status: built 2026-12-13 for Nemotron-H, on NVIDIA. Joe asked for NVIDIA's newer Nemotron
models; this covers the ones built on Mamba-2.

## The problem

Nemotron Nano 9B v2, Nemotron 3 Nano, Nemotron 3.5 Lightning and Nemotron 3 Super mix
three kinds of layer: Mamba-2, attention, and a feed-forward network or experts. A Mamba-2
layer keeps no row for each token, as a KV cache does. It keeps one state for the whole
sequence, which every token updates in place.

| | KV cache | Mamba-2 state |
|---|---|---|
| grows with the conversation | yes | no |
| can be cut back to an earlier token | yes | no |
| two conversations can share a part | yes, by page | no, only a whole state |
| Nemotron 3 Nano 4B, for each conversation | 4.5 KB a token | 85 MB |

Everything the paged cache does with a prefix rests on cutting back: the pinned prefix, a
prompt read again, a reply edited and sent back. A state stands for exactly the tokens it
has read, so each of those needs a state saved at the right token.

## Rows

dovata plans a bank of rows, `n_rs` of them: one for each reply of the largest batch
(`--outputs`) and 4 more. A row holds what every Mamba-2 layer keeps of one sequence: the
last three tokens its convolution read, and 128 values for each channel.

A step's input `inp_rs` gives two rows for each token, the one its state is read from, -1 for
none, and the one it is written to. Tokens next to each other with the same row to write are
one sequence's: the first reads, the last writes, and those between keep the state in
registers.

So *saving a state copies nothing*. A sequence that should leave a state behind goes on in
another row, and the one it leaves stays as it was.

## Which row a prompt starts from

`codegen/infer/recurrent.rs` keeps the ids each row has read. A prompt starts from the row
that has read the most of it and nothing else. The KV cache has rules of its own for how
much of the prompt it can give, so the two take turns: the longest row, then the KV pages up
to there, then the longest row within those, until they agree, at nothing in the worst case.

- A sequence goes on in its own row, in place.
- A prompt ends a step at its last whole KV page and leaves that row as a saved state. The
  same prompt again then reads less than a page.
- A batch takes only sequences in rows of their own, since another member may be writing any
  other row in the same step.
- The ids are compared, not a hash of them, so a wrong match is not possible.

## When the rows run out

A KV page that is taken back can be kept in RAM. A row that is taken back loses the reply's
whole state, and the reply must read every token again. With 12 rows and 32 replies at once,
they took rows from each other in turn and read 45,000 tokens rather than 4,700.

So a prompt waits while a reply is going on in every row. It cannot wait without end: a
program may hold one reply open until another has ended. It waits only while the model works,
and once nothing has run for 100 ms it takes the row used least recently.

| replies at once, 12 rows, 128 tokens each | before | now |
|---|---|---|
| 12 | 2.4 s | 2.4 s |
| 16 | 13.0 s | 3.3 s |
| 32 | 30.8 s | 6.3 s |

Moving a row to RAM instead is the alternative. It would copy 85 MB each way for a reply of
the 4B model, by estimate 4 to 7 ms over PCIe 4, against 12 ms for a step of 8 replies.

## Kernels

- `k_ssm_conv`: one thread a channel, which walks the step's tokens with the last three in
  registers.
- `k_ssm_scan`: one warp a channel, four of its 128 values of state a thread, from the
  sequence's first token of the step to its last. The GPU's logarithm loses most of its
  digits near 1, where softplus needs them, so softplus is a series.

Both give the same bits however the tokens are split between steps, and alone or in a batch.
In a 148-token reply from the 4B model the scan is 3.5% of the GPU's time.

## What was checked

On an RTX 3090, against llama.cpp at commit cd959ba and its release b12110:

- *Nemotron 3 Nano 4B, Q4_K_M.* 48 questions over texts of 1,100 to 7,000 tokens: the same
  ones right and the same ones wrong as llama.cpp.
- *Nemotron 3.5 Lightning 30B-A3B, Q4_0,* with part of it in RAM: the same 120 greedy tokens
  as llama.cpp, and 48 of 48 questions over texts of up to about 6,000 tokens right.
- Twelve replies alone and at once, on both: the same text.
- *Headers only:* Nemotron Nano 9B v2, Nemotron 3 Nano 30B-A3B and Nemotron 3 Super 120B-A12B
  bind and plan. None of them has been run.

## Not covered

- Apple's GPU. `kernels.metal` has none of the new kernels, so a build for it refuses these
  models and names the op.
- `NVFP4` and `IQ2_XXS` weights, which NVIDIA's 24 GB file of Nemotron 3.5 Bolt 74B uses.
- The draft layer some files end with, which guesses tokens ahead. dovata places it in VRAM
  with the rest, 0.75 GB for Lightning, and nothing reads it.
- Prompts run at about half llama.cpp's speed on the 4B model, 3,700 tokens a second against
  7,800. Half of that time is the 16-bit tensor-core matmul, which `q5_0` weights take: the
  8-bit one reads only dovata's repacked layouts.
- Nemotron 3.5 Bolt E2B and E4B, which are Gemma 4, and the Dory and Sigma models.
