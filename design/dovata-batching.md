# dovata: batching concurrent replies

Status: agreed 2026-12-04 with Joe, built for jade 2.0.26.

## The problem

Each step runs one sequence. Concurrent prompts on one model, such as an `async fn`
fan-out, take turns under the model's lock. Every token of every reply reads all of the
model's weights once. For Qwen3 14B at Q4_K_M that is 8.4 GiB a token, so concurrent
replies divide one card's bandwidth between them instead of sharing it.

A step of B tokens from B sequences reads the weights once for all of them. While the
weights dominate, which is every model at short context, a step of 8 tokens costs about
what a step of 1 does.

## What batching buys, measured

On the RTX 3090, 128 prompt tokens and 128 generated per sequence, decode throughput
across all sequences. llama.cpp `llama-batched-bench` (build of 2026-12-03, `-fa on`,
Q4_K_M), and vLLM 0.34 (`LLM.generate`, bf16 weights, CUDA graphs):

| sequences | llama.cpp 0.6B | vLLM 0.6B | llama.cpp 14B | 14B step |
|---|---|---|---|---|
| 1 | 552 tok/s | 395 | 83 | 12.0 ms |
| 2 | 1,058 | 737 | 158 | 12.6 ms |
| 4 | 1,415 | 1,441 | 287 | 13.9 ms |
| 8 | 2,781 | 2,649 | 581 | 13.8 ms |
| 16 | 4,366 | 4,586 | 976 | 16.4 ms |
| 32 | 5,808 | 7,067 | 1,296 | 24.7 ms |
| 64 | 7,010 | 12,220 | 1,756 | 36.4 ms |

At 8 sequences the 14B step costs 15% more than one sequence's and does 7× the work.
Past about 16 the step stops being bound by the weights and the gain flattens. Today jade
runs Qwen3 0.6B at 3.4 ms a token and Qwen3 14B at 18.9.

## The model

- **A step is one of two kinds.** A *prompt step* reads one sequence's new tokens, as
  today, through the tiled and tensor-core kernels. A *batch step* runs one token for
  each of up to B sequences, through the one-token kernels. A batch step never holds
  prompt tokens. vLLM began with the same split before it mixed them with chunked
  prefill; mixing them can come later.
- **No scheduler thread.** Each task's `next` already holds the model's lock. A task
  whose next token is a decode, its sequence holding everything but the last token,
  posts itself to the model's queue and waits. Whichever waiting task finds no leader
  becomes one. It gathers the queue, runs one batch step for everyone in it, writes each
  task's token and wakes them. This is flat combining: there is no new thread, and a
  program with one prompt runs exactly as before, at no extra cost.
- **The gather.** The tasks in the last batch each got their token at the same moment.
  Most come back within microseconds, after the pipe hands on a piece. So the leader
  waits for every sequence of the last batch to post again, but no longer than a
  quarter of the last batch step, and at least 50 µs. A sequence that does not come back
  in time drops out of the count and joins whichever batch it next finds. A sequence
  that stopped, at a stop token, leaves the count at once.
- **A batch member keeps its pages.** While the leader claims cells for the batch, each
  member is marked, so making room for one member never moves or discards another's
  pages. A member whose claim fails, or whose cells were taken back while it waited,
  falls back to its own prompt step, as today.
- **Prompt steps run between batch steps.** A task that has a prompt to read takes the
  lock and runs alone, as today. The decodes wait one prompt step.

## The step

- **A page table per token.** Attention's int 3, the page table, now starts with two
  words per token: where that token's table starts, in words, and how many cells its
  sequence holds once the step writes. The members' tables follow. `K::paged` looks up
  the token's own table. A prompt step writes the same header, every token pointing at
  its one table.
- **Batch attention is split.** `k_attn_part` and `k_attn_merge` already index the query
  token. A batch step launches them over every token, and each reads its own sequence's
  cells, up to its own count. The tiled and tensor-core kernels share each key tile among
  their tokens, so they serve prompt steps only.
- **The mask** is still one row per token, by that token's own positions.
- **Logits for every member.** dovata already plans a step with `n_outputs` rows of
  logits (llama.cpp's `inp_out_ids`). The plan marks the dimension of each tensor after
  that gather, as it marks the token dimension, and the step puts its real count there:
  1 for a prompt step, B for a batch step. `dovata add` plans 32 outputs by default,
  `--outputs` to change it. A model added before plans one, and runs unbatched.
- **Matmuls.** A batch step of more than one token runs `mul_mat` on the tensor cores, as
  a prompt step does. If small batches measure slow there, `k_mul_mv` gets columns,
  as llama.cpp's `mul_mat_vec_q` takes up to 8.
- **CUDA graphs per size.** The first batch step of each size is captured, and later
  ones replay it. A step of one token is a batch step of one.
- **The logits come down** B rows at a time, 593 KiB each for Qwen3. Picking the token
  on the GPU is a later step.

## Where it applies

- NVIDIA. A plan with one output, or experts offloaded to host memory, runs a batch
  of one.
- The scripted model runs a batch as its members one after another. That checks the
  queue, the gather and the results, the part most likely to go wrong, without a GPU.
- Apple runs a batch of one. Metal's attention needs the same table header before its
  batch steps are worth it, and there is no Mac here to measure on.
- One process. Programs that share a model instance take turns between steps, as today.
  Batching across processes needs a dovata daemon.

## Order

Each lands as its own commit, tested before the next.

1. This note.
2. The plan: `n_outputs` above one, the outputs dimension, and dovata's default of 32.
3. The queue, the gather and batch steps run one member at a time, on the scripted model,
   with a test that fans out over several tasks.
4. NVIDIA: the table header, the split attention over the batch, logits by row, graphs
   per size. Checked against the CPU in `nvidia/tests.rs` with several sequences, and on
   the RTX 3090 against unbatched replies.
5. Measure. `k_mul_mv` with columns if the tensor cores are slow for small batches.
6. Docs.

## As built

- The queue, the gather and the leader are `compiler/src/codegen/infer/batch.rs`. The
  leader waits for every sequence that was in the last batch, up to a quarter of the
  last batch step, 50 µs to 5 ms. A thread that just finished a step took the model's
  lock back before any waiter woke, so no prompt ever joined; the lock now counts its
  waiters, and a leader with any lets them in for 50 µs first.
- Small batches measured slow on the tensor cores, about 29 µs a matmul for Qwen3 0.6B
  at two tokens, so up to 16 tokens run on `k_mul_mv_cols`, which decodes each 32
  weights once for 2, 4 or 8 columns and stages the columns in shared memory. More
  tokens run on the tensor cores.
- Measured on the RTX 3090, 128 tokens generated per reply, wall time with start-up:

  | replies | Qwen3 0.6B | Qwen3 14B |
  |---|---|---|
  | 1 | 0.59 s, 220 tok/s | 2.31 s, 55 tok/s |
  | 2 | 0.65 s | 2.99 s |
  | 4 | 0.81 s | 4.20 s |
  | 8 | 1.15 s, 890 tok/s | 6.83 s, 150 tok/s |
  | 16 | 1.71 s | 12.7 s |
  | 32 | 3.10 s, 1,320 tok/s | 17.5 s, 230 tok/s |

  Every batched reply matched the same prompt run alone. On 14B at 8 replies
  `k_mul_mv_cols` is three quarters of a 54 ms step against the weights' 12 ms; llama.cpp
  runs its step in 13.8. That kernel is the next to tune: occupancy at 128 registers,
  and the 14B's repacked q4_K and q6_K rows.
