# Attention over long prompts: lowering the curve

Status: steps 1 to 3 built 2026-12-14; see "As built", which also says where the plan was wrong.
Joe asked for the plan before any code, and chose Nemotron 3.5 Lightning as the model to favor.

## The problem

Every token of a prompt looks back at every token before it, so reading N tokens costs attention
N squared work. That is the model, and this plan does not change it. It lowers the constant in
front.

On an RTX 3090 with Nemotron 3.5 Lightning 30B-A3B, which has 6 attention layers, a step of 512
tokens spends 1.23 ms on attention for each 1,000 tokens before it. Measured up to 40,358 tokens,
and by that line past them:

| prompt tokens | attention | the rest of the work |
|---|---|---|
| 40,000 | 2 s | 12 s |
| 100,000 | 12 s | 30 s |
| 300,000 | 108 s | 91 s |

A model with attention in every layer meets the curve far sooner.

## Where the time goes

`k_flash_attn_tc` multiplies twice on the tensor cores, query by key and weight by value. At the
card's rate for f16 into f32, 256 multiply-adds a clock on each of 82 multiprocessors, 32 heads
over 8,192 cells should take 0.84 ms a step. They take 1.91, 44% of the rate.

*It runs in rounds.* A block works one head and 64 tokens, and 2 fit on a multiprocessor, since
each thread has all 255 registers. So 164 run at once, and time is a staircase:

| blocks | 128 | 160 | 168 | 240 | 256 | 320 | 328 | 336 |
|---|---|---|---|---|---|---|---|---|
| ms | 0.98 | 0.97 | 1.82 | 1.90 | 1.91 | 1.92 | 1.92 | 2.79 |

Lightning's 256 blocks cost as much as 328 would, so 22% of that time is wasted.

*Inside a full round* it reaches about 56% of the rate. A pass over 64 cells is 2,048 instructions
a warp, 128 of them `mma`, and by the measured rates the `mma`s take longer than issuing the rest.
So the gap is waiting: each pass has two barriers, and 2 blocks give 8 warps to hide it behind.

*What it is not:* 1, 2 or 32 key heads took the same time, so reading the cache from L2 is not the
limit. Nothing spills.

## The plan

Each step is its own commit, measured in GPU cycles before and after, and kept only if it wins.
The times are estimates, each on top of the last.

| step | what changes | same answers? | attention at 300,000 |
|---|---|---|---|
| now | | | 108 s |
| 1 | even rounds | last bits may differ | about 85 s |
| 2 | less waiting in a block | yes | about 60 s |
| 3 | sums in f16 | rounds differently | about 40 s |
| 4 | keys in bytes, optional | rounds more | about 30 s |

*Step 0: measure first.* Keep the table's head counts in `time_a_long_prompt_step`, for Lightning's
and Qwen3's shapes, with the share of the card's rate reached. Record the replies to the recall
questions and some 200-token replies, to compare with.

*Step 1: even rounds.* Split the cache among blocks too, so they come to just under a whole number
of rounds, and join the pieces after, as `k_attn_part` and `k_attn_merge` do for a reply. The risks
are scratch memory, 8.5 MB a piece for Lightning, and a join that costs short prompts more than it
saves, so the benchmark decides where it starts.

*Step 2: less waiting,* in this order, each tried alone:

1. Build the kernel for the model's head size, which the compiler knows. 628 of the 2,048
   instructions are compares and selects, many asking whether a value is inside the head or the
   token's range, and the range needs asking only in a step's last cells.
2. Fewer registers: at 160, 3 blocks fit rather than 2.
3. Load behind the arithmetic. It was tried here and spilled, so only after 2.

*Step 3: sums in f16.* `mma` from f16 into f16 runs at twice the rate. Each 64 cells' sums would be
made in f16, then added to the running f32 ones: the values' product first, and the scores' only
if the checks pass, since a score near 16 could be off by 0.008. It pays only after step 2, when
the other instructions no longer cost as much as the `mma`s.

*Step 4: keys in bytes.* Four times today's rate for the scores, and half the keys' VRAM, for more
rounding than anything above. It needs Joe's decision and a wider quality test.

## How each step is checked

- *Correct:* the kernel's tests against a softmax on the CPU: pages out of order, a cache that
  spills, steps partly full.
- *The same model:* the recall questions, the same ones right and wrong, on Lightning and Qwen3.
- *Sound:* the PTX and the machine code, for spills and registers.
- *No slower elsewhere:* 500, 5,000 and 40,000 tokens on both models.

## Windows, and other ways off the square

Some models are trained so that most layers see only the last few thousand tokens, and a few see
everything. Those layers cost the same however long the prompt is. It is a property of the model:
put on one trained without it, a window changes the answers, so Jade does not add one.

Where a model has one, Jade should use it: a layer's attention should read only the cells in its
window. Today it refuses such a model: dovata's layouts know Llama 4's chunked layers, and the
compiler says their attention "does not see every cell".

## Left out

- The reply's attention, `k_attn_part`: it is bound by memory, so it is another problem.
- A cache that does not fit in VRAM, and Apple's GPU.

## As built

GPU time of attention in reading one prompt:

| | before | now |
|---|---|---|
| Lightning 30B-A3B, 40,358 tokens | 2,115 ms | 1,293 ms |
| Qwen3 0.6B, 19,628 tokens | 1,193 ms | 836 ms |

By the same line, 300,000 tokens of Lightning would take about 66 s of attention, from 108. Lightning
got the same ten of twelve recall questions right, and Qwen3 0.6B six where it got five.

For 32 heads, in ms a step, each change on top of the last. The first three rows were timed over 5
launches, and the last two over 400:

| | 8,192 cells | 32,768 cells |
|---|---|---|
| before | 1.90 | 6.47 |
| the cache in pieces | 1.68 | 5.46 |
| a kernel for heads 128 wide, and no look at who sees what where all do | 1.61 | 5.24 |
| wide loads | 1.35 | 4.84 |
| the values' sums in f16 | 1.24 | 4.41 |

- *Pieces.* Each round costs its cells and about 350 more to start, so the step tries 1 to 5 pieces
  and takes the cheapest. A short prompt stays whole.
- *The plan was wrong about waiting.* Loading behind the arithmetic gained 2 to 5% and then, with
  wide loads, lost it. Passes of 32 cells were slower. What cost the time was shared memory: with the
  `mma`s taken out, the loop still took most of its time.
- *Wide loads.* A dot product may take its values in any order, so keys, queries and values are laid
  out for a thread's pieces to lie side by side. A pass went from 256 loads of 4 bytes to 64 of 16,
  and from 72 stores to 16.
- *The values' sums in f16* are of weights divided by 64, so none is larger than the largest value.
  *The scores' sums stayed in f32:* they gained about 2%, not worth the rounding.
- *The card is at its 350 W limit* in this kernel and holds about 1,840 MHz, not the 1,950 the first
  version of this note assumed, so the shares of the rate above are some 6% too low. Moving fewer
  bytes saves power too.

What is left: 32 heads over 32,768 cells reach about 81% of the card's rate for f16 into f32, though
half the products now run at twice that. Step 4, keys in bytes, is the next large one, and it needs
Joe's decision.
