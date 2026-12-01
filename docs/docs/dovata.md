---
id: dovata
title: The dovata library
sidebar_label: The dovata library
---

The dovata library is how a program that runs a model reaches the model's memory, which the dovata process holds. It sits beside the [standard library](stdlib), not in it: its packages are written `use dovata::<name>`, and each one exists only for programs that dereference a prompt.

| Import | Binds | What it is for |
|--------|-------|----------------|
| `use dovata::kv` | `kv` | The model's KV cache, and what happens when a conversation no longer fits in it |
| `use dovata::experts` | `experts` | A mixture-of-experts model's experts: how often each was picked, and their order for offloading |

## `dovata::kv`

A model reads a conversation, the prompt and then the reply it writes, through its KV cache: one cell per token. The cache grows with the conversation, up to the model's trained context length or the `--ctx` it was added with, and as far as fits the machine; `dovata status` and `dovata plan` show its capacity.

When a conversation needs more cells than the cache has, inference stops at once, wherever it is: before a prompt that does not fit runs, or in the middle of a reply. What happens next is the program's decision. `dovata::kv` works the way Unix signals do in C: the cache raises a signal, and a handler the program installed, as `signal(2)` installs one, says what happens next.

### Where the cache lives

On an NVIDIA GPU, weights keep VRAM first and the KV cache takes what they leave. When that is not the whole cache, the cells past it go to host memory, which the cache takes a thousand cells at a time as a conversation reaches it, and the GPU reads them over PCIe, which is slower; `dovata plan` notes where the split is. `dovata add --vram SIZE` caps the VRAM a model may use. A q8_0 cache, `--kv q8_0`, takes half the memory of the default f16 one and a q4_0 cache a quarter, at some cost in quality; small models may need f16 or q8_0 keys, `--kv-k`.

### More than one program at once

Several programs may run models at once: each gets its own CUDA context, and the GPU takes turns between them. Each model dovata holds has its own memory, so programs on different models never meet. Programs on the same model share its weights, and by default one KV cache: they take turns on it, a step at a time, and a program whose cache another program used since reads its conversation again, so each gets the answers it would alone. To let programs on one model run side by side, each with a cache of its own, add it with `dovata add <model> --instances N`: the weights are held once and each instance gets a KV cache and scratch of its own, the VRAM the weights leave split among the caches. A program claims a free instance when it starts and keeps it until it exits; more programs than instances share them. An extra instance costs its cache, about 2.5 GiB for Qwen3 14B at 16,384 tokens in f16, and the program's own CUDA context, about half a gigabyte.

### What a prompt reads again, and what stays

The cache keeps the token ids it holds. A dereference whose prompt starts with ids the cache already holds keeps those cells and reads only the rest, so a chat's next turn, which sends the whole conversation again, reads only the new turn.

The compiler also finds the text every prompt of the program starts with, such as a system prompt written as a literal at the front of each one, and compiles it into the program. When the program sets the model up, it reads that text into the cache and pins it: `kv.pinned()` says how many tokens, `kv.slide` never drops them, and `kv.clear()` keeps them. A prompt that does not start with the pinned text still runs; it just overwrites it. The compiler sees a prompt's fixed start in a string literal, the literal start of an f-string, and the left side of a `+`; a prompt built by a function call, or a string dereferenced as it is without a fixed start, pins nothing.

### With no handler: `ContextFull`

By default, as a signal's default action ends a C program, the dereference raises `ContextFull`, a class every program has, like `RuntimeError`:

| Field | Holds |
|-------|-------|
| `held` | The tokens the conversation needed |
| `capacity` | The tokens the cache can hold |
| `reason` | `"capacity"` |
| `partial` | The reply so far, `""` when the prompt alone did not fit |

So a program that does nothing sees an exception, and one that compacts its own prompt catches it and sends again. No `use` is needed for this:

```jade
try {
    answer = ?chat
} catch ContextFull e {
    history = summarize(history)
    answer = ?chat
}
```

### Installing a handler

```jade
use dovata::kv

fn on_full(sig) {
    // sig.held, sig.capacity, sig.partial
    kv.slide(4, sig.held / 2)
    return kv.RESUME
}

kv.handle(kv.FULL, on_full)

answer = ?chat
```

A handler takes a `Signal`, with the same `held`, `capacity` and `partial` as `ContextFull`, and returns what happens next:

| Return | Means |
|--------|-------|
| `kv.RESUME` | Carry on with the dereference, over the conversation as the handler left it |
| `kv.STOP` | Stop: the dereference raises `ContextFull` |

A handler that returns `kv.RESUME` without making room, such as one that calls nothing, stops as `kv.STOP` does: the conversation still does not fit.

### Functions and values

| Name | Description |
|------|-------------|
| `kv.handle(signal, handler)` | Install `handler` for `signal`, replacing the one before |
| `kv.FULL` | The signal raised when the cache cannot hold the conversation |
| `kv.MEMORY` | The signal raised when the cache cannot get memory to grow: on an NVIDIA GPU, the cells past what VRAM holds live in host memory, which the cache takes as a conversation reaches it, and the machine had none left. With no handler, `ContextFull` with reason `"memory"` |
| `kv.RESUME`, `kv.STOP` | What a handler returns |
| `kv.slide(keep, drop)` | From a handler: drop `drop` tokens of the conversation after its first `keep`, or after the pinned tokens when there are more, so the rest fits. Returns `drop` |
| `kv.held()` | The tokens the cache holds now |
| `kv.pinned()` | The tokens pinned at the start of the cache: the text every prompt starts with, which a slide never drops |
| `kv.capacity()` | The most tokens the cache can hold |
| `kv.clear()` | Empty the cache but for the pinned tokens; the next dereference reads its prompt again from there |

### Sliding the window

`kv.slide(keep, drop)` keeps a conversation going past the cache's capacity. The first `keep` tokens stay, since every later token attends to them; the `drop` tokens after them go; the rest move up. The model forgets what was dropped, so its answer changes. That is why a slide only happens in a handler the program wrote: the program is where that trade is accepted.

On an NVIDIA GPU the cache slides in place: the kept cells move down and their keys are turned back by the distance they moved, so the reply carries on at once, for llama, Qwen2 and Qwen3 models with an f16, bf16 or f32 cache. Their later tokens still carry what they read from the dropped ones, as llama.cpp's context shift does. Elsewhere, and for other models, the model reads what is left again from the start, which costs about one prompt's worth of reading, and those tokens are read as if the dropped ones had never been there. Dropping half the window at a time, as `sig.held / 2` does, pays either cost once per half a window.

`dovata::kv` names only what a program may use. Its functions starting with `_` belong to the inference prelude, and a program that calls one is refused.

## `dovata::experts`

A mixture-of-experts model, such as Qwen3-30B-A3B, runs each token through only a few of each layer's experts, the ones its router picks. Use falls off roughly exponentially from a layer's most picked expert to its least, so dovata can keep the experts picked least in RAM and the rest in VRAM, and the GPU reads an expert from RAM over PCIe only when a token picks it. To know which experts those are, dovata needs the model's *expert order*: for each layer, its expert ids, most picked first.

On an NVIDIA GPU, each layer counts the experts its tokens pick, from when the program sets the model up, prompts and replies alike. `dovata::experts` reads the counts, so a program that reads a sample of text through the model can write the order:

```jade
use dovata::experts
use std::fs

set_max_tokens(1)
prompt p = fs.read("sample.txt")
?p
fs.write("qwen3-30b-a3b.order.json", experts.order_json(0))
```

| Name | What it does |
|------|--------------|
| `experts.layers()` | The layers whose picks are counted: the model's layers with experts, or 0 for a dense model or on Apple's GPU, which counts none |
| `experts.count()` | The experts of each such layer, or 0 |
| `experts.picks()` | Every layer's pick counts so far: a list per layer, a count per expert, by id |
| `experts.order()` | Every layer's expert ids, most picked first, fewer ids first among equal counts |
| `experts.order_json(tokens)` | The order as dovata's `expert_order` JSON, with `tokens`, how much text the counts came from, in its provenance |

To offload experts, tell dovata the share of each layer's experts not to keep in VRAM when you add the model:

```
dovata add Qwen3-30B-A3B-Q4_K_M.gguf --offload-experts 0.5
```

dovata keeps every expert in RAM, and the program keeps the rest in VRAM: as it runs, it moves the experts its tokens pick most into VRAM and reads the others over PCIe when a token picks one. Any MoE model can be added this way. An order, from `--expert-order`, is only where the program starts, before it has counted any picks. A program runs the same either way, and its answers are the same: only where the experts are changes, and how fast a token is when it picks one in RAM. On an RTX 3090, Qwen3-30B-A3B writes a reply at 15.9 ms a token with half its experts offloaded, against 14.5 with all of them in VRAM.

