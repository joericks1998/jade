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
| `use dovata::promptkit` | `promptkit` | Prompts in the model's own chat format: system and user turns, conversations, and a mask for the reply |
| `use dovata::grammarkit` | `grammarkit` | Grammars to constrain a reply with: `int`, `float`, `bool`, `char`, and `json(City)` for a class's fields |

## `dovata::kv`

A model reads a conversation, the prompt and then the reply it writes, through its KV cache: one cell per token. The cache grows with the conversation, up to the length the model was trained for or 299,520 tokens, whichever is less. `dovata add --ctx N` sets another limit, shorter or longer, up to the trained length. `dovata add` takes the memory for it, and `dovata status` shows how much. To debug where a model's memory is, `dovata plan NAME`, with the name `dovata status` gives it, prints the plan dovata made, and `--json` every tensor's place.

When a conversation needs more cells than the cache has, inference stops at once, wherever it is: before a prompt that does not fit runs, or in the middle of a reply. What happens next is the program's decision. `dovata::kv` works the way Unix signals do in C: the cache raises a signal, and a handler the program installed, as `signal(2)` installs one, says what happens next.

### Where the cache lives

On an NVIDIA GPU, the KV cache grows as conversations need it:

| | default | set with |
|---|---|---|
| taken in VRAM when the model is added | 2 GiB | `--kv-start` |
| the most it takes in VRAM | 4 GiB | `--kv-vram` |
| the most it takes in RAM past that | 2 GiB | `--kv-ram` |
| left free on the card for everything else | 1 GiB | |

A program asks dovata for more before it reads a prompt that needs it, and ahead of a reply, so a reply does not wait. Past its VRAM, or when the card has no more to give, a conversation goes on in RAM, which the GPU reads over PCIe at every token: correct, but several times slower, so raise `--kv-vram` for long conversations on a card with room. Out of both, idle conversations make room, then a prompt waits for a reply under way to end, and then `OutOfMemory`. When no program runs the model, dovata takes back what its cache grew by. All programs on a model share these limits, and several models can be held at once, each with its own. A model with Mamba layers starts with room for 8 conversations' states, which grow in VRAM too.

On a Mac, and on an NVIDIA GPU with `--vram-only`, the cache cannot grow into other memory: when the trained length does not fit, it is as long as does, and filling it is running out of memory. `dovata add --vram SIZE` caps the VRAM a model may use. A q8_0 cache, `--kv q8_0`, takes half the memory of the default f16 one and a q4_0 cache a quarter, at some cost in quality; small models may need f16 or q8_0 keys, `--kv-k`.

### More than one program at once

Several programs may run models at once: each gets its own CUDA context, and the GPU takes turns between them. Each model dovata holds has its own memory, so programs on different models never meet. Programs on the same model share its weights, which each maps read-only, so no program can change what the others read: on NVIDIA the GPU refuses a write to them, as the CPU does to weights in RAM. They share one KV cache, and the Mamba state of a model that has it: one pool for the model, which every program and every thread on it uses, and one record of which conversation holds which pages. They take turns on it, a step at a time, and a program that gets its turn back finds its conversation as it left it. A prompt another program already read is not read again: a second program asking with the same long system prompt reads only what is new. A turn lasts until the program's reply ends, so a second program usually waits for the first one's reply. It ends sooner when the program stops asking for tokens, for at most 2 seconds, or when a long reply has had its share while another program waits. A program stopped or ended by a signal while it runs a step, such as Ctrl-Z or Ctrl-C, finishes the step first, so it never holds the model while it is stopped, and never leaves the model's shared memory half written; Ctrl-C twice ends it at once. `SIGKILL` cannot wait: the next program to take the turn finds the record marked as in the middle of a change, with the pages the change wrote into listed, and cuts each conversation before the first of them, so only what that change touched is read again. A program that exits, or is killed, leaves its conversations behind; dovata ends them within a second, and their pages stay cached for any prompt that starts the same way. Nor can `SIGSTOP`, a debugger or a paused container, so dovata ends a program that stays stopped for 30 seconds in the middle of a step, and logs it; `DOVATA_STOPPED_LIMIT` in `dovata start`'s environment sets the seconds, and 0 lets it stay, for debugging.

### What a prompt reads again, and what stays

The cache is cut into pages, 256 cells each by default, one pool for the model, and each conversation gets a sequence of its own: its pages, in order, and the token ids they hold. A prompt owns its sequence for as long as it lives, and assigning the variable, as `p = p + reply` does, keeps it, so a chat's next turn reads only the new turn; a string dereferenced as it is has one for that reply. Two prompts that take turns on one model, such as the two sources of `?a, ?b |> f`, never push each other out. A dereference keeps the cells of its sequence whose ids start its prompt and reads only the rest, so a chat's next turn, which sends the whole conversation again, reads only the new turn. A new conversation starts from whole pages another holds with the same ids, an earlier prompt's or the pinned text's, and reads from there; the partial page at the end of what matched is read again. When a reply is done its pages stay cached for the next prompt that starts the same way, until the pool needs them. `kv.tokens_read()` counts the tokens the model has read since the program started, which shows how much the cache saved. design/dovata-paged-kv.md has the design.

Replies that run at once on one model share its steps. Each token of a reply is one step, which reads all the model's weights, so a step that runs a token of several replies costs little more than a step of one. When several tasks of a program are generating replies on the same model, as prompts dereferenced in several async functions are, each waits for the others' next tokens for a moment, and one step runs them all. On NVIDIA, eight replies on Qwen3 14B run about four times as many tokens a second as one, and every reply is the text it would be alone, bit for bit. A prompt still being read runs in a step of its own between the shared ones. The most replies a step shares is the rows of logits dovata planned, `dovata add --outputs N`, 32 by default; a model added with an earlier dovata plans one. Apple's GPU and a model whose experts are offloaded to RAM run each reply's steps on their own for now, and programs that share an instance take turns between steps, as before. `kv.batched()` counts the tokens generated in shared steps. design/dovata-batching.md has the design.

NVIDIA's newer Nemotron models, such as Nemotron 3 Nano and Nemotron 3.5 Lightning, mix attention with Mamba layers, and run on NVIDIA GPUs. A Mamba layer keeps one state for a whole conversation instead of a row for each token, tens of megabytes of VRAM for each, so dovata plans room for a fixed number: one for each of the `--outputs` replies a step shares, and 4 more. When every one has a reply going on, the next prompt waits for a reply to end, so add the model with `--outputs` as large as the replies you run at once. A prompt that repeats the start of an earlier one starts from a state saved at a page of the cache, and one that parts from it before then is read from the start. `kv.slide` reads the conversation again on these models.

Each page is in one of three tiers: VRAM, where the conversation running now is; RAM, where recently run conversations go, and a long one's overflow; and a swap file on disk, for idle ones when RAM is full too. When VRAM runs out, a finished conversation's pages go first, then the idle conversation run least recently moves down a tier, and it comes back when it runs again, without reading anything again. A conversation whose reply is under way stays where it is: each token reads all of its pages. On an NVIDIA GPU, while VRAM is full, idle conversations are copied to RAM beside the steps that run, so that making room has nothing to send. Only when every tier is full does a conversation lose its pages and read them again on its next turn. The RAM tier is the part of the cache past what VRAM holds on an NVIDIA GPU; on Apple's unified memory the cache is one tier before the swap file. The swap file is the model's, `kv-swap` in its directory: dovata makes it when the model is added, as long as the swap file's pages but taking no disk until a page goes there, every program on the model moves pages to it and reads them back, and it goes when the model is removed.

`dovata add` sets the tiers' sizes: `--kv-vram SIZE` caps the VRAM each instance's cache takes, the rest going to RAM; `--kv-disk SIZE` caps the swap file, as large as the cache by default, and `--kv-disk 0` turns it off; `--kv-page CELLS` sets the page size, and one so small that the cache cuts into more than 1,024 pages is refused when the model is added. A program that must never wait for a conversation to move sets `evict = "none"` under `[model]` in `jade.toml`: then a prompt that finds no free page raises `kv.MEMORY` instead. `kv.resident(p)` keeps a prompt in VRAM until `kv.release(p)`, `kv.demote(p, kv.DISK)` moves one down now, and `kv.tier(p)` says where it is. Since the cache is every program's on the model, a program asks dovata to keep a prompt in VRAM, or to pin the prefix every prompt of it starts with, and dovata makes the setting in the order programs ask; it sets no limit on how much one program keeps, so programs that keep more than fits are the programmer's to sort out. None of them moves the prompt the way passing it to a function would.

The compiler also finds the text every prompt of the program starts with, such as a system prompt written as a literal at the front of each one, and compiles it into the program. When the program sets the model up, it reads that text into the cache and pins its whole pages, the part prompts can share; text shorter than a page pins nothing. `kv.pinned()` says how many tokens are pinned, `kv.slide` never drops them, and `kv.clear()` keeps them. A prompt that does not start with the pinned text still runs, from the start. The compiler sees a prompt's fixed start in a string literal, the literal start of an f-string, and the left side of a `+`; a prompt built by a function call, or a string dereferenced as it is without a fixed start, pins nothing.

### Prompts saved between runs

A program loses its cache when it exits, so it reads a long text again each time it runs. To keep it, set `save_prompts` in `jade.toml`:

```toml
[model]
name = "qwen3-14b"
save_prompts = true
```

When a reply is over, the whole pages of its prompt go to `.jade-cache`, a folder beside the program, or beside the source file under `jade run`. A later run whose prompt starts with the same text loads those pages and reads only what follows, and `kv.tokens_read()` shows it. Programs in one folder share what they save. Prompts of 2,048 tokens or fewer are not saved, since they are quick to read.

- *It holds your prompts.* The files have each prompt's tokens, which turn back into its text, and they are not encrypted. Only your user can open the folder, and git leaves it out.
- *It has no size limit.* It takes what the KV cache does: 6 KB a token for Nemotron 3.5 Lightning, about 160 for Qwen3 14B. A model with Mamba layers also saves a state of tens of megabytes every 16,384 tokens. Delete the folder whenever you like.
- *A full disk is no error.* The program stops saving and goes on.
- *Another model, page size or version of jade* does not use what this one saved.

Apple's GPU cannot save prompts yet, and a build that asks for it there says so.

### With no handler: `ContextFull` and `OutOfMemory`

By default, as a signal's default action ends a C program, the dereference raises one of two classes every program has, like `RuntimeError`. A conversation longer than the model or the user allows raises `ContextFull`:

| Field | Holds |
|-------|-------|
| `held` | The tokens the conversation needed |
| `capacity` | The tokens the cache can hold |
| `reason` | `"trained"` for the length the model was trained for, `"limit"` for the `--ctx` it was added with, or the 299,520 tokens it gets without one |
| `partial` | The reply so far, `""` when the prompt alone did not fit |

A conversation the machine has no memory left for raises `OutOfMemory`, once every idle conversation has made what room it can:

| Field | Holds |
|-------|-------|
| `held` | The tokens the conversation needed |
| `needed` | The bytes of cache those tokens take |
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

A handler takes a `Signal`, with `held`, `capacity`, the most tokens the cache may hold, and `partial`, and returns what happens next:

| Return | Means |
|--------|-------|
| `kv.RESUME` | Carry on with the dereference, over the conversation as the handler left it |
| `kv.STOP` | Stop: the dereference raises `ContextFull` for `kv.FULL` and `OutOfMemory` for `kv.MEMORY` |

A handler that returns `kv.RESUME` without making room, such as one that calls nothing, stops as `kv.STOP` does: the conversation still does not fit.

### Functions and values

| Name | Description |
|------|-------------|
| `kv.handle(signal, handler)` | Install `handler` for `signal`, replacing the one before |
| `kv.FULL` | The signal raised when the conversation is longer than the model was trained for, or than the `--ctx` it was added with |
| `kv.MEMORY` | The signal raised when the cache cannot get memory to grow: no tier can make room, or `evict = "none"` and VRAM has no free page. With no handler, `OutOfMemory` |
| `kv.RESUME`, `kv.STOP` | What a handler returns |
| `kv.slide(keep, drop)` | From a handler: drop `drop` tokens of the conversation after its first `keep`, or after the pinned tokens when there are more, so the rest fits. The cache drops whole pages, so up to a page more may go. Returns `drop` |
| `kv.held()` | The tokens the conversation that ran last holds in the cache |
| `kv.tokens_read()` | The tokens the model has read since the program started: those the cache held already were not read again |
| `kv.batched()` | The tokens the model has generated in steps shared by more than one reply |
| `kv.pinned()` | The tokens pinned at the start of the cache: the text every prompt starts with, which a slide never drops |
| `kv.capacity(tier = t)` | The most tokens one conversation can hold, or, given `kv.VRAM`, `kv.RAM` or `kv.DISK`, the tokens that tier holds |
| `kv.resident(p)`, `kv.release(p)` | Keep prompt `p`'s conversation in VRAM, bringing it there where room can be made, and let it move again |
| `kv.demote(p, tier)` | Move `p`'s conversation down to `kv.RAM` or `kv.DISK` now, as far as that tier has room |
| `kv.tier(p)` | The slowest tier `p` has a page in, or -1 for none |
| `kv.clear()` | Empty the cache but for the pinned tokens; the next dereference reads its prompt again from there |

### Sliding the window

`kv.slide(keep, drop)` keeps a conversation going past the cache's capacity. The first `keep` tokens stay, since every later token attends to them; the `drop` tokens after them go; the rest move up. The model forgets what was dropped, so its answer changes. That is why a slide only happens in a handler the program wrote: the program is where that trade is accepted.

On an NVIDIA GPU and on Apple's the cache slides in place: it drops the dropped tokens' pages, a whole number of them, so up to a page more may go than asked, and the keys after them are turned back by the distance they moved, so the reply carries on at once, for llama, Qwen2 and Qwen3 models with an f16, bf16 or f32 cache. Their later tokens still carry what they read from the dropped ones, as llama.cpp's context shift does. Elsewhere, and for other models, the model reads what is left again from the start, which costs about one prompt's worth of reading, and those tokens are read as if the dropped ones had never been there. Dropping half the window at a time, as `sig.held / 2` does, pays either cost once per half a window.

`dovata::kv` names only what a program may use. Its functions starting with `_` belong to the inference prelude, and a program that calls one is refused.

## `dovata::experts`

A mixture-of-experts model, such as Qwen3-30B-A3B, runs each token through only a few of each layer's experts, the ones its router picks. Use falls off roughly exponentially from a layer's most picked expert to its least, so dovata can keep the experts picked least in RAM and the rest in VRAM, and the GPU reads an expert from RAM over PCIe only when a token picks it. To know which experts those are, dovata needs the model's *expert order*: for each layer, its expert ids, most picked first.

On an NVIDIA GPU, each layer counts the experts its tokens pick, from when the program sets the model up, prompts and replies alike. `dovata::experts` reads the counts, so a program that reads a sample of text through the model can write the order:

```jade
use dovata::experts
use std::fs

pipe fn first(src) {
    for piece in src {
        yield piece
        return
    }
}

prompt p = fs.read("sample.txt")
?p |> first |> print     // reads the sample, and writes one token
print(experts.order_json(0), to = fs.open("qwen3-30b-a3b.order.json"), end = "")
```

| Name | What it does |
|------|--------------|
| `experts.layers()` | The layers whose picks are counted: the model's layers with experts, or 0 for a dense model or on Apple's GPU, which counts none |
| `experts.count()` | The experts of each such layer, or 0 |
| `experts.picks()` | Every layer's pick counts so far: a list per layer, a count per expert, by id |
| `experts.order()` | Every layer's expert ids, most picked first, fewer ids first among equal counts |
| `experts.order_json(tokens)` | The order as dovata's `expert_order` JSON, with `tokens`, how much text the counts came from, in its provenance |

Experts are the only weights dovata keeps in RAM on an NVIDIA GPU. Every token needs the others, so a model whose other weights do not fit in VRAM is refused. When offloading experts would make it fit, the error gives the share to use.

To offload experts, tell dovata the share of each layer's experts not to keep in VRAM when you add the model:

```
dovata add Qwen3-30B-A3B-Q4_K_M.gguf --offload-experts 0.5
```

dovata keeps every expert in RAM, and holds a fixed block of VRAM with pages for the rest of the share, one expert a page. Half of each layer's pages are for the experts picked most, by a score that halves every 64 tokens. The other half are a buffer: an expert a token picks that has no page is copied into the one whose expert was picked longest ago, by the GPU itself, over PCIe. The block is taken and filled by `dovata add`, and every program on the model uses it, so one starts with the experts the last one used. Any MoE model can be added this way, with up to 512 experts a layer. An order, from `--expert-order`, is only what the pages are filled with at first. A program runs the same either way, and its answers are the same: only where the experts are changes, and how fast a token is when it picks one in RAM. On an RTX 3090, Qwen3-30B-A3B writes a reply at 13.5 ms a token with half its experts offloaded and 17.4 with 70%, against 11.2 with all of them in VRAM. Nemotron 3.5 Lightning takes 13.3 and 17.3, against 8.1.

## `dovata::promptkit`

A chat model is trained on turns wrapped in the text of its chat template, the Jinja template its GGUF carries: Qwen's `<|im_start|>user\n ... <|im_end|>\n`, Llama 3's headers. `dovata::promptkit` wraps a program's prompts in that text, from decorators, without a template engine in the program.

```jade
use dovata::promptkit

let qwen = promptkit.model("qwen3-0.6b")

@promptkit.system_prompt(model = qwen)
prompt rules = "Be brief."

@promptkit.user(model = qwen)
prompt ask = "What is 17 * 3? Answer with the number."

?(rules + ask) |> promptkit.mask |> print   // 17 × 3 = 51.
```

### The turn format

The plan's tokenizer comes from the model's `tokenizer.json`: one beside the model file, or else, for a GGUF on disk, one dovata rebuilds from the tokenizer the GGUF carries and keeps in `~/.dovata/tokenizers`, or else one from the model's or its base model's Hugging Face repo. dovata rebuilds byte-level BPE with Qwen 2's, Llama 3's, GPT-2's or SmolLM's split, and gets the same ids as the Hugging Face file on llama.cpp's tokenizer tests; a GGUF with another tokenizer still needs its `tokenizer.json`, or `--tokenizer FILE`.

When `dovata add` adds a model, dovata renders its chat template with marker messages and keeps a *turn format* in the plan's tokenizer section:

- the text that starts every prompt, such as Llama 3's `<|begin_of_text|>`;
- each role's prefix and suffix, for system, user and assistant turns;
- the assistant's opening, with thinking off and on;
- the end-of-turn text, such as `<|im_end|>`;
- the tags around the model's thinking, such as `<think>` and `</think>`;
- what the template puts first when a prompt has no system turn, its *implicit* system prompt. SmolLM2's template adds a default system prompt, and most add nothing.

dovata checks what it found by rendering a sample three-turn conversation both with the template and from the turn format, and the two must match. A template that does more than wrap each turn in fixed text, one that prints a message twice or wraps the last user turn differently from the first, is recorded as such, with the reason, and a program that uses `promptkit` with that model is refused at build with it. A GGUF with no chat template has no turn format either. Checked on Qwen3 0.6B, Qwen3 30B-A3B and SmolLM2 360M.

A model added before dovata 3.4 has no turn format in its plan. Remove it and add it again.

The compiler writes the turn format into the program, so a decorator's work at run time is joining strings, and `?` adds the start of the conversation, the implicit system prompt when the prompt has no system turn, and the assistant's opening.

### Functions

| Name | Description |
|------|-------------|
| `promptkit.model(name)` | Name the model a prompt goes to. `name` is a literal, as dovata knows the model: it becomes the prompt's type, `prompt for qwen3-0.6b` |
| `@promptkit.system_prompt(model = m)` | A `decorator fn` that wraps a prompt's text as a system turn. With a literal text, the build pins the turn in the model's KV cache |
| `@promptkit.user(model = m, think = false)` | A `decorator fn` that wraps a prompt's text as a user turn. `think = true`, a literal, has `?` open the assistant's turn with thinking on |
| `promptkit.turn(text, role = "user", model = m)` | One turn of a conversation, `role` `"system"`, `"user"` or `"assistant"`, for building a whole conversation in a loop |
| `promptkit.mask(tokens = false, think = false)` | A `pipe fn` that drops the model's special tokens and its thinking section from what goes on. `tokens = true` keeps the special tokens, and `think = true` the thinking |

`+` joins prompts for one model, and text into a prompt. Joining prompts for two models, or a promptkit prompt and an undecorated one, is a compile error.

### The reply is raw

`?p` on a promptkit prompt gives everything the model wrote, the thinking section and its tags and the end-of-turn marker included, and `?p |> print` streams every token. `promptkit.mask` shields those from what is printed; the model samples the same tokens either way. With a [tap](operators.md#taps--x) before the mask, one pipe keeps the raw reply and prints the clean one:

```jade
let raw = ""
?(rules + ask) |> ?raw |> promptkit.mask |> print   // 17 × 3 = 51.
print(raw)                                          // 17 × 3 = 51.<|im_end|>
```

### Several models in one program

Every model a program names with `promptkit.model` runs in it, each with a runtime of its own (its KV cache, tokenizer, turn format and lock) in one GPU context. dovata must hold each one, and each plan must have a turn format. An undecorated prompt goes to the program's own model, the one `[model] name` in `jade.toml` picks, or else the one dovata added first; a program whose prompts all name a model needs no `jade.toml` model.

```jade
use dovata::promptkit
use dovata::kv

let qwen = promptkit.model("qwen3-0.6b")
let smol = promptkit.model("smollm2-360m")

@promptkit.user(model = qwen)
prompt q = "What is the capital of France? One word."
@promptkit.user(model = smol)
prompt s = "What is the capital of Italy? One word."

?q |> promptkit.mask |> print        // Paris.
?s |> promptkit.mask |> print        // goes to SmolLM2, with its own chat format
print(kv.held(model = qwen))         // each model's cache is its own
```

`dovata::kv` and `dovata::experts` take `model = m`; without it they read the program's own model. `promptkit.mask` reads the tags of the model whose prompt heads its pipe. A function that dereferences its parameter sends each call's prompt to one model, so the build refuses one called with prompts for two models; give each model's prompts a function of their own. Handlers installed with `kv.handle` serve every model.

See [LLM Integration](llm.md#promptkit-the-models-chat-format) for thinking, conversations and the errors.

## `dovata::grammarkit`

Grammars a program constrains a reply with, without writing GBNF. Each goes straight after `?p`, as a program's own grammar does, and the GPU masks every token that would leave it.

```jade
use dovata::grammarkit

prompt legs = "How many legs does a spider have? Answer with just the number."
print(toInt(?legs |> grammarkit.int))   // 8
```

| Name | What the model may write |
|------|--------------------------|
| `int` | A whole number: an optional minus, then `0` or up to 18 digits with no leading zero, so `toInt` always reads it |
| `float` | A number like `int`, with an optional fraction and exponent |
| `bool` | `true` or `false` |
| `char` | One printable character |
| `json(City)` | A JSON object with the class's fields, each once and in order, each value the JSON its type takes |

The tables behind a grammar are built for each model the program uses, from its vocabulary, when the program is built. See [Constraining with a Grammar](llm.md#constraining-with-a-grammar) for declaring your own, thinking, and `PromptOverflow`.
