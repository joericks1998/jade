---
id: dovata
title: The dovata library
sidebar_label: The dovata library
---

The dovata library is how a program that runs a model reaches the model's memory, which the dovata process holds. It sits beside the [standard library](stdlib), not in it: its packages are written `use dovata::<name>`, and each one exists only for programs that dereference a prompt.

| Import | Binds | What it is for |
|--------|-------|----------------|
| `use dovata::kv` | `kv` | The model's KV cache, and what happens when a conversation no longer fits in it |

## `dovata::kv`

A model reads a conversation, the prompt and then the reply it writes, through its KV cache: one cell per token. The cache grows with the conversation, up to the model's trained context length or the `--ctx` it was added with, and as far as fits the machine; `dovata status` and `dovata plan` show its capacity.

When a conversation needs more cells than the cache has, inference stops at once, wherever it is: before a prompt that does not fit runs, or in the middle of a reply. What happens next is the program's decision. `dovata::kv` works the way Unix signals do in C: the cache raises a signal, and a handler the program installed, as `signal(2)` installs one, says what happens next.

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
| `kv.MEMORY` | The signal raised when the cache cannot get memory to grow. Reserved: it is raised once the cache can spill to RAM |
| `kv.RESUME`, `kv.STOP` | What a handler returns |
| `kv.slide(keep, drop)` | From a handler: drop `drop` tokens of the conversation after its first `keep`, so the rest fits. Returns `drop` |
| `kv.held()` | The tokens the cache holds now |
| `kv.capacity()` | The most tokens the cache can hold |
| `kv.clear()` | Empty the cache; the next dereference reads its whole prompt again |

### Sliding the window

`kv.slide(keep, drop)` keeps a conversation going past the cache's capacity. The first `keep` tokens stay, since every later token attends to them; the `drop` tokens after them go; the rest move up. The model forgets what was dropped, so its answer changes. That is why a slide only happens in a handler the program wrote: the program is where that trade is accepted.

The model reads what is left again from the start after a slide, so a slide costs about one prompt's worth of reading. Dropping half the window at a time, as `sig.held / 2` does, pays that once per half a window.

`dovata::kv` names only what a program may use. Its functions starting with `_` belong to the inference prelude, and a program that calls one is refused.
