# `src/dovata/`: the dovata library

## What this subtree is

Each `.jde` file here is a package of the dovata library, which a program imports as `use dovata::<name>`. It sits beside the std library rather than in it: the std library is for any program, and these packages are for programs that run a model, over memory the dovata process holds. They are compiled into a program the way std packages written in Jade are, through the table in `src/lib/mod.rs`, whose entries name their root, `std` or `dovata`.

| File | Package | What it asks of `__infer` |
|---|---|---|
| `kv.jde` | `dovata::kv`, and its `Signal` class | `kv`: the tokens the cache holds, its capacity, emptying it, and the slides a handler asked for |

## How `dovata::kv` works

`dovata::kv` is modelled on Unix signals in C. When a conversation no longer fits in the model's KV cache, `__infer.next` returns -2 before running anything, and the inference prelude, `src/infer/prelude.jde`, raises `kv.FULL`: it calls the module's private `_raise`, which runs the handler `kv.handle` installed, or `_stop` by default. A handler that returns `kv.RESUME` after `kv.slide` has its slides applied by the prelude, which drops those tokens from the conversation and empties the cache, so the next step reads what is left from the start. Anything else raises `ContextFull`, a class every program has, declared in `typechecker/infer/builtins.rs` and `typechecker/resolve.rs`.

The prelude reaches `_raise` and `_take_slides` because the import pass treats it as library code; a program reaches only the public names, constants such as `kv.FULL` included. The slides a handler asks for are kept by the model's runtime, behind `__infer.kv`, not in a Jade global, so a reply, which async functions call, writes no global.

`design/dovata-kv-cache.md` is the design, and `docs/docs/dovata.md` the page programs read.

## Who uses it

`src/lib/mod.rs` embeds each file; the import pass loads one when a program, or the inference prelude, `use`s it.
