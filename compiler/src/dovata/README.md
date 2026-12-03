# `src/dovata/`: the dovata library

## What this subtree is

Each `.jde` file here is a package of the dovata library, which a program imports as `use dovata::<name>`. It sits beside the std library rather than in it: the std library is for any program, and these packages are for programs that run a model, over memory the dovata process holds. They are compiled into a program the way std packages written in Jade are, through the table in `src/lib/mod.rs`, whose entries name their root, `std` or `dovata`.

| File | Package | What it asks of `__infer` |
|---|---|---|
| `kv.jde` | `dovata::kv`, and its `Signal` class | `kv`: the tokens the cache holds, its capacity, emptying it, the slides a handler asked for, and ops 16 to 20, a prompt's tier |
| `experts.jde` | `dovata::experts` | `kv` ops 10 to 13: a mixture of experts' pick counts, which each layer's first `mul_mat_id` adds up in VRAM on NVIDIA (`infer::plan::InferPlan::expert_picks`) |
| `promptkit.jde` | `dovata::promptkit` | `data` 3 to 16: the model's turn format, which the backend writes from the plan (`infer::plan::InferPlan::turns`); and `kit`, which MIR writes from a prompt's type (0 plain, 1 thinking off, 2 on) for the prelude's `open_prompt`. The checker types its calls (`typechecker/infer/check.rs`, `promptkit_call`) |

## How `dovata::kv` works

`dovata::kv` is modelled on Unix signals in C. When a conversation no longer fits in the model's KV cache, `__infer.next` returns -2 before running anything, and the inference prelude, `src/infer/prelude.jde`, raises `kv.FULL`: it calls the module's private `_raise`, which runs the handler `kv.handle` installed, or `_stop` by default. A handler that returns `kv.RESUME` after `kv.slide` has its slides applied by the prelude, which drops those tokens from the conversation and slides the cache with them through `__infer.kv` op 7: for a cache `infer::plan::KvShift` describes, `codegen/infer/slide.rs` drops whole pages from the sequence's table and turns the kept keys back with `k_rope` (`jade.cu.rope`, or `jade.infer.rope` on Apple's GPU), so the next step carries on where it stopped. Op 7 gives how many cells it dropped, up to a page more than asked, and the prelude drops as many tokens. Where it cannot, the prelude empties the cache and the next step reads what is left from the start. Anything else raises `ContextFull`, a class every program has, declared in `typechecker/infer/builtins.rs` and `typechecker/resolve.rs`.

The prelude reaches `_raise` and `_take_slides` because the import pass treats it as library code; a program reaches only the public names, constants such as `kv.FULL` included. The slides a handler asks for are kept by the model's runtime, behind `__infer.kv`, not in a Jade global, so a reply, which async functions call, writes no global.

*What a prompt reads again.* The step keeps the ids the cache holds in `jade.infer.kv_ids`, and a dereference that starts another conversation keeps the cells whose ids match its own first ones, as far as they are pure: worked out from exactly the ids before them, which a cell `kv.slide` moved in place is not. `src/infer/rewrite.rs` finds the text every prompt of the program starts with and writes it into the prelude as `pinned_text`; the prelude's `pin_prefix` reads it into the cache when the model is set up and pins it with `__infer.kv` op 8, and a slide's `keep` never falls below what op 9 says is pinned.

`design/dovata-kv-cache.md` is the design, and `docs/docs/dovata.md` the page programs read.

## Who uses it

`src/lib/mod.rs` embeds each file; the import pass loads one when a program, or the inference prelude, `use`s it.
