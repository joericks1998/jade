# `compiler/src/dovata/`

## Purpose

dovata holds the dovata library, the Jade packages a program imports as `use dovata::<name>` to manage the model it runs over memory the dovata process holds. They sit beside the std library rather than in it, since they are only for programs that run a model, but they are compiled into a program the same way std packages written in Jade are, through the `LIBRARIES` table in `src/lib/mod.rs`, whose entries name their root, `std` or `dovata`. Each package reaches the model through the hidden `__infer` package that [`src/codegen/infer/`](../codegen/infer/README.md) answers.

## Dependencies

- [`src/infer/`](../infer/README.md): `__infer`, the package these modules call with `use std::__infer`, and the plan's `expert_picks` and turn format they read through it.
- [`src/lib/`](../lib/README.md): the `LIBRARIES` table that embeds each file and the import pass that loads it.

## Files

- `kv.jde`: `dovata::kv` and its `Signal` class: the KV cache's tokens and capacity, `kv.handle` to install a handler for a signal such as `kv.FULL`, `kv.slide` and `kv.clear`, a prompt's tier, `VRAM`, `RAM` or `DISK`, through `resident`, `release` and `demote`, and the private `_raise` and `_take_slides` the inference prelude calls when a conversation no longer fits; with no handler, the dereference raises `ContextFull`, or `OutOfMemory` when there is no memory for it.
- `grammarkit.jde`: `dovata::grammarkit`, the grammars `int`, `float`, `bool` and `char`, declared as a program declares its own, and `json`, which only names the grammar `src/infer/rewrite.rs` builds from a class's fields for `grammarkit.json(City)`.
- `experts.jde`: `dovata::experts`, which reads the counts of the experts each layer's tokens picked, counted in VRAM on an NVIDIA GPU, and ranks each layer's experts by them; a dense model, or one on Apple's GPU, gives zeros and empty lists.
- `promptkit.jde`: `dovata::promptkit`, prompts in a model's own chat format: `model`, the `@promptkit.system_prompt` and `@promptkit.user` decorators, `turn`, and the pipe fn `mask`, built from the turn format dovata keeps in the model's plan.

## Who uses it

- `src/lib/mod.rs`: embeds each file in `LIBRARIES`, which the import pass loads when a program or the prelude `use`s one.
- `src/infer/prelude.jde`: `use dovata::kv`, to raise its signals and apply the slides a handler asked for.
- `src/type_inferer/infer/check.rs`: `promptkit_call` types the calls into `dovata::promptkit`, whose model is part of a prompt's type.
- `src/infer/rewrite.rs`: reads the `system_prompt`, `user` and `turn` calls a prompt starts with, for its role, its kit and its model.
- Programs that run a model: `use dovata::kv`, `use dovata::experts` and `use dovata::promptkit`.
