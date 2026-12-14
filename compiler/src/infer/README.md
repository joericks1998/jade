# `compiler/src/infer/`

## Purpose

infer is how a prompt dereference, `?p`, compiles into a program that runs a language model on the GPU, over memory the dovata process holds, with no runtime library or model server in between. Before checking, `rewrite.rs` adds the Jade prelude, which tokenizes text and decodes the reply, and turns each dereference into a call into it; at build time `plan.rs` calls dovata's library for the model's plan and record, which say where every tensor sits, which ggml ops make one forward step, how the model tokenizes text and where each region of its memory is. [`src/codegen/infer/`](../codegen/infer/README.md) then writes the kernels, the op table and each region's name or handle into the program, which opens the memory itself and sends no message to dovata.

## Dependencies

- `dovata`, the library, built with `default-features = false`: `dovata::host` to find the process and read its records, and `dovata::memplan`, `dovata::layout` and `dovata::repack` for the plan's types.
- A running dovata process holding the model, at build time and at run time, except with `JADE_SCRIPTED_MODEL` set.
- [`src/builtins/`](../builtins/README.md): `Package`, for `__infer`, the prelude's own package.
- [`src/frontend/`](../frontend/README.md): the parser's tree, which `rewrite.rs` walks and the prelude is parsed into.
- `llama-tokenize` and `llama-simple` from llama.cpp, on `PATH`: only for `tests.rs`.

## Files

- `mod.rs`: declares the modules and `INFER_PKG`, the `__infer` package the prelude calls.
- `rewrite.rs`: adds `prelude.jde` to the merged program in a namespace of its own and replaces each dereference with a call into it, such as `?p` with `reply$N(__infer.text(p), __infer.kit(p))` and `?p |> f` with `reply_pieces$N(…) |> f`; it numbers the grammars the program's stages name, leaving the rest without tables, builds `grammarkit.json(City)`'s from the class's fields, turns `?p |> G` into `reply_pieces$N(…, grammar_id = n)` and a converter around it into `reply_text$N`, and refuses a grammar anywhere else; it also works out the text every prompt starts with, which the program pins in the KV cache.
- `prelude.jde`: the byte-level BPE tokenizer, the decoder, and the functions dereferences become, such as `reply`, `reply_int` and `reply_pieces`. `reply_pieces` takes a grammar id, keeps the reply's grammar state, passes it to `__infer.next` with each step, leaves thinking free, and raises `PromptOverflow` when the reply ends before the grammar can; `reply_text` is its whole text, for a converter around `?p |> G`.
- `plan.rs`: `from_dovata`, which reads the model `jade.toml`'s `[model]` names, or else the model the process added first, checks its plan describes a model the kernels can run, and turns it into an `InferPlan`: where each region is, one record per op that launches a kernel, the step's inputs, the logits, the stop tokens and the tokenizer's tables; a model in VRAM on an NVIDIA GPU is `Gpu::Nvidia`, and one with no VRAM `Gpu::Apple`.
- `plan/tests.rs`: the plan reader's tests.
- `grammar.rs`: `tables`, which turns the program's grammars, byte DFAs from [`../gbnf/`](../gbnf/README.md), into token tables for one model: the DFAs joined with one dead state, and for each state a mask of the tokens whose bytes the DFA can read from it, `n_vocab` bits, kept once however many states share it. An accepting state also allows the plan's stops. The next state is found by walking a token's bytes, so there is no table of edges.
- `grammar/tests.rs`: the token tables' tests, with tokens that cross a rule's end and characters split across tokens.
- `scripted.rs`: the plan of the scripted model a build with `JADE_SCRIPTED_MODEL` set uses instead of dovata's: byte tokens, ChatML's turns, and a step that reads its reply off a replies file.
- `kernels.metal`: the Metal kernels, one per op but for Mamba-2's and the activations' that only NVIDIA runs so far, and `k_pick`, the token pick under a grammar state's mask, which `src/codegen/infer/metal.rs` puts in the program as source.
- `saved.rs`: `model_key`, which a program's saved prompts are kept under, from the model's files, its KV cache's shape and jade's version, and `FOLDER_ENV`, where `jade run` says they go.
- `vocabulary.rs`: a model's vocabulary as finished tables, which the program carries and the prelude's tokenizer runs on: the token each byte starts as, a hash table from a pair of ids to its merge, and every token's bytes.
- `unicode.rs`: the letter, case, mark, number and white space ranges the tokenizer's splitter asks about through `__infer.char_class`.
- `tests.rs`: compares a program's tokens and greedy reply with llama.cpp's on the same GGUF file; skips, saying why, without a supported GPU, a dovata process holding one model, or llama.cpp.

## Build and test

```sh
cargo test infer::        # the plan reader always; the model checks when dovata and llama.cpp are there
./compiler/src/scripts/golden.sh   # prompt examples on the scripted model
```

## Who uses it

- `src/build/mod.rs`: runs `rewrite::inject_routed` and `rewrite::route` after imports are merged, and reads the plan with `plan::from_dovata`, or `scripted::plan` when `scripted::enabled`.
- `src/builtins/mod.rs`: registers `INFER_PKG`.
- `src/mir/`: carries the `InferPlan` in the program, and `rewrite::is_prelude_id` to tell the prelude's module from the program's.
- `src/codegen/`: writes the plan into the program, and includes `kernels.metal` and `unicode.rs`'s tables.
- `compiler/src/scripts/golden.sh` and `memcheck.sh`: build prompt examples with `JADE_SCRIPTED_MODEL`.
