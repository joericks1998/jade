# `compiler/src/codegen/infer/`

## Purpose

codegen/infer is the code half of inference: it answers each `__infer` operation the prelude, `src/infer/prelude.jde`, calls, by writing the model's tables, its memory mapping, its paged KV cache and its forward step into the program from the plan dovata gave at build time. `mod.rs` picks the GPU's functions from the plan's `gpu`: Metal on Apple Silicon, CUDA on an NVIDIA GPU, or the scripted model tests build with. [`src/infer/`](../../infer/README.md) is the compiler half: the rewrite of each dereference, the prelude and the plan.

## Dependencies

- [`src/infer/`](../../infer/README.md): `infer::plan`, the model's plan, `infer::unicode` for the splitter's classes, and `kernels.metal`, the Metal kernels `metal.rs` includes as source.
- [`../libcache/`](../libcache/README.md): `shared::Slot`, the model's state, which the program's module defines once.
- [`../memory/`](../memory/README.md): string and array layouts, and `STR_OWNS_SEQ`.
- [`../func/`](../func/README.md): `F`, the builder every function here is written in.
- Metal and the Objective-C runtime, at run time on macOS: every Metal call goes through `objc_msgSend`.
- CUDA's driver API, at run time on Linux with an NVIDIA GPU: see [`nvidia/`](nvidia/README.md).

## Files

- `mod.rs`: `infer_op` and `infer_op_on`, which answer each `__infer` operation; the plan, the model's globals, the lock over the model's memory and the GPU, `infer_init_fn`, the input filling and the op table; and `kernels_text` and `nvidia_kernels_object` for `--emit kernels` and the kernels' object.
- `tables.rs`: the tables `src/infer/vocabulary.rs` finished as constants, with `jade.infer.tokens`, which looks a byte, a pair of ids or a token up in them, the added tokens, the Unicode classes its splitter asks about, and `taint`, which marks text as coming from outside the program.
- `map.rs`: `map`, which opens each region of the model's memory by the name dovata's record gave, a part file by its path or a shared memory object with `shm_open`, and maps it.
- `metal.rs`: `setup`, which builds a Metal device, compiles `kernels.metal` and makes a pipeline per kernel and a buffer over each region, and `step`, which encodes one forward step as one command buffer, ending in `k_pick` under the state `next` wrote. `setup` also puts the grammars' masks, with a row after them that allows every token, in shared buffers.
- `module.rs`: the inference module: the prelude, the `dovata` functions a program calls and everything here, built apart from the program so the library cache keeps its object, with `Outside`, which declares what it uses of the program, and `Cx::inference_fn`, through which the program reaches it.
- [`nvidia/`](nvidia/README.md): the NVIDIA GPU: kernels built through LLVM's NVPTX backend, mapping the VRAM dovata hands over, weights read-only, and the step on CUDA.
- `scripted.rs`: the scripted model's step, which reads the reply off the program's replies file instead of running kernels, and with `states=` in that file checks that each step starts from its own sequence's state.
- `next.rs`: `next`, which waits for a reply to end when a prompt has no room, runs the tokens the model has not seen through as many steps as they take, then picks the likeliest token the reply's grammar state allows with `pick`, or answers -1 at a stop token, -2 when the ids are more than the model or the user's `--ctx` allows, and -3 when the machine has no memory for the cells. On a GPU `pick` reads the token `k_pick` picked there; for the scripted model it scans the logits under the state's mask.
- `grammar.rs`: the program's grammars at run time: the token tables `src/infer/grammar.rs` builds, written in as constants, and `__infer.grammars`, which gives a grammar's start state, the state after a token, whether a state accepts, and whether a token ends a reply there.
- `batch.rs`: lets replies running at once share a step; a waiting task with no leader becomes one, gathers the queue, runs one step for all and wakes them.
- `instance.rs`: keeps the program's turn on the model in `instance-0.lock`, from a reply's first step to its last; every change to the shared record is made with that lock held.
- `record.rs`: the record of the KV cache and the rows of state that every program on a model shares, as dovata lays it out: mapping it, marking it as changing while the program holds the turn and listing the pages the change writes into, repairing one a killed program left in the middle of a change, the pid and start time every conversation and row records, and mapping what another program grew the pool by.
- `owners.rs`: the table of which string owns which KV cache sequence, `jade.infer.owners`.
- `pages.rs`: the paged KV cache's pool of pages and table of sequences, on the host.
- `recurrent.rs`: the rows of recurrent state of a model with Mamba layers: which tokens each has read, the one a prompt starts from, the states saved, and the wait for a row when every one has a reply going on. See [`design/recurrent-state.md`](../../../../design/recurrent-state.md).
- `tiers.rs`: where a KV page is, VRAM, RAM or the program's swap file, and moving it to make room. A reply under way keeps its pages, and idle ones are copied to RAM ahead of need. A RAM page is given out only once the machine has memory for it.
- `saved.rs`: prompts saved between runs, for a program whose `jade.toml` sets `save_prompts`: `saved_load`, which fills the pages a prompt claimed from the files in `.jade-cache`, `saved_store`, which writes a prompt's when its reply is over, and the states of a model with Mamba layers saved along the way. See [`design/dovata-saved-prompts.md`](../../../../design/dovata-saved-prompts.md).
- `signals.rs`: the handler that makes a signal whose default ends or stops the program wait for the step under way, installed as the model is set up where nothing else handles the signal, and `infer_step_enter` and `infer_step_leave`, which `instance.rs` calls around each turn's step.
- `slide.rs`: `kv.slide` on pages, which drops whole pages from a sequence's table and turns the keys after it back with the rope kernel.

## Build and test

```sh
cargo test infer::
cargo test nvidia::     # every NVIDIA kernel checked on this machine's GPU, when it has one
```

## Who uses it

- `../func/mod.rs`: lowers each `Op::Infer` in the prelude to `infer_op_on`.
- `../mod.rs`: the C `main` calls `infer_init_fn` in a program that runs a model; `kernels` and `objects` call `kernels_text` and `nvidia_kernels_object`.
