# `design/`

## Purpose

Each file is the design for one large change to the language, the compiler or dovata, written before the code so the project lead can settle its decisions first; its first lines give its status. Once the work lands, the READMEs of the folders it touched describe the code, and the design stays as the record of why, with the paths it was written with. Nothing here is built, and no code reads these files.

## Files

- `v2-static-values.md`: decided; every value compiled to a plain machine value with a type known at compile time and no runtime library, covering per-call type inference, `nil`, dicts, mixed values, JSON and exceptions.
- `v2-classes.md`: proposed; classes in place of structs and `extend`, methods attached by `fn A::m()`, private members, constructors, types as decorators, and no closures.
- `v2-number-types.md`: built in 2.0.4; the sized number types `byte` to `ulong` and `float32`, a type function and a converter for each, and arithmetic with no implicit widening.
- `v2-pipes.md`: built in 2.0.4; `x |> f` calls `f` once per piece of `x` as it arrives, while `f(x)` waits for all of it.
- `v2-rust-packages.md`: built in 2.0.5; Rust crates built by cargo replace the C foreign function interface, with `#[jade::export]` writing the `extern "C"` layer and a signature description embedded in the library.
- `v2-simplify.md`: built as 2.0.6 to 2.0.9; TIR removed, `toDict` and `toString` in place of `std::json`, the std library written in Jade, and type-independent library code cached in a `.a`.
- `v2-gpu-targets.md`: proposed, partly built; one folder per GPU vendor under `codegen/infer/`, with dovata holding VRAM and handing regions to a program.
- `v2-pipe-fns-and-processes.md`: decided for 2.0.23; the `decorator fn` and `pipe fn` kinds, processes, one `print`, promptkit, and several models in one program.
- `attention-long-prompts.md`: steps 1 to 3 built; where a long prompt's attention spends its time on an RTX 3090, and the steps to lower it.
- `dovata-vram-cache.md`: decided, not built; dovata managing VRAM as a cache over RAM on discrete GPUs, with MoE experts offloaded to RAM by a per-model priority order as the first build.
- `dovata-reserve-at-add.md`: proposed; every byte of a model's memory allocated and pinned by `dovata add`, in VRAM and RAM, with a split asked for only when the model does not fit in VRAM.
- `dovata-shared-pool.md`: proposed; a KV cache of 2 GiB by default that grows when a program asks, one pool with its record in shared memory for every program on a model, and batches across programs.
- `dovata-kv-cache.md`: phases 1 and 2 built; a KV cache that grows with the conversation, overflows from VRAM to RAM, and stops inference at a full cache for the program to decide through `dovata::kv`.
- `dovata-paged-kv.md`: built for 2.0.25; a paged KV cache with one sequence per prompt, freed with the prompt and handed over when the prompt moves.
- `dovata-saved-prompts.md`: built on NVIDIA; long prompts' KV pages and Mamba states saved in a folder beside the program, so its next run does not read them again.
- `dovata-batching.md`: agreed for 2.0.26; steps that run tokens from several concurrent sequences at once, so they read the weights once.
- `grammar-constraints.md`: proposed; a `grammar Name = gbnf.compile("...")` declaration used as `?p |> Name`, predefined grammars in `dovata::grammarkit`, compiled to token tables and applied by a pick kernel on the GPU.
- `weight-layouts.md`: proposed, not built; a table of weight layouts by quantization and access pattern, so every byte a warp fetches is one it uses.
- `nvidia-memory-and-instructions.md`: how the NVIDIA kernels read a model's weights, what each instruction costs on an RTX 3090, and what to change first.

## Who uses it

- Anyone changing the type checker, the code generator, inference or dovata: reads the design first.
- Comments in `compiler/src/codegen/` and `compiler/src/cli/pkg.rs`: cite the designs their code follows, such as `dovata-paged-kv.md` in `codegen/infer/pages.rs`.
