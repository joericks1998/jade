# `src/infer/`: compiling a prompt into a program that runs a model

## What this subtree is

This is how `?p` works in Jade 2.0. A program that dereferences a prompt runs a language model on the GPU, over memory the dovata process holds, with no runtime library and no model server in between:

```jade
set_max_tokens(16)
prompt p = "The capital of France is"
print(?p)                   //  Paris. The capital of France is also the capital of …
```

Building that program calls dovata's library, which the compiler links, for the model's *plan*: where every tensor sits, which ggml ops make one forward step, and how the model tokenizes text. The same call gives dovata's record of where each region of the model's memory is: a window of the model file, or a named shared memory object the dovata process made, or on an NVIDIA GPU, VRAM dovata shares by IPC handle. The compiler writes GPU kernels for those ops, a table of them, and each region's name or handle into the program. Running it opens each region, loads the kernels, and runs each step: as one Metal command buffer on a Mac, and as CUDA launches, or a CUDA graph for a step of one token, on NVIDIA. No message goes to dovata at build time or at run time.

```sh
dovata start
dovata add https://huggingface.co/unsloth/Qwen3-0.6B-GGUF --quant Q4_K_M
jade run app.jde
```

It runs on Apple Silicon Macs, and on NVIDIA GPUs under x86-64 Linux, where the kernels are PTX from LLVM's NVPTX backend, optimized with LLVM's `default<O3>` pipeline; [`src/codegen/infer/nvidia/`](../codegen/infer/nvidia/README.md) says how. On an RTX 3090, Qwen3 0.6B at Q4_K_M makes a token in about 3.2 milliseconds. The Metal kernels are simple on purpose. The three that read a whole row for each output, matrix multiplication, RMS norm and attention, give each output one SIMD group of 32 threads; every other op runs one thread per value. Reading a prompt multiplies matrices on the GPU's matrix hardware instead. On an M4 with 24 GB, Qwen3 0.6B makes a token in 15 to 21 milliseconds, where llama.cpp takes about 6 on the same machine, and reads a 93-token prompt in about 0.1 seconds, where llama.cpp takes 0.04.

## How a prompt becomes a reply

*Before checking*, `rewrite.rs` adds `prelude.jde` to the merged program, in a namespace of its own like any imported module, and turns each dereference into a call into it: `?p` becomes `reply(__infer.text(p))`, and `toInt(?p)` becomes `reply_int(…)`. A converter called around a dereference folds into it this way; a type function such as `int` does not, so `int(?p)` is a check, which the checker refuses. The source of a pipe, `?p |> f`, becomes `reply_pieces(…)`, a generator, so the pipe calls `f` on each piece of the reply as the model writes it; see `design/v2-pipes.md`. The checker then checks the prelude's functions at the types they are called with, and MIR lowers them like any others. A prompt is its text from here on.

*The prelude* is Jade. It tokenizes text with byte-level BPE, the kind Qwen, Llama 3 and GPT-2 use: it splits the text into words by the model's pre-tokenizer pattern, writes each word's bytes in the byte alphabet, merges pairs by rank, and looks the pieces up. Added tokens such as `<|im_start|>` are matched first. Decoding maps pieces back to bytes. `reply` collects a whole reply and decodes it once; `reply_pieces` decodes each token as it comes and yields the text it finishes, holding back the bytes of a character split across tokens. Its tables come from the plan through `__infer.data`, built once when the program starts, so a task that dereferences a prompt only reads them, and the task check accepts it. The typed forms read the first number, the first yes or no, or the first char out of the reply.

*The code half*, [`src/codegen/infer/`](../codegen/infer/README.md), answers what the prelude asks of `__infer`: the tables, the Unicode classes the splitter needs, opening the model's memory by the names or handles dovata gave at build time, setting up Metal or CUDA, and `next`, which gives one token per call: it runs the tokens the model has not seen yet through as many steps as they take, then picks the likeliest token, greedily, or answers -1 at a stop token or a full context. The prelude calls it until then or `max_tokens()`. The model's memory holds one conversation at a time and the lock is not held between tokens, since a pipe runs the program's own code there, so a conversation that another prompt displaced reads its tokens back in at its next call.

## Why it is built this way

*Inference is compiled, not served.* The kernels and the op table are part of the program, and the model's memory is mapped into it, so a step crosses no process boundary. dovata holds the memory, and names each shared memory object with the plan's table hash, so a program compiled against one plan finds no memory to map under another rather than running on memory planned another way.

*dovata is a library call, not a protocol.* Up to 2.0.2 the compiler asked dovata's socket for the plan as several MiB of JSON and walked it by string keys, and every program connected to the socket, took file descriptors and parsed a JSON reply. Now the compiler calls `dovata::host::connect`, `models`, `model` and `plan` and gets Rust values, and the program opens files and shared memory by name. A model file is checked against the size and modification time dovata recorded when it loaded it, since a file changed in place changes the bytes under every mapping.

*The tokenizer is Jade source.* The program has no runtime to link a tokenizer from, and writing byte-level BPE in Jade is short and checked like any program. What Jade cannot say is which Unicode class a char is in, so that one question is the backend's, answered from `unicode.rs`'s tables.

*A step may run fewer tokens than the plan's step size.* dovata plans a step of `n_tokens`, 512 by default, and every short-lived tensor is placed for that many. Each tensor that grows with the step keeps its tokens outermost in memory, so its first rows are that tensor for fewer tokens. The op table marks which dimension of each tensor counts tokens, and each step puts the real count there. Decoding one token at a time then costs one token's work, not 512's.

*Attention reads only the cells that hold tokens.* The KV cache has `n_ctx` cells, 4096 by default, and the mask hides every cell a token may not see. Each step tells the kernels how many cells hold tokens once it writes its own, its first position plus its token count, and attention stops there. Without that, every token read the whole cache and cost more than the one before.

*32 threads share each row.* A matrix multiplication's output is a dot product over a row of up to a few thousand weights, and one thread reading it alone leaves the GPU idle while it waits on memory. Each output of `mul_mat`, `rms_norm` and `flash_attn_ext` gets one SIMD group instead: its threads split the row, and `simd_sum` adds their parts. Word 74 of an op record says how many threads share each output, and the step launches that many.

*A prompt is read as tiles.* A step of many tokens multiplies every row of weights by every token, and with a SIMD group per output each weight is decoded again for every token and multiplied one number at a time; that was nearly all of the 1.1 seconds a 93-token prompt took. When a `mul_mat` runs over more than one token, the step launches `k_mul_mm` in its place: each threadgroup decodes a tile of 32 rows of weights into threadgroup memory once, copies 32 tokens beside them, and multiplies the two as 8 by 8 matrices with `simdgroup_multiply_accumulate`. A step of one token keeps the SIMD group per output, which reads the weights once anyway.

*Each chunk's values are read once.* The inner loops work on 32 values at a time, and they read the token side's 32 values into registers first, with one check of their type and layout, rather than checking the type and working out a 64-bit address for each value. Attention finds its head's cache and its token's mask row once, and steps one stride per cell. Loops of a fixed length are marked `#pragma unroll`. Together these took about a third off both a reply and a prompt. The two add up a sum in different orders, so a token's values can differ in their last bits between the two, as they do in llama.cpp.

*A conversation that outgrows the KV cache stops at once.* The cache holds as many tokens as dovata planned for, the model's trained length or as fits. When a prompt and its reply need more, `__infer.next` returns -2 before running anything, and the prelude raises `dovata::kv`'s `kv.FULL`: the handler the program installed decides, and with none the dereference raises `ContextFull`. A handler that slides the window has the dropped tokens taken out of the conversation and the cache emptied, so the rest is read again from the start. A step fills the attention mask only for the cells in use, as attention reads only those. `src/dovata/README.md` has the rest.

*A prompt reads only what the cache does not hold.* The step keeps the ids its cache holds, and a dereference whose prompt starts with them reads only the rest, so a chat's next turn reads only the new turn. The rewrite also works out the text every prompt of the program starts with, from string literals, the literal start of an f-string and the left side of a `+`, and writes it into the prelude as `pinned_text`; the program reads it into the cache when it sets the model up and pins it, so `kv.slide` never drops it and `kv.clear` keeps it.

*One lock covers the model.* The KV cache holds one conversation at a time, so two tasks dereferencing prompts take turns.

*A mixture of experts reads only the experts a token picks.* A MoE model such as Qwen3-30B-A3B replaces each block's FFN with a router and many small expert FFNs, and each token runs only its top few. The router is ordinary ops: a `mul_mat` for the scores, `soft_max`, an `argsort` whose first `n_expert_used` columns are the picks, then `get_rows`, `sum_rows`, `clamp` and `div` to weight them. `argsort` gives each value a SIMD group's thread, which counts the values ahead of it: a router's row is a few hundred experts at most. `mul_mat_id` multiplies by the picked experts. In a step of one token, `k_mul_mat_id` gives each output a SIMD group, as `k_mul_mat` does, and reads only the picked experts' rows. In a step of many, `k_mul_mm_id` gives each expert and tile of 32 of its rows a threadgroup, which gathers the tokens that picked that expert, 32 at a time, and multiplies them as `k_mul_mm` multiplies a tile, so an expert's weights are decoded once per 32 of its tokens, and an expert no token picked is never read.

## What each file does

- *`mod.rs`* registers `__infer`, the prelude's own package. It is not documented for programs; its name keeps it out of their way.
- *`scripted.rs`* builds the plan of the scripted model, which a build with `JADE_SCRIPTED_MODEL` set uses instead of asking dovata: byte tokens, ChatML's turns, and a step (`src/codegen/infer/scripted.rs`) that reads its reply off a replies file and leaves logits that pick it. Everything else a dereference does runs as it does on a GPU, so the golden examples that dereference prompts run in CI with no dovata or GPU. It is for tests only.
- *`rewrite.rs`* finds every `?p` and turns it into a call into the prelude, which it adds to the program. It walks the parser's tree as the per-file pass left it, a class field's default included, since a copy-with literal can lower one. A dereference into a class or through a grammar is left for MIR to name as not compiled yet, and a `RawPipe`, which the per-file pass never leaves behind, is reported as an internal error.
- *`prelude.jde`* is the tokenizer, the decoder and the functions dereferences become.
- *`plan.rs`* asks dovata's library for the model a program runs, the one `jade.toml`'s `[model]` names or the one model the process holds, and reads its record and plan. A model dovata holds in VRAM on an NVIDIA GPU, which it names by IPC handle since dovata 3.2.3, is read as `Gpu::Nvidia`, with each region's PCI bus id and handle, and any region in shared memory beside the VRAM holds the weights that did not fit, which the program maps and registers with the driver so the kernels read them over PCIe; a model with no VRAM is `Gpu::Apple`. It checks the plan describes a model the kernels can run and turns it into an `InferPlan`: where each region is, one fixed-size record per op that launches a kernel, the addresses of the inputs each step fills, the logits, the stop tokens and the tokenizer's tables. Views, reshapes and permutes launch nothing, since the plan already placed their tensors. An op, a weight type, an input or a tokenizer it does not know is refused by name.
- *`kernels.metal`* holds the kernels, one per op: `get_rows`, `rms_norm`, `mul`, `add`, `div`, `mul_mat`, `rope`, `cpy`, `set_rows`, `swiglu`, `flash_attn_ext`, and the router's `soft_max`, `argsort`, `sum_rows`, `clamp` and `mul_mat_id`. They read f32, f16, bf16, q8_0, q4_0, q4_K, q5_K and q6_K weights. `mul_mat` decodes 32 weights at a time, reading their scale once, and multiplies them by f32, f16 or bf16 values; `k_mul_mm`, its form for a step of many tokens, multiplies 32 by 32 tiles on the matrix hardware; the other kernels dequantize each value as they read it.
- *`unicode.rs`* holds the letter, number and white space classes the pre-tokenizer splits by.
- *`tests.rs`* compares a program's tokens and its greedy reply with llama.cpp's `llama-tokenize` and `llama-simple` on the same GGUF file. They skip, saying why, without a Mac or an NVIDIA GPU on Linux, a running dovata process holding one model, or llama.cpp installed.

## Who uses it

*Used by:* `build/mod.rs`, which runs the rewrite after imports are merged and reads the plan when a program that runs a model is built; `codegen/infer/`, which writes the plan into the program; and `link/mod.rs`, which on a Mac links such a program against the Objective-C runtime and Metal as well as the C library. On Linux it links the C library alone, and the program opens NVIDIA's driver with `dlopen`.

*Depends on:* dovata's library, a cargo dependency with none of its capabilities turned on, which reads the dovata process's records at build time; and at run time on the memory the dovata process holds, which the program opens by name. The plan carries the tokenizer from dovata 3.2, and the records exist from dovata 3.2.2.

## What it does not do yet

- *Other machines.* AMD GPUs, and Linux without an NVIDIA GPU; a program that dereferences a prompt is refused there.
- *Decoding into a class*, `City(?p)`, and *grammar-constrained* prompts, `g(?p)`. Both stop with an error naming them.
- *Sampling.* Replies are greedy, so the same prompt gives the same reply.
- *A quantized KV cache*, which takes Hadamard rotations as step inputs. Add the model to dovata with an f16 cache, the default.
- *NFC normalization* of the prompt. Text that is already composed, as nearly all is, tokenizes the same either way.
- *More speed.* `k_mul_mm` works in f32 where llama.cpp uses f16 for twice the throughput, and its tiles are small. Attention gives each head and token one SIMD group, however long the cache is, and reads no tiles. Index math is 64-bit.

## Building and testing

```sh
cargo test infer::        # the plan reader always; the model checks when dovata and llama.cpp are there
```
