# `dovata/src/refback/`

## Purpose

refback is the test-only reference backend for dovata's planner: it takes a model file and a plan, sets up the plan's memory the way a compiled program does at startup, and checks every tensor against the model file and an f64 reference. It exists because a wrong offset, which the compiler bakes into a program as a constant, gives no error, only a worse answer. It runs on the CPU and on Apple's Metal, refuses CUDA plans, and is never published.

## Dependencies

- `dovata`, with only its `machine` feature: the planner (`memplan`), layouts (`layout`), `load`, the GGUF reader and writer (`gguf`), `target`, and, for the command line, this machine's limits (`machine`).
- `memmap2`: maps each part file once, read-only.
- `objc2`, `objc2-foundation` and `objc2-metal`, behind the `metal` feature and on macOS only: shared and no-copy `MTLBuffer`s and the Metal matvec.

## Files

- `Cargo.toml`: the `refback` package, unpublished, with the `metal` feature.
- `src/lib.rs`: `run`, and the result types `Check`, `Outcome`, `Report` and `StartError`.
- `src/identity.rs`: the identity check: part count, header SHA-256 and size on disk.
- `src/regions.rs`: `Memory`, which maps each part file, sets up each region once, checks each base, and gives bounds-checked access to region bytes; the `unsafe` code for raw pointers is here.
- `src/check.rs`: the alignment, bytes and matvec checks.
- `src/quant.rs`: decoding F32, F16, Q8_0 and Q4_0 as ggml does; the CPU matvec; the f64 reference and its error bound.
- `src/sharing.rs`: the walk over the step's ops, and the byte patterns.
- `src/metal.rs`: behind the `metal` feature, the Metal device, shared and no-copy buffers, and the matvec dispatch.
- `src/matvec.metal`: the four matvec kernels, which read W one byte at a time so any offset is safe; compiled when the GPU is set up.
- `src/fixture.rs`: a tiny two-layer llama GGUF written with dovata's GGUF writer into a temporary directory.
- `src/tests.rs`: tests on true plans and on plans tampered with after planning, on the CPU and, with `metal`, on an Apple target with a 48 KiB buffer limit.
- `src/main.rs`: the dev command line `refback <model.gguf> [--target cpu|apple]`, which plans a model with dovata's built-in layout and `dovata plan`'s default step, prints one line per check, and exits with 1 when a check fails and 2 for a bad command line.

## Build and test

```sh
cargo test -p refback                    # on the CPU
cargo test -p refback --features metal   # on the CPU and Metal, on macOS
cargo clippy -p dovata -p dovata-chat-template -p refback --all-targets

# A real model
cargo run --release -p refback --features metal -- model.gguf --target cpu
cargo run --release -p refback --features metal -- model.gguf --target apple
```

## Who uses it

- `.github/workflows/dovata-ci.yml`: builds and tests it with dovata on every runner, and runs its Metal tests on the macOS runner.
- People changing the planner: the dev command checks a real model's plan.
