# `compiler/fuzz/`

## Purpose

fuzz is the cargo-fuzz harness for everything `jade check` runs: the lexer, the parser, the per-file pass, the import walk, the checker and MIR lowering, where any input may be rejected but none may panic, overflow the stack, run out of memory or hang. Its target calls `jade::cli::check::check_detached`, which checks a string as a file alone in an empty scratch directory, so an input never reaches a project, a dependency, the network or dovata. It needs a nightly toolchain, so it is its own workspace, and the quick stable fuzzer that `cargo test` runs is `compiler/src/cli/check_fuzz.rs` instead.

## Dependencies

- A nightly Rust toolchain and `cargo-fuzz`: build and run the libFuzzer target.
- `libfuzzer-sys`: the `fuzz_target!` entry point.
- [`compiler/`](../README.md), as the `jade` crate: `check_detached` and `COMPILER_STACK_SIZE`, the stack the target's checking thread gets.
- LLVM 18, located as for any build of the compiler.
- `examples/`: every `.jde` file there seeds the corpus.

## Files

- `Cargo.toml`: the `jade-fuzz` package, its own workspace, with the `check` binary.
- `fuzz_targets/check.rs`: the `check` target; it skips input that is not UTF-8 and checks the rest on a thread with the compiler's stack size.
- `jade.dict`: the lexer's keywords and operators, so mutations splice in whole tokens.
- `regressions/`: each crash the fuzzer found, made small; `check_fuzz.rs` checks every file here in `cargo test`.
- `.gitignore`: keeps out `target/`, `corpus/`, `artifacts/`, `coverage/` and `Cargo.lock`.

## Build and test

```sh
cd compiler/fuzz
rustup toolchain install nightly
cargo install cargo-fuzz
mkdir -p corpus/check
find ../../examples -name '*.jde' | while IFS= read -r f; do cp "$f" "corpus/check/$(echo "${f#../../}" | tr / _)"; done
cargo +nightly fuzz run -s none check corpus/check -- -dict=jade.dict -timeout=5 -rss_limit_mb=2048
cargo +nightly fuzz run -s none check artifacts/check/<file>        # reproduce a crash
cargo +nightly fuzz tmin -s none check artifacts/check/<file>       # make it small
```

## Who uses it

- `.github/workflows/ci.yml`: the Fuzz smoke job fuzzes for a minute on each pull request and push to main, and the release tag waits for it.
- `.github/workflows/fuzz-nightly.yml`: fuzzes for half an hour every night from the corpus the last night grew, and uploads any crashing input.
- `compiler/src/cli/check_fuzz.rs`: runs every file in `regressions/` as part of `cargo test`.
