# `compiler/fuzz/`: no input may crash `jade check`

## What this is

A fuzz harness for the front half of the compiler, everything `jade check` runs: the lexer, the parser, the per-file pass, the import walk, the checker, and MIR lowering. The rule it holds the compiler to is simple. Any input may be rejected, but none may panic, overflow the stack, run out of memory, or hang. A panic is a backtrace where the programmer should have had a message with a line and column, and an editor that checks on every keystroke sees every half-typed file there is.

There are two halves, because they answer different questions.

- *`fuzz_targets/check.rs`* is a cargo-fuzz target. libFuzzer mutates inputs, guided by which branches of the compiler they reach, for as long as it is given. It finds the crashes nobody thought to write a test for. It needs a nightly toolchain, so it is its own workspace and `cargo build` and `cargo test` at the repo root never see it.
- *`compiler/src/cli/check_fuzz.rs`* is part of `cargo test`, on stable. It mutates every example in `examples/` a fixed set of ways (cut off part way, a token dropped, doubled or replaced, a bit flipped, a line from another file spliced in), builds input nested far past the parser's depth limit, and runs every file in `regressions/`. The inputs are the same every run, it takes a few seconds, and any panic fails the suite with the input that caused it.

Both call `jade::cli::check::check_detached`, which runs the stages `jade check` runs on a string, for a file alone in an empty scratch directory. So an input never reaches a project, a dependency, the network or dovata: a program that uses a package or a prompt fails the way it would outside any project, which is the point.

## Running it

From this directory, with LLVM 18 located as for any build:

```
rustup toolchain install nightly
cargo install cargo-fuzz
mkdir -p corpus/check
find ../../examples -name '*.jde' | while IFS= read -r f; do cp "$f" "corpus/check/$(echo "${f#../../}" | tr / _)"; done
cargo +nightly fuzz run -s none check corpus/check -- -dict=jade.dict -timeout=5 -rss_limit_mb=2048
```

`-s none` turns off AddressSanitizer. The compiler is safe Rust, so the sanitizer finds nothing a panic would not, and it costs most of the speed. `-fork=N -ignore_crashes=1 -ignore_ooms=1 -ignore_timeouts=1` runs N processes and keeps going past each crash, collecting them under `artifacts/check/`. `jade.dict` holds the lexer's keywords and operators, so mutations splice in whole tokens instead of rediscovering them a byte at a time. `corpus/` and `artifacts/` are not committed; the examples are the seeds.

## When it finds a crash

Reproduce it with `cargo +nightly fuzz run -s none check artifacts/check/<file>`, or with `jade check` on the file. Make it small, by hand or with `cargo +nightly fuzz tmin -s none check artifacts/check/<file>`. Then fix the compiler so the input gets an ordinary error in the house style, a `JadeError` with its span where there is one. Wrapping a stage in `catch_unwind` is not a fix, and neither is a check that only the fuzzer's input would hit.

Last, add the small input to `regressions/` with a name that says what it is. `cargo test` runs every file there, so a fixed crash stays fixed.

## What it has found

- `use main` in `main.jde`, or `use gate` in `gate.jde` outside the project whose Rust package is named `gate`: an import of the file being built, which has no namespace id, panicked indexing the map of them in `mir/imports.rs`. It is now the circular import error. (`self_import*.jde`)
- `??????????????????????p`: each `?` copied the prompt it dereferences into the `__infer.kit` call beside it, so every nested `?` doubled the tree, and twenty of them ran the checker out of memory. The copy now hollows out the dereferences inside it. (`nested_deref_blowup.jde`)
