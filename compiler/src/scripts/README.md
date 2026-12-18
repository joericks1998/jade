# `compiler/src/scripts/`

## Purpose

scripts holds the gates CI runs over the built `jade` binary, as opposed to the Rust tests `cargo test` runs: between them they check that a program that worked before still works, all the way to a running binary. Each example's output is recorded beside it as `<name>.expected`, and each rejected program's diagnostic as `<name>.stderr`, and these scripts hold the compiler to those files. Nothing here is compiled into the crate.

## Dependencies

- A built `jade` binary: each script takes its path as the first argument, `./target/debug/jade` by default.
- `examples/`: the `.jde` fixtures and their `.expected`, `.expected-exit`, `.replies` and `.stderr` files.
- cargo and the network on the first run: the examples under `examples/ffi/` and the FFI gate build Rust packages; without cargo the FFI gate reports a skip.
- zlib's development package and pkg-config, on Linux: the FFI gate's package links the system zlib.
- `/usr/bin/time -v` or `/usr/bin/time -l`: the FFI gate's memory check, which is skipped with a reason when neither exists.
- compiler-rt's ASan runtime, from `libclang-rt-18-dev` or `JADE_ASAN_RUNTIME`: `memcheck.sh`, Linux only.
- compiler-rt's TSan runtime, from `libclang-rt-18-dev` or `JADE_TSAN_RUNTIME`: `threadcheck.sh`, Linux only.

## Files

- `golden.sh`: builds every example against the scripted model, runs it, and compares its output and exit status with `<name>.expected` and `<name>.expected-exit`; an example with no `.expected` fails.
- `errors.sh`: runs `jade check` on every `*_error.jde` fixture and compares the normalized output with `<name>.stderr`; an accepted fixture, a panic or a missing `.stderr` fails, and `--bless` or `JADE_BLESS=1` rewrites the files.
- `skip-list.sh`: `skip_reason`, the examples `golden.sh`, `memcheck.sh` and `threadcheck.sh` all leave out: those that reach the real network, the `*_error.jde` fixtures, and those using what v2 does not compile yet.
- `memcheck.sh`: builds every example `golden.sh` runs with `JADE_SANITIZE=address` and fails on any AddressSanitizer report, leaks included, apart from the examples its `leak_reason` lists.
- `threadcheck.sh`: builds every example `golden.sh` runs with `JADE_SANITIZE=thread` and fails on any ThreadSanitizer report: a data race, a lock taken in two orders, or a lock used after it was destroyed. Prompt examples run on the scripted model, so the code around a step is checked, and the GPU's own work is not.
- `ffi-gate.sh`: builds and runs a real Rust package, checks every run's exit status, and runs its loop at 200,000 and 600,000 iterations to catch a leak of what Rust returns.
- [`ffi-gate/`](ffi-gate/README.md): the FFI gate's Rust package and Jade programs.

## Build and test

```sh
# From the repo root
cargo build
./compiler/src/scripts/golden.sh                    # uses ./target/debug/jade
./compiler/src/scripts/golden.sh /path/to/jade      # or a specific binary
./compiler/src/scripts/errors.sh                    # or --bless to rewrite the .stderr files
./compiler/src/scripts/ffi-gate.sh
./compiler/src/scripts/memcheck.sh                  # every example
./compiler/src/scripts/memcheck.sh ./target/debug/jade examples/strings/chars/chars.jde
./compiler/src/scripts/threadcheck.sh               # every example, under ThreadSanitizer
```

## Who uses it

- `.github/workflows/ci.yml`: the build job runs `errors.sh`, `golden.sh` and `ffi-gate.sh`, the macOS job runs `errors.sh` and `golden.sh`, the memcheck job runs `memcheck.sh`, and the threadcheck job runs `threadcheck.sh`.
- Contributors: `AGENTS.md` asks for `errors.sh`, `golden.sh` and `ffi-gate.sh` before every pull request.
