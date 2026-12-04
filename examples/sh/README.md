# `examples/sh/`

## Purpose

The fixtures for `std::sh`, which runs commands through `sh -c`, both to completion and as a child process read a line at a time. Every function is a code-execution sink, so the fixtures pin the exact refusal each gives a tainted command and that a command's output is tainted; `trust/sh_sinks/` pins that all three refuse. Since 2.0.8 the package is written in Jade, and `capture.expected` was recorded from the Rust version before the move.

## Dependencies

- `jade`: checks, builds and runs the fixtures.
- `compiler/src/lib/sh.jde` and `compiler/src/codegen/sys/process.rs`: the `std::sh` source and the hooks that start the shell, read its output and check trust, under test.
- A POSIX `sh`: runs every command.

## Files

- `capture/capture.jde`, `capture.expected`: what `exec` trims, output that is not UTF-8, the messages of a failing command and of one a signal stopped, what `run` and `output` give back, a command filling both pipes at once, and each refusal of a tainted command.
- `spawn/spawn.jde`, `spawn.expected`: `sh.spawn`, a child process as a handle whose `?` gives standard output a line at a time, `ProcessFailed` raised after the last line for a nonzero code, and `stop()`.

## Build and test

```sh
./target/debug/jade run examples/sh/capture/capture.jde
./compiler/src/scripts/golden.sh   # each example's output matches its .expected file
```

## Who uses it

- `compiler/src/scripts/golden.sh`: holds each fixture to its `.expected`.
- `bench/compare.py`: times `jade build` on `spawn/spawn.jde`.
- CI and `cargo test`: check, format-check and fuzz every fixture, as [`examples/README.md`](../README.md) lists.
