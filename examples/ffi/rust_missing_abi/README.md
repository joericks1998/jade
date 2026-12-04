# `examples/ffi/rust_missing_abi/`

## Purpose

A project whose `jade.toml` names a dependency with no `abi`. A dependency is Jade source or a Rust crate, and neither is a sensible default, so checking `missing_abi_error.jde` must stop with a message naming the two spellings.

## Dependencies

- `jade`: checks the program and reads the manifest.

## Files

- `jade.toml`: names the dependency `geo` with a path and no `abi`.
- `missing_abi_error.jde`, `missing_abi_error.stderr`: must fail with the recorded message.

## Build and test

```sh
./target/debug/jade check examples/ffi/rust_missing_abi/missing_abi_error.jde   # must fail
./compiler/src/scripts/errors.sh   # each rejected program keeps its recorded error
```

## Who uses it

- `compiler/src/scripts/errors.sh`: holds the fixture to its `.stderr`.
- CI and `cargo test`: check every fixture, as [`examples/README.md`](../../README.md) lists.
