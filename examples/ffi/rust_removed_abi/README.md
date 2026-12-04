# `examples/ffi/rust_removed_abi/`

## Purpose

A project whose `jade.toml` names a dependency with `abi = "c"`, the direct C binding 2.0.5 removed, which an upgrade from 2.0.4 meets first. Checking `c_abi_error.jde` must stop on the manifest's own line, from `project::Abi`'s deserializer, naming the replacement: a Rust crate that wraps the library, with `abi = "rust"`.

## Dependencies

- `jade`: checks the program and reads the manifest.

## Files

- `jade.toml`: names `zlib` with `abi = "c"`.
- `c_abi_error.jde`, `c_abi_error.stderr`: must fail with the recorded message.

## Build and test

```sh
./target/debug/jade check examples/ffi/rust_removed_abi/c_abi_error.jde   # must fail
./compiler/src/scripts/errors.sh   # each rejected program keeps its recorded error
```

## Who uses it

- `compiler/src/scripts/errors.sh`: holds the fixture to its `.stderr`.
- CI and `cargo test`: check every fixture, as [`examples/README.md`](../../README.md) lists.
