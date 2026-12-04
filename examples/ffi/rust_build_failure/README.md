# `examples/ffi/rust_build_failure/`

## Purpose

A project whose Rust package, [`badpkg/`](badpkg/README.md), exports a function returning a `HashMap`, which has no Jade form, so the package does not compile. Checking `rust_build_error.jde` builds it, and the check must report rustc's message, which `#[diagnostic::on_unimplemented]` on `jade-rs`'s traits turns into one naming the types that cross, without cargo's progress lines around it.

## Dependencies

- `jade`, cargo and a Rust toolchain: check the program and build its package.
- [`badpkg/`](badpkg/README.md): the package that fails.

## Files

- `jade.toml`: names `badpkg/` as a dependency with `abi = "rust"`.
- `rust_build_error.jde`, `rust_build_error.stderr`: uses the package, and must fail with the recorded message.
- [`badpkg/`](badpkg/README.md): the crate that does not compile.

## Build and test

```sh
./target/debug/jade check examples/ffi/rust_build_failure/rust_build_error.jde   # must fail
./compiler/src/scripts/errors.sh   # each rejected program keeps its recorded error
```

## Who uses it

- `compiler/src/scripts/errors.sh`: holds `rust_build_error.jde` to its `.stderr`.
- CI and `cargo test`: check every fixture, as [`examples/README.md`](../../README.md) lists.
