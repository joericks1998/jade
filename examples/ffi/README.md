# `examples/ffi/`

## Purpose

The fixtures for what crosses between a Jade program and native code, which since 2.0.5 is a Rust package: a crate that marks functions and structs with `#[jade::export]`, named in `jade.toml` with `abi = "rust"`, and built by cargo into the program, with a C library reached through a Rust crate that wraps it. Each Rust fixture is a project of its own, with a `jade.toml`, because only a project has dependencies. Checking or building one builds its package with cargo, since the checker reads the signatures from the built library, in a crate kept under `~/.jade/rust/`.

## Dependencies

- `jade`: checks, builds and runs the fixtures.
- cargo and a Rust toolchain of 1.82 or later: build each package; the first build fetches crates from crates.io.
- [`jade-rs`](../../jade-rs/README.md): each crate here names it by path.
- `compiler/src/rustpkg/` and `compiler/src/codegen/rustpkg.rs`: the build and the calls under test.

## Files

- `char_across/char_across.jde`, `char_across.expected`: converts between `char` and its code point; it uses no package.
- [`rust_values/`](rust_values/README.md): calls one Rust function for each kind of value that crosses, and pins what the checker refuses.
- [`rust_zlib/`](rust_zlib/README.md): reaches zlib, a C library, through a Rust crate that wraps it.
- [`rust_build_failure/`](rust_build_failure/README.md): a package that does not compile, and the rustc message `jade check` reports.
- [`rust_removed_abi/`](rust_removed_abi/README.md): refuses a dependency with `abi = "c"`, removed in 2.0.5.
- [`rust_missing_abi/`](rust_missing_abi/README.md): refuses a dependency with no `abi`.

## Build and test

```sh
./target/debug/jade run examples/ffi/rust_values/rust_values.jde
./compiler/src/scripts/golden.sh   # each example's output matches its .expected file
./compiler/src/scripts/errors.sh   # each rejected program keeps its recorded error
```

## Who uses it

- `compiler/src/scripts/golden.sh` and `errors.sh`: hold each fixture to its `.expected` or `.stderr`.
- `compiler/src/rustpkg/tests.rs`: builds `rust_values/`'s package for real.
- CI and `cargo test`: check, format-check and fuzz every fixture, as [`examples/README.md`](../README.md) lists.
