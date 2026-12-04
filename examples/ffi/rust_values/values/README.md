# `examples/ffi/rust_values/values/`

## Purpose

values is a Rust crate that exports, with `#[jade::export]`, one function for each kind of value that crosses to Jade: `i64`, `bool`, `char`, every sized number type, `f32`, `&str` and `String`, a borrowed `&str` result, `&[u8]` and `Vec<u8>`, `&[String]` and `Vec<usize>`, the struct `Point` by reference and by value, `Option`, `Result`, and a function that panics. It is edition 2024 on purpose, since the macro's expansion takes the package's edition and 2024 is the one that requires `#[unsafe(no_mangle)]` and `unsafe(link_section)`.

## Dependencies

- [`jade-rs`](../../../../jade-rs/README.md), by path: `#[jade::export]` and the code it calls.

## Files

- `Cargo.toml`: the `values` package, edition 2024, and its one dependency.
- `src/lib.rs`: the exported struct and functions.

## Who uses it

- `examples/ffi/rust_values/`: its `jade.toml` names the crate, and `rust_values.jde` calls it.
- `compiler/src/rustpkg/tests.rs`: builds it for real.
