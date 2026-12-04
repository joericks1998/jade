# `examples/ffi/rust_build_failure/badpkg/`

## Purpose

badpkg is a Rust crate whose one exported function, `counts`, returns `HashMap<String, i64>`, which no Jade type holds, so the crate does not compile, on purpose. It shows the message a user sees when a package exports a type that does not cross.

## Dependencies

- [`jade-rs`](../../../../jade-rs/README.md), by path: `#[jade::export]`, whose trait bounds rustc reports against.

## Files

- `Cargo.toml`: the `badpkg` package and its one dependency.
- `src/lib.rs`: the exported function.

## Who uses it

- `examples/ffi/rust_build_failure/`: its `jade.toml` names the crate, and `rust_build_error.jde` uses it.
