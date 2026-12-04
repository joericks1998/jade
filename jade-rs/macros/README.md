# `jade-rs/macros/`

## Purpose

jade-rs-macros is the proc macro behind `#[jade::export]`: it reads the function or struct it is on and writes beside it an `extern "C"` wrapper, a `__free` companion for what the wrapper returns, a `#[repr(C)]` mirror for a struct, and the description record the compiler reads. A proc-macro crate can export nothing but macros, so the traits and functions the expansion calls live in [`jade-rs`](../README.md), which re-exports this macro, and packages never depend on this crate directly. The expansion compiles in the package's edition, so what it writes must compile under every edition from 2015 to 2024.

## Dependencies

- `syn`, with the `full` and `visit-mut` features: parses the item and rewrites its lifetimes.
- `quote` and `proc-macro2`: write the expansion.

## Files

- `src/lib.rs`: the attribute's entry point; reads the crate name from `CARGO_CRATE_NAME` for the symbol names, parses the optional `crate = "name"` argument for a package that renamed `jade-rs`, and hands the item to `func.rs` or `record.rs`. `expand` works on `proc_macro2` tokens so tests can call it.
- `src/func.rs`: expands a function; refuses what no wrapper can call, such as a generic, `async` or `unsafe fn`, a `&mut` argument or a method, naming the fix, then writes the wrapper, the `__free` companion and the record.
- `src/record.rs`: expands a struct into the mirror and its `Type`, `Elem`, `Lift` and `Lower` impls, and holds `emit`, which writes the `#[used]` static that puts a record in the `jade_meta` section.
- `src/types.rs`: spells a type with every lifetime `'static`, to name its C form, and with every named lifetime `'_`, to lift a value whose borrow rustc infers.
- `src/tests.rs`: checks every refusal for the fix it names, and the shape of an expansion.
- `Cargo.toml`: the `jade-rs-macros` proc-macro package.

## Build and test

```sh
cargo test -p jade-rs-macros
cargo clippy -p jade-rs -p jade-rs-macros --all-targets
```

## Who uses it

- `jade-rs`: depends on it at the exact version and re-exports `export`.
- The `build` job in `.github/workflows/ci.yml`: tests, lints and format-checks it.
