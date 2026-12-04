# `jade-rs/`

## Purpose

jade-rs is the crate a Rust library depends on to be called from a Jade program: it re-exports `#[jade::export]` from [`macros/`](macros/README.md) and holds everything the code that attribute writes calls at run time, and a package depends on this crate alone, by git at a compiler tag. Each exported function gets an `extern "C"` wrapper named `__jade_<crate>_<function>` that runs inside `catch_unwind` and turns an `Err` or a panic into an error the Jade program raises, plus a `__free` companion that drops the result with Rust's allocator. Each export also puts a description of its signature in the built library's `.jade_meta` section, `__DATA,__jade_meta` on macOS, which the compiler's `compiler/src/rustpkg/` reads instead of parsing Rust source.

## Dependencies

- `jade-rs-macros`, in `macros/`: the `#[jade::export]` attribute.
- Rust 1.82 or later in the package that uses it: the generated code writes `#[unsafe(no_mangle)]`.

## Files

- `src/lib.rs`: re-exports the macro, documents the crate, and gathers what generated code calls under `__private`, which is not an API.
- `src/c.rs`: `CVec<T>`, a pointer, length and capacity for a string, bytes or array, and `COpt<T>`, a flag and a value for an optional; the compiler's generated code builds and reads the same structs.
- `src/convert.rs`: the traits `Type`, `Lift`, `Lower`, `Return`, `Elem` and `Borrowed`, and their impls for every Rust type that may cross, from `i64` and `&str` to `Vec<T>`, `Option<T>` and `Result<T, E>`.
- `src/meta.rs`: `Meta`, which builds a signature's description at compile time with `const fn`s, and `FORMAT`, the record format; a change to a C form or a type's spelling bumps it together with `FORMAT` in `compiler/src/rustpkg/meta.rs`.
- `src/call.rs`: `call`, which every wrapper runs inside, `free`, which every companion runs, `lift`, and the panic hook that stays quiet for a caught panic.
- `src/tests.rs`: exports functions with the real macro and calls their wrappers the way a Jade program does.
- `Cargo.toml`: the `jade-rs` package, whose library is named `jade` so a plain dependency gives `#[jade::export]` with no rename.
- `rustfmt.toml`: the formatting settings for `cargo fmt -p jade-rs`.
- [`macros/`](macros/README.md): `jade-rs-macros`, the proc macro.

## Build and test

```sh
cargo test -p jade-rs -p jade-rs-macros
cargo clippy -p jade-rs -p jade-rs-macros --all-targets
cargo fmt -p jade -p jade-rs -p jade-rs-macros --check
```

## Who uses it

- Every Rust package a Jade program depends on: `examples/ffi/rust_values/values/`, `examples/ffi/rust_zlib/zlib/`, `examples/ffi/rust_build_failure/badpkg/` and `compiler/src/scripts/ffi-gate/` depend on it by path.
- `compiler/src/rustpkg/`: reads the description records it produces; the compiler never links the crate.
- `compiler/src/codegen/rustpkg.rs`: generates the calls to the wrappers and their `__free` companions.
- The `build` job in `.github/workflows/ci.yml`: tests, lints and format-checks it.
