# `compiler/src/errors/`

## Purpose

The compiler uses `JadeError` and `Span` to report errors at a source line and column. Diagnostics name the problem and suggest a correction when possible. `InFile` adds the import path and preserves the original location.

## Dependencies

- `serde` serializes source locations for the compiler cache.

## Files

- `mod.rs` exposes the public types, functions and constants through `crate::errors`.
- `errors.rs` defines `Span`, `JadeError`, `FieldOwner`, the compiler's `Result` alias and diagnostic formatting. The CLI and fuzz tests use `COMPILER_STACK_SIZE` to reserve 3 GiB in debug builds and 256 MiB in release builds.
- `tests.rs` checks source locations, diagnostic wording, suggested fixes and nested import paths.

## Build and test

```sh
cargo test -p jade --lib errors::tests::
```

## Who uses it

The frontend, IR, type inferer, import resolver and MIR share the same diagnostic types. The CLI and fuzz targets use the stack size constant.
