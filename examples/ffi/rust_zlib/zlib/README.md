# `examples/ffi/rust_zlib/zlib/`

## Purpose

zlib-jade is a Rust crate that wraps zlib and exports four functions with `#[jade::export]`: `compress`, `decompress`, `crc32` and `version`, with a zlib status other than `Z_OK` returned as an `Err` that a Jade program catches as a raise. It is the pattern for reaching any C library from Jade, with zlib built from source and linked into the crate so the program needs no zlib where it runs; `compiler/src/scripts/ffi-gate/` covers the other case, the system's zlib.

## Dependencies

- [`jade-rs`](../../../../jade-rs/README.md), by path: `#[jade::export]` and the code it calls.
- `libz-sys` 1.1, with the `libc` and `static` features: builds zlib from the source it carries and declares its functions.

## Files

- `Cargo.toml`: the `zlib-jade` package and its dependencies.
- `src/lib.rs`: the four functions, each a safe wrapper around zlib's C calls.

## Who uses it

- `examples/ffi/rust_zlib/`: its `jade.toml` names the crate, and `rust_zlib.jde` calls it.
