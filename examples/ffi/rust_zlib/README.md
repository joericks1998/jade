# `examples/ffi/rust_zlib/`

## Purpose

A project whose `rust_zlib.jde` compresses, decompresses and checksums bytes with zlib, a C library, through the Rust crate in [`zlib/`](zlib/README.md), and catches two zlib errors as raises. It is the shape that replaced binding a C library directly: a `-sys` crate builds the library and declares its functions, and a few lines of safe Rust export what Jade needs. The crate's name, `zlib-jade`, holds a `-` a program cannot write, so `jade.toml` names the dependency `zlib` and gives the crate's name as `package`, which exercises the rename.

## Dependencies

- `jade`, cargo and a Rust toolchain: check, build and run the program and its package.
- [`zlib/`](zlib/README.md): the package it calls.

## Files

- `jade.toml`: names `zlib/` as a dependency with `abi = "rust"` and `package = "zlib-jade"`.
- `rust_zlib.jde`, `rust_zlib.expected`: the calls and their output.
- [`zlib/`](zlib/README.md): the Rust crate that wraps zlib.

## Build and test

```sh
./target/debug/jade run examples/ffi/rust_zlib/rust_zlib.jde
./compiler/src/scripts/golden.sh   # each example's output matches its .expected file
```

## Who uses it

- `compiler/src/scripts/golden.sh`: holds the fixture to `rust_zlib.expected`.
- CI and `cargo test`: check, format-check and fuzz every fixture, as [`examples/README.md`](../../README.md) lists.
