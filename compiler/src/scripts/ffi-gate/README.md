# `compiler/src/scripts/ffi-gate/`

## Purpose

ffi-gate is the Rust package and the two Jade programs `../ffi-gate.sh` builds to run code nobody here wrote through the whole Rust package path: cargo fetching a crate graph from crates.io, `#[jade::export]` bridging it, and LLD linking a staticlib that imports a system library. The script writes a project in a scratch directory whose `jade.toml` names this folder as a Rust dependency, so neither `cargo build` nor the examples check builds anything here.

## Dependencies

- [`jade-rs`](../../../../jade-rs/README.md), by path: `#[jade::export]`.
- `regex`, from crates.io: a large, ordinary crate.
- `libz-sys`: with its default features it links the machine's own zlib, which on Linux means the zlib development package, found with pkg-config.
- cargo, and the network for the first fetch.

## Files

- `Cargo.toml`: the package `gate` and its dependencies.
- `src/lib.rs`: the exports, `find_all`, `is_match` and `replace_all` over `regex`, `deflate`, `inflate` and `zlib_version` over the system zlib, and `echo` and `words`, which the long run calls to show that what Rust returns is freed.
- `gate.jde`: calls each function once, including a pattern `regex` refuses and data zlib refuses, each caught as a raise.
- `gate.expected`: what `gate.jde` prints, which the gate compares.
- `loop.jde`: calls `echo` and `words` `JADE_FFI_LOOP_ITERS` times, 100,000 by default, compares every answer, and prints the count and how many were wrong.

## Build and test

```sh
./compiler/src/scripts/ffi-gate.sh                    # or pass a path to a jade binary
```

## Who uses it

- `../ffi-gate.sh`: builds the package and both programs, which the build job in `.github/workflows/ci.yml` runs.
