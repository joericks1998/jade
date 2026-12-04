# `examples/fs/`

## Purpose

The fixtures for `std::fs`: files read and written as text and as bytes, `exists`, `is_file`, `is_dir` and `size`, listing, making, copying, renaming and removing, the two standard streams, and the trust rules. What a file or standard input holds is tainted unless the call says `trust = true`, a tainted path is refused for reading on the same terms, and entry names are the program's own. Since 2.0.8 the package is written in Jade, and `edges/` and `stdio/` were recorded from the Rust version before the move.

## Dependencies

- `jade`: checks, builds and runs the fixtures.
- `compiler/src/lib/fs.jde` and `compiler/src/codegen/sys/fs.rs`: the `std::fs` source and its C library hooks, under test.
- A POSIX shell: `stdio/` runs itself as a child through the shell to choose its own input.

## Files

- `basic/basic.jde`, `basic.expected`: writes, reads, appends, lists, makes a directory and deletes.
- `bytes_roundtrip/bytes_roundtrip.jde`, `bytes_roundtrip.expected`: bytes a string cannot hold, a NUL and a byte that is not UTF-8, written, read and appended to.
- `metadata/metadata.jde`, `metadata.expected`: `is_file`, `is_dir`, `size`, `copy`, `rename` and `rmdir`, and that each failing call raises catchably.
- `edges/edges.jde`, `edges.expected`: every failure's message word for word, choosing only errors whose text is the same on macOS and Linux, plus `mkdir` making parents, text that is not UTF-8, files larger than one read, and the trust rules.
- `stdio/stdio.jde`, `stdio.expected`: reads standard input and writes standard output byte for byte.

## Build and test

```sh
./target/debug/jade run examples/fs/basic/basic.jde
./compiler/src/scripts/golden.sh   # each example's output matches its .expected file
```

## Who uses it

- `compiler/src/scripts/golden.sh`: holds each fixture to its `.expected`.
- `bench/compare.py`: times `jade build` on `edges/edges.jde`.
- CI and `cargo test`: check, format-check and fuzz every fixture, as [`examples/README.md`](../README.md) lists.
