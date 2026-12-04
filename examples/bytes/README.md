# `examples/bytes/`

## Purpose

The fixtures for `std::bytes` and for writing an octet with `b[i] = v`, each built and run against its `.expected` output. `buffer.jde` writes through both a module-level binding and a function parameter, because MIR's `Op::BytesSet` reaches a `Place::Global` and a `Place::Local` by different paths. Blobs written to files and tainted blobs have their fixtures in `fs/bytes_roundtrip/` and `trust/`.

## Dependencies

- `jade`: checks, builds and runs the fixtures.
- `compiler/src/codegen/support/bytes.rs`: the support code under test, which raises the refusals the fixtures catch.

## Files

- `construct/construct.jde`, `construct.expected`: `bytes.zeros`, `bytes.from_ints` and `bytes.concat`, with every failure each can raise.
- `buffer/buffer.jde`, `buffer.expected`: writing an octet, and the reference semantics that come with it.
- `construct_types_error.jde`, `construct_types_error.stderr`: refuses `bytes.from_ints` on an array of mixed kinds or of strings.
- `write_non_int_error.jde`, `write_non_int_error.stderr`: refuses writing a string into a blob.

## Build and test

```sh
./target/debug/jade run examples/bytes/buffer/buffer.jde
./compiler/src/scripts/golden.sh   # each example's output matches its .expected file
./compiler/src/scripts/errors.sh   # each rejected program keeps its recorded error
```

## Who uses it

- `compiler/src/scripts/golden.sh` and `errors.sh`: hold each fixture to its `.expected` or `.stderr`.
- CI and `cargo test`: check, format-check and fuzz every fixture, as [`examples/README.md`](../README.md) lists.
