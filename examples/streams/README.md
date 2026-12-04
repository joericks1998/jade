# `examples/streams/`

## Purpose

The fixtures for streams: a `pipe fn` whose body contains a `yield` returns a stream, a buffer the body fills as it runs to the end and the caller reads. A stream is a buffer, not a one-shot channel, so reading one twice gives the same values twice, `len` and indexing work, and it prints like an array. Piping a generator instead of calling it, where each value goes through the stages as it is yielded, is covered in `pipe/per_piece/`.

## Dependencies

- `jade`: checks, builds and runs the fixtures.

## Files

- `yield_basic/yield_basic.jde`, `yield_basic.expected`: a generator, `len`, indexing, iterating twice, printing, an early bare `return`, and a generator calling another.
- `raise_midstream/raise_midstream.jde`, `raise_midstream.expected`: a generator that raises, and the caller's next `yield` landing in its own buffer, not the abandoned one.
- `yield_mixed_error.jde`, `yield_mixed_error.stderr`: refuses yields of different kinds, since a stream holds one kind of value.
- `yield_toplevel_error.jde`, `yield_toplevel_error.stderr`: refuses `yield` outside any function.

## Build and test

```sh
./target/debug/jade run examples/streams/yield_basic/yield_basic.jde
./target/debug/jade check examples/streams/yield_toplevel_error.jde   # must fail
./compiler/src/scripts/golden.sh   # each example's output matches its .expected file
./compiler/src/scripts/errors.sh   # each rejected program keeps its recorded error
```

## Who uses it

- `compiler/src/scripts/golden.sh` and `errors.sh`: hold each fixture to its `.expected` or `.stderr`.
- CI and `cargo test`: check, format-check and fuzz every fixture, as [`examples/README.md`](../README.md) lists.
