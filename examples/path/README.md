# `examples/path/`

## Purpose

The fixtures for `std::path`, which treats a path as text the way Rust's `std::path::Path` does on Unix. Since 2.0.8 the package is written in Jade, and `components/` was checked against the Rust version it replaced, which printed the same.

## Dependencies

- `jade`: checks, builds and runs the fixtures.
- `compiler/src/lib/path.jde`: the `std::path` source under test.

## Files

- `components/components.jde`, `components.expected`: every function over the edge cases, from an empty path, the root and doubled slashes to `.` and `..` and names that are not ASCII; joins, absolute paths that print nothing machine-dependent, results that keep an outside path's trust, and a `str?` as `env.get` returns one.
- `segment_type_error.jde`, `segment_type_error.stderr`: refuses an int passed to `path.join`, at the call, naming the library function.

## Build and test

```sh
./target/debug/jade run examples/path/components/components.jde
./compiler/src/scripts/golden.sh   # each example's output matches its .expected file
./compiler/src/scripts/errors.sh   # each rejected program keeps its recorded error
```

## Who uses it

- `compiler/src/scripts/golden.sh` and `errors.sh`: hold each fixture to its `.expected` or `.stderr`.
- CI and `cargo test`: check, format-check and fuzz every fixture, as [`examples/README.md`](../README.md) lists.
