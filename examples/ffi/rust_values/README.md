# `examples/ffi/rust_values/`

## Purpose

A project whose `rust_values.jde` calls the Rust package in [`values/`](values/README.md), one function for each kind of value that crosses between Rust and Jade, and prints what comes back, so every C form the compiler builds and reads is exercised at least once. It pins decisions 4 and 9 of `design/v2-rust-packages.md`, the types that cross and how errors and panics raise, and its `_error.jde` fixtures pin what the checker refuses in a call to a package.

## Dependencies

- `jade`, cargo and a Rust toolchain: check, build and run the program and its package.
- [`values/`](values/README.md): the package it calls.

## Files

- `jade.toml`: names `values/` as a dependency with `abi = "rust"`.
- `rust_values.jde`, `rust_values.expected`: the calls and their output.
- `unknown_function_error.jde`, `unknown_function_error.stderr`: a name the package does not export, with the closest one suggested.
- `argument_type_error.jde`, `argument_type_error.stderr`: an argument of the wrong type.
- `arity_error.jde`, `arity_error.stderr`: the wrong number of arguments.
- `struct_field_error.jde`, `struct_field_error.stderr`: a struct literal missing a field.
- `sized_argument_error.jde`, `sized_argument_error.stderr`: a literal too large for a sized parameter.
- [`values/`](values/README.md): the Rust crate.

## Build and test

```sh
./target/debug/jade run examples/ffi/rust_values/rust_values.jde
./compiler/src/scripts/golden.sh   # each example's output matches its .expected file
./compiler/src/scripts/errors.sh   # each rejected program keeps its recorded error
```

## Who uses it

- `compiler/src/scripts/golden.sh` and `errors.sh`: hold each fixture to its `.expected` or `.stderr`.
- `compiler/src/rustpkg/tests.rs`: builds this project's package for real.
- CI and `cargo test`: check, format-check and fuzz every fixture, as [`examples/README.md`](../../README.md) lists.
