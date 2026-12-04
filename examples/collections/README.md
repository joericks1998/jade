# `examples/collections/`

## Purpose

The fixtures for what arrays and dicts share: how each behaves when a function writes to it, how each prints at its edges, the collection methods and their package spellings, and structures that point back at themselves. Most pin a bug the two engines of v1 disagreed on, named in each fixture's opening comment, and the same code paths still exist in the static backend.

## Dependencies

- `jade`: checks, builds and runs the fixtures.
- `compiler/src/codegen/support/format.rs` and `collections.rs`: the printing and the methods under test.

## Files

- `container_semantics/container_semantics.jde`, `container_semantics.expected`: a dict is a value while an array and a class are references, so a function's write reaches the caller for two of the three.
- `edge_cases/edge_cases.jde`, `edge_cases.expected`: arrays and dicts printed empty, nested and holding strings, which print quoted.
- `join_and_lines/join_and_lines.jde`, `join_and_lines.expected`: `join` and `lines`.
- `method_receivers/method_receivers.jde`, `method_receivers.expected`: a method checks its receiver.
- `method_type_guard/method_type_guard.jde`, `method_type_guard.expected`: methods called through a parameter on each kind of value.
- `method_type_guard_error.jde`, `method_type_guard_error.stderr`: refuses `keys` on a string that arrives through a parameter.
- `two_spellings/two_spellings.jde`, `two_spellings.expected`: every collection function called both ways, `a.map(f)` and `array.map(a, f)`.
- `self_reference/self_reference.jde`, `self_reference.expected`: a cycle through a class field, and nesting written out with `toString`.
- `self_reference_error.jde`, `self_reference_error.stderr`: refuses an array that contains itself.
- `dict_contains_error.jde`, `dict_contains_error.stderr`: refuses `contains` on a dict, naming `has`.
- `int_len_error.jde`, `int_len_error.stderr`: refuses `len` on a number.

## Build and test

```sh
./target/debug/jade run examples/collections/two_spellings/two_spellings.jde
./compiler/src/scripts/golden.sh   # each example's output matches its .expected file
./compiler/src/scripts/errors.sh   # each rejected program keeps its recorded error
```

## Who uses it

- `compiler/src/scripts/golden.sh` and `errors.sh`: hold each fixture to its `.expected` or `.stderr`.
- CI and `cargo test`: check, format-check and fuzz every fixture, as [`examples/README.md`](../README.md) lists.
