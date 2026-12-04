# `examples/dicts/`

## Purpose

The fixtures for dicts, which map string keys to one kind of value settled when the program is checked: building and reading one, what a dot means on one, a dict of dicts read repeatedly, and JSON text read with `toDict(text)` and written with `toString(d)`. A `toDict` dict's value type comes from how the program uses it, and is `str` when nothing says otherwise, as part 2 of `design/v2-simplify.md` decided.

## Dependencies

- `jade`: checks, builds and runs the fixtures.
- `compiler/src/typechecker/infer/builtins.rs`: decides what a `toDict` dict holds.
- `compiler/src/codegen/support/todict.rs` and `format.rs`: read JSON text into a dict and write it out.

## Files

- `basic/basic.jde`, `basic.expected`: building a dict, reading and writing keys, `len`, and a few of its methods.
- `dot_access/dot_access.jde`, `dot_access.expected`: a class field read with a dot and by name in brackets.
- `dot_access_error.jde`, `dot_access_error.stderr`: refuses a dot on a dict, naming brackets.
- `nested_get/nested_get.jde`, `nested_get.expected`: reads a module-level dict of dicts through `.get()`, which double-freed the inner dict before v1.1.34.
- `to_dict/to_dict.jde`, `to_dict.expected`: `toDict`'s rules, from a dict of strings to `toInt` at the use, `null`, nested objects, a value that does not fit, malformed text with its line and column, a repeated key, and `toString` quoting and escaping strings.
- `malformed/malformed.jde`, `malformed.expected`: good text, then bad, then good again, and a top-level array refused.
- `json_removed_error.jde`, `json_removed_error.stderr`: refuses `use std::json`, naming `toDict` and `toString`.
- `to_dict_type_error.jde`, `to_dict_type_error.stderr`: refuses `toDict(5)`, since `toDict` reads a str.

## Build and test

```sh
./target/debug/jade run examples/dicts/to_dict/to_dict.jde
./compiler/src/scripts/golden.sh   # each example's output matches its .expected file
./compiler/src/scripts/errors.sh   # each rejected program keeps its recorded error
```

## Who uses it

- `compiler/src/scripts/golden.sh` and `errors.sh`: hold each fixture to its `.expected` or `.stderr`.
- `bench/compare.py`: times `jade build` on `to_dict/to_dict.jde`.
- CI and `cargo test`: check, format-check and fuzz every fixture, as [`examples/README.md`](../README.md) lists.
