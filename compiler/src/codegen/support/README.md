# `compiler/src/codegen/support/`

## Purpose

support is the code codegen writes into each program for what values do, from joining two strings to growing an array, as internal LLVM functions named `jade.*`; it is what v1 called the runtime. A function is generated the first time something asks for it through `Cx::support`, so a program that never splits a string carries no split, and code that depends on a type is generated once per type the program uses. Each file adds methods to `Cx` for one kind of value or one service, so nothing here is reached by path.

## Dependencies

- `inkwell`: the LLVM types and constants.
- [`../func/`](../func/README.md): `F`, the builder, and `fail` and `raise` for errors.
- [`../memory/`](../memory/README.md): object offsets, retain and release.
- [`../libcache/`](../libcache/README.md): `Cx::state`, through which any mutable state must be made.
- [`src/mir/`](../../mir/README.md): `Ty`, and the operations each method answers.
- [`src/type_inferer/`](../../type_inferer/README.md): type names in messages and in the text of a function value.
- Rust's `char::to_uppercase` and `to_lowercase`: the source of the case tables, built when the compiler compiles a program that changes case.

## Files

- `mod.rs`: declares the files.
- `text.rs`: strings, `{ rc, len, trust, bytes, 0 }`: allocation, UTF-8, comparison, every string method, the string builder, and the trust word that marks text from outside the program.
- `unicode.rs`: the case tables behind `upper`, `lower` and `capitalize`, emitted as constant data only when a program uses one.
- `bytes.rs`: bytes, which share the string layout and its trust word: indexing, `decode` with strict UTF-8 checking, lossy decoding, `slice`, `encode`, `std::bytes`, and the `b"…"` form `print` shows.
- `collections.rs`: arrays, with elements unboxed in a separate buffer, and dicts, in insertion order with an FNV-1a index past eight entries.
- `compare.rs`: equality for every type, structs by identity, and ordering for numbers, strings, chars and bools.
- `format.rs`: `jade.tostr.<type>`, behind `print`, `toString()` and f-strings; `input`; shortest-digit float printing with `snprintf` and `strtod`; and `int()`, `float()`, `bool()` and `char()`. A string inside an array or dict is written quoted as JSON, by `jade.str.quote`.
- `sized.rs`: the sized number types: arithmetic at each width with overflow checks, unsigned division, remainder and right shift, checked shifts, negation, and `convert`, which raises when a value does not fit.
- `todict.rs`: `toDict(text)`, one JSON reader per dict type a program reads, `jade.todict.<type>`, with a depth limit of 128; keys and values take the text's trust.

## Build and test

```sh
cargo test codegen::
./compiler/src/scripts/golden.sh
./target/debug/jade build --emit ir examples/strings/unicode/unicode.jde | grep 'define internal' | head
```

## Who uses it

- `../func/mod.rs`: calls these methods for every MIR operation on a value.
- `../sys/`: its hooks build strings and arrays with them.
- `../rustpkg.rs`, `../tasks/` and `../infer/`: build and print the values they hand back to the program.
