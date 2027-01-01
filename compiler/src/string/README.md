# `compiler/src/string/`

## Purpose

string holds the names of `std::string` and of the methods a `str` value has, and nothing that runs. `use std::string` binds `string`, whose functions take a string first, `string.upper(s)` for `s.upper()`, while a string's methods need no import. The code each one runs is support code codegen writes into the program that calls it, and none changes the string it is given, since strings never change after they are made.

## Dependencies

- [`src/builtins/`](../builtins/README.md): `Package`, the shape of its entry.

## Files

- `mod.rs`: `STRING_PKG`, the package entry, and `STR_METHODS`, the methods a `str` has: the package's functions plus `len` and `encode`.

## Who uses it

- [`src/builtins/`](../builtins/README.md): lists `STRING_PKG` in `PACKAGES`, which the per-file pass in `type_inferer/resolve.rs` reads to bind the `string` name and refuse a function the package does not have, and lists `STR_METHODS` in `primitive_method_tables`.
- `src/type_inferer/infer/builtins.rs`: reads `STR_METHODS` to know which methods a `str` has, and types each call.
- `src/mir/lower/packages.rs` and `src/mir/lower/ops.rs`: lower each call to a MIR operation.
- [`src/codegen/support/text.rs`](../codegen/support/README.md): emits the code, into a program only when it uses it.
