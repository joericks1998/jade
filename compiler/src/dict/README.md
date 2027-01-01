# `compiler/src/dict/`

## Purpose

dict holds the names of `std::dict` and of the methods a dict value has, and nothing that runs. `use std::dict` binds `dict`, whose functions take a dict first, while a dict's methods, such as `d.keys()`, need no import. The code each one runs is support code codegen writes into the program that calls it.

## Dependencies

- [`src/builtins/`](../builtins/README.md): `Package`, the shape of its entry.

## Files

- `mod.rs`: `DICT_PKG`, the package entry, whose functions are `keys`, `values`, `has`, `get` and `merge`, and `DICT_METHODS`, the methods a dict has: `len`, `keys`, `values`, `has` and `get`.

## Who uses it

- [`src/builtins/`](../builtins/README.md): lists `DICT_PKG` in `PACKAGES`, which the per-file pass in `type_inferer/resolve.rs` reads to bind the `dict` name and refuse a function the package does not have, and lists `DICT_METHODS` in `primitive_method_tables`.
- `src/type_inferer/infer/builtins.rs`: reads `DICT_METHODS` to know which methods a dict has, and types each call.
- `src/mir/lower/packages.rs` and `src/mir/lower/ops.rs`: lower each call to a MIR operation.
- [`src/codegen/support/`](../codegen/support/README.md): emits the code, chiefly in `collections.rs`, into a program only when it uses it.
