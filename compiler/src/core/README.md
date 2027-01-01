# `compiler/src/core/`

## Purpose

core is the short list of built-in names a program can use without a `use` line: `print`, `len`, `input`, `wait`, `route`, the task controls, the type functions and their converters, the sized number types and theirs, `toDict` and `func`. `GLOBAL_NAMES` lists them and `register_names` binds each, with `join` and the nil literals `nil`, `None` and `null`, in the per-file pass's name table, so a call to one is not an undefined name. Nothing here runs: `type_inferer/infer/builtins.rs` types each one, `mir/lower/ops.rs` lowers each call, and [`src/codegen/`](../codegen/README.md) emits the code.

## Dependencies

- [`src/type_inferer/`](../type_inferer/README.md): `resolve::Names` and `NameKind`.

## Files

- `mod.rs`: `GLOBAL_NAMES` and `register_names`. `write` was removed in 2.0.23 and stays in the list only so the checker can say what replaced it.

## Build and test

```sh
cargo test core::
```

## Who uses it

- `src/builtins/mod.rs`: `global_names`, which the registry tests read, and `register_core_names`, which the per-file pass calls for every file.
- `src/type_inferer/resolve.rs`: reads `GLOBAL_NAMES` directly.
