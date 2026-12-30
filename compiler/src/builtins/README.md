# `compiler/src/builtins/`

## Purpose

builtins is the registry of what a Jade program can call without writing it: the `Package` struct, the `PACKAGES` table, the primitive method tables and arities, and the lookups the per-file pass, the type checker and MIR use to ask what exists. `PACKAGES` holds only the value types' own packages, `string`, `array`, `dict` and `bytes`, each a flat top-level module beside this one, `__infer`, the inference prelude's, and `std::gbnf`, whose `compile` is only ever checked, never run (see [`src/gbnf/`](../gbnf/README.md)); every other std package is a `.jde` module in [`src/lib/`](../lib/README.md), and `is_std_package`, `std_global_name` and `std_functions` answer for both kinds. Nothing here runs: `type_inferer/infer/builtins.rs` types each call, `src/mir/` lowers it, and [`src/codegen/support/`](../codegen/support/README.md) emits the code.

## Dependencies

- [`src/type_inferer/`](../type_inferer/README.md): `resolve::Names`, the per-file pass's name table that `register_core_names` fills.
- [`src/core/`](../core/README.md): `GLOBAL_NAMES` and `register_names`, the globals every program has.
- [`src/string/`](../string/README.md), [`src/array/`](../array/README.md), [`src/dict/`](../dict/README.md), [`src/bytes/`](../bytes/README.md) and [`src/future/`](../future/README.md): each package's function names and each primitive's method list.
- [`src/infer/`](../infer/README.md): `INFER_PKG`, the `__infer` package.
- [`src/lib/`](../lib/README.md): `stdlib::find` and `stdlib::by_name`, for the std packages written in Jade.

## Files

- `mod.rs`: `Package`, `PACKAGES`, `primitive_method_arity`, `primitive_method_tables`, `all_packages`, the package lookups, the lookups that answer for both kinds of std package, `global_names`, and `register_core_names`, which binds the globals in the per-file pass's name table.
- `tests.rs`: the registry tests, including the check that every primitive method declares an arity.

## Build and test

```sh
cargo test builtins::
```

## Who uses it

- `src/type_inferer/resolve.rs`: `register_core_names`, and `is_std_package`, `std_global_name` and `std_functions` to bind a package's name and refuse a function it does not have.
- `src/type_inferer/infer/`: `all_packages` for every package name, and `primitive_method_arity` to check a method call's argument count.
- `src/mir/lower/mod.rs`: `all_packages`, to tell a package name from a value.
- `src/mir/imports.rs` and `src/project/imports.rs`: `find_package` and `is_std_package`, to tell a `std/*` import from a file import.
- `src/string/`, `src/array/`, `src/dict/`, `src/bytes/` and `src/infer/`: declare their package as a `Package`.
