# `compiler/src/array/`

## Purpose

array holds the names of `std::array` and of the methods an array value has, and nothing that runs. `use std::array` binds `array`, whose functions take an array first, while an array's methods, such as `a.push(x)`, need no import. The package functions never change the array they are given, so `array.sort(a)` returns a sorted copy while `a.sort()` sorts in place, and `type_inferer/infer/builtins.rs` names the receiver-first functions one by one rather than routing every one to its method.

## Dependencies

- [`src/builtins/`](../builtins/README.md): `Package`, the shape of its entry.

## Files

- `mod.rs`: `ARRAY_PKG`, the package entry, whose functions are `map`, `filter`, `sort`, `reverse` and `join`, and `ARRAY_METHODS`, the methods an array has, such as `push`, `pop` and `contains`.

## Who uses it

- [`src/builtins/`](../builtins/README.md): lists `ARRAY_PKG` in `PACKAGES`, which the per-file pass in `type_inferer/resolve.rs` reads to bind the `array` name and refuse a function the package does not have, and lists `ARRAY_METHODS` in `primitive_method_tables`.
- `src/type_inferer/infer/builtins.rs`: reads `ARRAY_METHODS` to know which methods an array has, and types each call.
- `src/mir/lower/packages.rs` and `src/mir/lower/ops.rs`: lower each call to a MIR operation.
- [`src/codegen/support/`](../codegen/support/README.md): emits the code, chiefly in `collections.rs`, into a program only when it uses it.
