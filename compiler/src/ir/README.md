# `compiler/src/ir/`

## Purpose

The parser builds an `Ir` in source order. Expressions and bindings keep their source spans and an optional `typ3` field. Type inference fills missing types on declarations and expressions before MIR lowering reads the program.

Each `ExprKind::Decorator` owns its callee, target and keyword arguments. For a decorated function the innermost target is an `ExprKind::Function` containing the original declaration. The outer binding holds the result. `Ir::functions()` includes the original declaration and `Ir::constants()` skips the function binding.

## Dependencies

- [`frontend/`](../frontend/README.md) supplies source spans and diagnostics.
- [`type_inferer/infer/`](../type_inferer/infer/README.md) defines types, function instances, class layouts and call targets.
- `serde` serializes declarations for the compiler cache. Tests use `serde_json` for round trips.

## Files

- `mod.rs` exposes the IR through `crate::ir` and includes the tests.
- `ir.rs` defines the program, declarations, statements, expressions and traversal helpers.
- `tests.rs` checks node construction, source spans, cloning and serialization.

## Build and test

```sh
cargo build -p jade
cargo test -p jade --lib -- ir::tests:: --skip mir::tests::
```

## Who uses it

The parser, import resolver, type inferer, prompt rewriting pass, cache and MIR lowering all share the same IR.
