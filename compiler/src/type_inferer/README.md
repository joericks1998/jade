# `compiler/src/type_inferer/`

## Purpose

The parser and type inferer share one `Ir`. The per-file pass resolves names. After imports and defaults are merged, inference checks explicit annotations and fills missing types on declarations and expressions. Model routing can add new declarations, so it runs before the final write to declaration types.

A function body can serve several argument types. Each expression stores its common type in `Expr::typ3`. When calls disagree, inference keeps those types in `Ir::instance_types`. The `Ir::type_of` method selects the type for the current function instance. For example, the parameter in `identity(1)` has type `int` and the same parameter in `identity("a")` has type `str`. Unused generic bodies can stay unresolved. A local slot can be wider than its initializer, so inference records the two types separately.

## Dependencies

- [`frontend/`](../frontend/README.md): `JadeError`.
- [`builtins/`](../builtins/README.md): `register_core_names`, the globals every program has, and `std_global_name` and `is_std_package` for a std `use`.
- `stdlib`: `SYS`, the hook package only library code may use, and which library module owns a name.

## Files

- `resolve.rs`: the per-file pass; `resolve` binds every name to a `NameKind`, folds each parent's fields into its children, flattens the parser's `RawPipe` into one `ExprKind::Pipe`, folds a converter or class called around a whole dereference into the `PromptDeref`, checks each `grammar Name = gbnf.compile("...")` declaration's GBNF and each `grammarkit.json(Class)`, refuses a grammar anywhere but as a stage and `Grammar.new`, and orders and fills class literals; `resolve_library` runs it over a std package written in Jade, which may use `std::__sys`; and `fill_struct_literal_defaults` does the same filling over the merged program for classes from another file.
- [`infer/`](infer/README.md): the whole-program type inferer, which checks each function once per set of argument types.
- `movecheck.rs`: `check`, which follows control flow over the typed tree and refuses a prompt used after it was bound to another name, passed, returned or stored.
- `mod.rs`: the module declarations.
- `tests.rs`: the per-file pass tests (`mod resolve`), the types the checker gives whole programs (`mod types`), and serialization tests for the tree (`mod tree`).

## Build and test

```sh
cargo test type_inferer::
```

## Who uses it

- `cli/build.rs` and `cli/check.rs`: run `resolve` on the entry file.
- `mir/imports.rs`: runs `resolve` on each imported file, and `namespace_source` runs it on the inference prelude.
- [`build/`](../build/README.md): runs `check_members`, `fill_struct_literal_defaults`, the checker and `movecheck::check` over the merged program.
- [`mir/lower/`](../mir/lower/README.md): lowers typed IR.
- `lib/mod.rs`: runs `resolve_library` over each std package written in Jade.
- [`cache/`](../cache/README.md): stores each file's tree after `resolve`.
