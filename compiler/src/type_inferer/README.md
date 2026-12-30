# `compiler/src/type_inferer/`

## Purpose

type_inferer takes the `Program` the frontend produced, rewrites each file's tree on its own in `resolve.rs`, and, once [`mir/imports.rs`](../mir/README.md) has merged the imports, gives every value of the whole program one static type in [`infer/`](infer/README.md). There is one tree: the per-file pass rewrites a few shapes in place and reports the errors one file shows, such as an unknown name, while the checker keeps each value's type in its own table keyed by node address, reports every type error, and hands MIR that answer. After the checker, `movecheck.rs` refuses a prompt used after it moved; this folder ends there, and [`mir/`](../mir/README.md) and [`codegen/`](../codegen/README.md) compile its answer.

## Dependencies

- [`frontend/`](../frontend/README.md): the tree and `JadeError`.
- [`builtins/`](../builtins/README.md): `register_core_names`, the globals every program has, and `std_global_name` and `is_std_package` for a std `use`.
- `stdlib`: `SYS`, the hook package only library code may use, and which library module owns a name.

## Files

- `resolve.rs`: the per-file pass; `resolve` binds every name to a `NameKind`, folds each parent's fields into its children, flattens the parser's `RawPipe` into one `ExprKind::Pipe`, folds a converter or class called around a whole dereference into the `PromptDeref`, checks each `grammar Name = gbnf.compile("...")` declaration's GBNF and each `grammarkit.json(Class)`, refuses a grammar anywhere but as a stage and `Grammar.new`, and orders and fills class literals; `resolve_library` runs it over a std package written in Jade, which may use `std::__sys`; and `fill_struct_literal_defaults` does the same filling over the merged program for classes from another file.
- [`infer/`](infer/README.md): the whole-program checker, which checks each function once per set of argument types.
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
- [`mir/lower/`](../mir/lower/README.md): lowers the checker's answer.
- `lib/mod.rs`: runs `resolve_library` over each std package written in Jade.
- [`cache/`](../cache/README.md): stores each file's tree after `resolve`.
