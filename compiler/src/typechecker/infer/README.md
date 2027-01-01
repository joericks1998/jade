# `compiler/src/typechecker/infer/`

## Purpose

infer is Jade 2.0's type checker: it works out one concrete type for every value in the merged program, checking optional annotations on file constants, class fields, parameters and results, so the backend can compile values without type tags, and it reports every type error by the rules in [`design/v2-static-values.md`](../../../../design/v2-static-values.md). It checks each function once per set of argument types and repeats its pass until the types stop widening. It runs after the per-file pass, the import pass and the struct defaults, and its answer, `Typed`, is what [`mir/lower/`](../../mir/lower/README.md) lowers.

## Dependencies

- [`frontend/`](../../frontend/README.md): `frontend::ast`, the merged program it reads, and `JadeError`.
- [`builtins/`](../../builtins/README.md): the std package list and each primitive method's arity.
- [`string/`](../../string/README.md), [`array/`](../../array/README.md), [`dict/`](../../dict/README.md), [`bytes/`](../../bytes/README.md) and [`future/`](../../future/README.md): the method names of each value type.
- `mir::SysFn`: the parameter and result types of each `__sys` hook.
- `stdlib`: which functions belong to a std package written in Jade.
- [`rustpkg/`](../../rustpkg/README.md): `rustpkg::Function`, each Rust export's signature in Jade's spelling.

## Files

- `mod.rs`: `check_program` and `check_program_with`, the `Checker`, registration of every top-level definition, the struct hierarchy and field slots, the pass loop, `instantiate`, `static_test` for a built-in type test in library code, and the `Typed` answer: every instance, the type of every expression and slot by instance and node address, every call's target, and every struct's layout.
- `members.rs`: `check_members`, the class rules that need what a literal wrote rather than what was filled in, such as setting only public fields from outside the class, so `build/` runs it before defaults are filled.
- `ty.rs`: `Ty`, `FnTy`, `FuncRef`, `SizedNum`, and the `Store` of slots, with `join`, `resolve`, `occurs`, which refuses a type that contains itself, and the walk to two structs' common ancestor.
- `check.rs`: statements and expressions inside one instance: scopes, narrowing, calls, operators, class literals, fields and indexing, visibility, the sized number rules of `design/v2-number-types.md`, and the literals and `==` sides that wait in `pending_literals` and `deferred_eq` until the passes settle.
- `builtins.rs`: the types of everything a program calls without writing it: the globals, type functions and converters, `toDict` and the value type its use decides, the std packages the backend still writes, the primitive methods, the `__sys` hooks and the built-in structs.
- `native.rs`: `rust_sig` and `parse_type_in`, which read a Rust export's signature, such as `[str]`, `uint32?` or `geo::Point`, into a `NativeSig`.
- `tests.rs`: one program per rule that checks, and where the rule refuses something, one that does not.

## Build and test

```sh
cargo test typechecker::infer
./target/debug/jade check examples/arrays/mixed_error.jde    # one rule, from the CLI
```

## Who uses it

- [`build/`](../../build/README.md): `check_members` before defaults are filled, and `check_program_with` with the Rust packages' signatures.
- [`mir/`](../../mir/README.md): `lower/` reads `Typed`, `imports.rs` turns each Rust export into a `NativeSig` with `native::rust_sig`, and `taskcheck.rs` names types in its messages with `display_type_name`.
- `typechecker/resolve.rs`: `display_type_name` and `builtin_test_type`.
- `infer/rewrite.rs`: reads `Ty` to send each dereference to its model's copy of the prelude.
- `codegen/`: `func/errors.rs`, `support/format.rs` and `support/sized.rs` read type names and `FuncRef`.
- `cli/check.rs`: reaches it through `build::would_build`, which `every_example_matches_its_expected_check_result` runs over every fixture.
