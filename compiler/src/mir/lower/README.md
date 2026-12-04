# `compiler/src/mir/lower/`

## Purpose

lower turns the checked program into MIR: it reads the merged tree, `frontend::ast`, and the checker's answer, `typechecker::infer::Typed`, which holds the type of every expression and the target of every call keyed by instance and node address, and writes one MIR function per checked instance, so `add(1, 2)` and `add(1.5, 2.0)` become `add(int, int)` and `add(float, float)`. It writes out what the tree leaves implicit, the conversions where a value meets a wider slot, number literals that meet a sized type, default and keyword arguments, and loops, so codegen never asks a question about types. Its scopes must match the checker's, a top-level `let` in `main` being a global and a `let` in a block a local, or a slot lookup fails with an internal error.

## Dependencies

- [`mir/`](../README.md): MIR's types, which every file here builds.
- [`typechecker/infer/`](../../typechecker/infer/README.md): `Typed`, `Target`, `InstKey`, `FnKey` and `Ty`.
- [`frontend/`](../../frontend/README.md): `frontend::ast`, the tree it walks, and `JadeError` and `Span`.
- [`builtins/`](../../builtins/README.md) and `stdlib::SYS`: the std package names a call may lower to.
- [`rustpkg/`](../../rustpkg/README.md): `rustpkg::Link`, the staticlib `Program.rust` carries to the linker.

## Files

- `mod.rs`: `lower_program` and `lower_program_with`, which walk each instance's body with the checker's answers, insert conversions, bind arguments to parameters, lower `for` loops and copy-with literals, and `norm`, which turns a prompt type into `str` and a leftover type variable into `nil`.
- `pipe.rs`: lowers a pipe, whose stages run once per piece of its source; over a generator the stages become a function a copy of the generator calls at each `yield`, so no closure is needed.
- `ops.rs`: lowers calls the checker resolved to a builtin, such as `print`, `len`, `str`, the converters, `toDict`, `join` and `wait`, and the methods on strings, arrays, dicts, bytes and futures.
- `packages.rs`: lowers calls to the std packages codegen writes, `array.sort`, `array.reverse` and `std::bytes`, and to the `__infer` and `__sys` hooks, the latter as `Op::Sys(SysFn)`.

## Build and test

```sh
cargo test mir::
./target/debug/jade build --emit mir examples/functions/basic/basic.jde
```

## Who uses it

- `build/mod.rs`: `mir::lower_program_with`, after the checker.
- `codegen/func/mod.rs`: `norm`, to read a function type the way lowering does.
- `mir/tests.rs`, `mir/taskcheck/tests.rs`, `codegen/tests.rs`, `codegen/libcache/tests.rs` and `infer/plan/tests.rs`: lower programs to MIR.
