# `compiler/src/mir/lower/`

## Purpose

Lowering takes the inferred `Ir` and emits one MIR function per inferred instance. For example, `add(1, 2)` and `add(1.5, 2.0)` become `add(int, int)` and `add(float, float)`. Lowering uses `Ir::type_of` to read the expression type for each instance. The instance and node ID select the call target. Lowering makes conversions, argument order, control flow and ownership explicit before LLVM code generation.

## Dependencies

- [`mir/`](../README.md): MIR's types, which every file here builds.
- [`type_inferer/infer/`](../../type_inferer/infer/README.md): `Target`, `InstKey`, `FnKey` and `Ty`.
- [`frontend/`](../../frontend/README.md): `JadeError` and `Span`.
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
