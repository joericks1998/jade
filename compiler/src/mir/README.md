# `compiler/src/mir/`

## Purpose

mir defines MIR, the typed middle layer between the checker in [`typechecker/infer/`](../typechecker/infer/README.md) and [`codegen/`](../codegen/README.md): one function per checked instance, every local with its type, control flow as basic blocks, each conversion written out, each call naming one function, and reference counting as explicit statements, so codegen never asks a question about types. It also holds the two passes around the checker in a build: `imports.rs`, which merges every imported file, std library module and Rust package into one namespaced tree before the checker runs, and `taskcheck.rs`, which refuses tasks that race once the program is lowered. `jade build --emit mir` prints a program's MIR as text.

## Dependencies

- [`typechecker/`](../typechecker/README.md): `infer` for `Typed` and `Ty`, and `resolve` for the per-file pass on each imported file.
- [`frontend/`](../frontend/README.md): parses each imported file, and `frontend::ast` is the tree the passes walk.
- [`project/`](../project/README.md) and [`pkg/`](../pkg/README.md): resolve a `use` to a file, a source package or a Rust package, and apply a package's `[package] exports`.
- [`rustpkg/`](../rustpkg/README.md): builds the project's Rust packages the first time one is used and gives each export's signature.
- `stdlib`: the source of each std package written in Jade, from [`lib/`](../lib/README.md).
- [`builtins/`](../builtins/README.md): the registry of std packages, and which functions fold.
- [`infer/`](../infer/README.md): `plan::InferPlan`, which `Program::infer` carries to codegen, and the prelude's reserved ids.

## Files

- `mod.rs`: MIR itself, `Program`, `Func`, `Block`, `Stmt`, `Rvalue`, `Operand`, `Term`, `NumTy`, and `Op`, the support operations every builtin, method, hook (`SysFn`) and inference request (`InferFn`) lowers to; its header states the ownership rules.
- `imports.rs`: limits imported Jade functions to those marked `pub`, resolves imports and mangles each imported module's names by a per-module id, so two modules that both define `greet` stay distinct; loads a std library module once per program; and refuses a name a Rust package does not export, suggesting the closest one.
- [`lower/`](lower/README.md): lowers the tree and the checker's answer into MIR.
- `taskcheck.rs`: refuses a task that writes a global, writes through something it was handed, or calls a function that does, and a spawner that changes a global or a collection while a task it started still uses it.
- [`taskcheck/`](taskcheck/README.md): the task check's tests.
- `display.rs`: prints MIR as text.
- `tests.rs`: lowers small programs and checks the MIR, with the helpers `lower(src)` and `text(src)`.

## Build and test

```sh
cargo test mir::
cargo test mir::imports    # the import pass
./target/debug/jade build --emit mir examples/functions/basic/basic.jde
```

## Who uses it

- [`build/`](../build/README.md): merges imports here, lowers to MIR, runs the task check and hands the MIR to codegen.
- [`codegen/`](../codegen/README.md): turns MIR into LLVM IR.
- `infer/rewrite.rs`: `imports::namespace_source` loads the inference prelude.
- `cli/check.rs`: reaches the import pass, lowering and the task check through `build::would_build`.
- `lib/tests.rs`, `infer/plan/tests.rs` and `typechecker/infer/tests.rs`: load and lower programs the way a build does.
