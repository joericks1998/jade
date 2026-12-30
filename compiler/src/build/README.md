# `compiler/src/build/`

## Purpose

build is the driver every command that compiles goes through, `jade build`, `jade run`, `jade test` and `jade check`: it takes one file's tree after `cli/build.rs` has parsed it and run the per-file pass, and runs each later step in order, in-process. `merge` resolves imports, runs the class rules, fills struct defaults and rewrites each `?p` into a call into the inference prelude; `lower` infers types, checks moves, lowers typed IR to MIR and runs the task check; `compile` reads each model's plan when the program runs one and then emits a binary, LLVM IR, MIR, assembly or GPU kernels. Each step lives in its own folder, and this one owns only the order, so nothing in a later step calls back into an earlier one.

## Dependencies

- [`mir/`](../mir/README.md): `mir::imports` merges every imported file into one tree, `mir::lower` lowers to MIR, and `mir::taskcheck` refuses tasks that race.
- [`type_inferer/`](../type_inferer/README.md): `check_members`, `fill_struct_literal_defaults` and `infer_routed`.
- [`infer/`](../infer/README.md): `rewrite::inject_routed` for the `?p` rewrite, and `plan::from_dovata` or `scripted::plan` for a model's plan.
- [`project/`](../project/README.md): finds the model, and its `evict` setting, that the nearest `jade.toml` names.
- [`codegen/`](../codegen/README.md): object files, IR, assembly and kernels, and the std library cache under `~/.jade/lib`.
- [`link/`](../link/README.md): joins the object files, any Rust packages' staticlib and the C library into the binary.
- `stdlib::dedupe`: keeps one copy of a library module the prelude and the program both load.
- The dovata process: holds the model whose plan a program that dereferences a prompt is built against, unless the scripted model is on.
- LLVM 18 and LLD: building this module, and so the whole toolchain, needs both.

## Files

- `mod.rs`: `Emit`, `would_build`, which runs everything short of LLVM for `jade check` and stays quiet about an import that does not resolve, `compile`, `binary`, which links and, when a link with a cached object fails, compiles once more in one module, and `build`, which the CLI calls and which writes any text emit to standard output.
- `tests.rs`: building a binary with a cache root of the test's own, printing IR, MIR and assembly, a missing source file, a type error and a racing task reported by `would_build`.

## Build and test

```sh
cargo test build::
```

## Who uses it

- `cli/build.rs`: `build`, for `jade build` and the builds behind `jade run` and `jade test`.
- `cli/check.rs`: `would_build`.
- `infer/tests.rs`: `compile`, to build prompt programs against the scripted model.
- `codegen/tests.rs` and `codegen/libcache/tests.rs`: `binary`, to build and link a program from MIR.
