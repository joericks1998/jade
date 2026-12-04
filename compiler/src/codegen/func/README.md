# `compiler/src/codegen/func/`

## Purpose

func holds the three tools every LLVM function codegen writes is built with: `F`, the builder, raising errors, and the lowering of one MIR function into LLVM. Each function a program defines and each piece of support code it needs, such as concatenating two strings, is written with them, so the rest of codegen depends on this folder.

## Dependencies

- `inkwell`: the LLVM builder `F` wraps.
- [`../memory/`](../memory/README.md): layouts and reference counting.
- [`../libcache/`](../libcache/README.md): `Cx::state` and `Cx::shared_fn`, which make the error slots and the functions that read the program's classes.
- [`../tasks/`](../tasks/README.md): a job's offsets, for `cancel` and a future's state.
- [`../support/`](../support/README.md), [`../sys/`](../sys/README.md), [`../rustpkg.rs`](../rustpkg.rs) and [`../infer/`](../infer/README.md): the code each MIR operation lowers to.
- [`src/mir/`](../../mir/README.md): the MIR function being lowered.

## Files

- `builder.rs`: `F`, a layer over inkwell's `Builder` whose methods return values directly and whose `if_`, `if_else`, `while_` and `for_range` take closures; `codegen::F` re-exports it.
- `errors.rs`: raising. A raised error is a class value in the thread-local slot `jade.err`; it has the slot, `jade.new_error`, the report for an uncaught error, `F::fail` and `F::raise`, `IO_ERROR`, `RECURSION_LIMIT`, and `thread_global`, which makes thread-local slots through `Cx::state`.
- `mod.rs`: `lower`, which turns one MIR function into LLVM: locals as zeroed stack slots, statements with MIR's ownership rules, terminators, every operator with its overflow and zero checks, and every operation; its `Env` holds each function's LLVM function by id. A library function, `Func::library`, skips the recursion count.

## Build and test

```sh
cargo test codegen::
```

## Who uses it

- `../mod.rs`: calls `lower` for each function of the program's module.
- `../libcache/mod.rs`: calls `lower` for each library instance's module.
- Every file in codegen: writes its functions with `F` and raises with `fail` and `raise`.
