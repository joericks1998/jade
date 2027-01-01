# `compiler/src/future/`

## Purpose

future holds the names of the two methods the value an `async fn` call returns has: `ready()`, which answers without blocking whether the task has finished, however it ended, and `cancel()`, which makes every `await` on it raise at once without stopping the task's work. It holds nothing that runs and has no package form, since a future has no functions but its methods; the rest of the async surface is keywords, MIR operations and the globals in [`src/core/`](../core/README.md).

## Files

- `mod.rs`: `FUTURE_METHODS`, which names `ready` and `cancel`.

## Build and test

```sh
./compiler/src/scripts/golden.sh   # builds examples/async/ready/ and compares its output
```

## Who uses it

- [`src/builtins/`](../builtins/README.md): lists `FUTURE_METHODS` under `future` in `primitive_method_tables`.
- `src/type_inferer/infer/builtins.rs`: reads `FUTURE_METHODS` to know which methods a future has, and types each call.
- `src/mir/lower/ops.rs`: lowers `ready` to `Op::Ready` and `cancel` to `Op::Cancel`.
- [`src/codegen/func/mod.rs`](../codegen/func/README.md): answers both from the job's state and cancel words, at the offsets [`src/codegen/tasks/`](../codegen/tasks/README.md) defines.
