# `compiler/src/mir/taskcheck/`

## Purpose

taskcheck holds the tests for `mir/taskcheck.rs`, the pass that refuses tasks that race on shared state; the pass is the file beside this folder, and Rust finds its `mod tests;` here. Its rules are about whole programs, so each test compiles Jade source through the real pipeline, std library packages included, and reads the check's answer.

## Dependencies

- [`frontend/`](../../frontend/README.md): the lexer and parser.
- [`type_inferer/`](../../type_inferer/README.md): the per-file pass, `check_members`, `fill_struct_literal_defaults` and the checker.
- [`mir/`](../README.md): `imports::namespace_program` to load std packages written in Jade, `lower_program`, and the task check itself.

## Files

- `tests.rs`: compiles programs and asserts which are refused and how the refusal reads, covering function values that reach a task, globals read back, methods, the spawner's own writes, and a task that shuffles a global array with `random.shuffle`.

## Build and test

```sh
cargo test mir::taskcheck
```

## Who uses it

- `cargo test`: nothing else uses it.
