# `examples/control_flow/`

## Purpose

The fixtures for `if`, `elif`, `else`, `while`, `break` and `continue`, each construct on its own with its output recorded, so a change to how one is parsed, checked or compiled shows here first; `for` has its own folder, `for_loop/`. Since 2.0.10 every condition is one parenthesized expression, `if (x > 0) {`, and the four `_error.jde` fixtures in `conditions/` hold bare conditions on purpose, so `jade fmt --check` in CI and `compiler/src/cli/tests.rs` skip them.

## Dependencies

- `jade`: checks, builds and runs the fixtures.

## Files

- `if_else/`, `elif/`, `nested_if/`: one test, an `elif` chain, and an `if` inside an `else`, each a `.jde` with its `.expected`.
- `while_basic/`, `while_accumulate/`, `while_in_fn/`, `while_nested/`: counting, summing, a loop inside a function, and one loop inside another, each a `.jde` with its `.expected`.
- `break_continue/break_continue.jde`, `break_continue.expected`: leaves a `for`, a `while (true)`, and only the innermost of two nested loops.
- `conditions/conditions.jde`, `conditions.expected`: each parenthesized form, including a condition with parentheses of its own and a class literal inside the parentheses.
- `conditions/bare_if_error.jde`, `bare_elif_error.jde`, `bare_while_error.jde`, each with its `.stderr`: refuse a condition with no parentheses, naming the fix and `jade fmt`.
- `conditions/partial_parens_error.jde`, `partial_parens_error.stderr`: refuses `if (a) and (b) {`, whose parentheses wrap only part of the condition.

## Build and test

```sh
./target/debug/jade run examples/control_flow/conditions/conditions.jde
./target/debug/jade check examples/control_flow/conditions/bare_if_error.jde   # must fail
./compiler/src/scripts/golden.sh   # each example's output matches its .expected file
./compiler/src/scripts/errors.sh   # each rejected program keeps its recorded error
```

## Who uses it

- `compiler/src/scripts/golden.sh` and `errors.sh`: hold each fixture to its `.expected` or `.stderr`.
- CI and `cargo test`: check, format-check and fuzz every fixture, as [`examples/README.md`](../README.md) lists.
