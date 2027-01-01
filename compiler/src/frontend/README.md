# `compiler/src/frontend/`

## Purpose

The frontend reads a `.jde` file and builds an untyped intermediate representation (`Ir`). The parser keeps explicit type annotations and leaves missing types for the type inferer to fill in.

## Dependencies

- [`errors/`](../errors/README.md) supplies `JadeError`, `Result` and `Span` for reporting errors and their source locations.
- [`ir/`](../ir/README.md) defines `Ir` and the declarations, statements and expressions the parser builds.

## Files

- `lexer.rs` splits source text into tokens and skips comments.
- `string.rs` reads plain strings and handles quotes, escapes and source positions for both kinds of strings.
- `fstring.rs` splits f-strings into literal text and expression source, tracking nested braces.
- `parser.rs` checks syntax and builds `Ir` from the tokens. The parser also checks where statements can appear. For example, `return` requires a function and `break` requires a loop.
- `mod.rs` exposes the lexer and parser and keeps `frontend::error` as an alias for `crate::errors`.
- `tests.rs` tests tokenization, parsing and syntax errors.

## Build and test

```sh
cargo test frontend::
```

## Who uses it

- `cli/check.rs` and `cli/build.rs` parse Jade source files.
- `cli/fmt.rs` uses tokens to format source code and check the result.
- `project/imports.rs` and `mir/imports.rs` parse imported files.
- `lib/mod.rs` parses standard library modules.
