# `compiler/src/frontend/`

## Purpose

frontend turns `.jde` source text into tokens and then directly into `Ir`. The parser stores explicit annotations as `Ty` values and leaves omitted types and expression types empty. Qualified class names remain symbolic until imports resolve. The per-file pass in `type_inferer/resolve.rs` rewrites the IR before imports are merged. It is the first stage of the compiler's one-way chain, so nothing here knows about MIR or LLVM, and it also defines `JadeError` and `Span`, which every stage reports errors with. Structural rules that depend only on where a statement sits, such as `return` and `yield` needing a function and `break` and `continue` needing a loop, are settled here by the parser's `fn_depth` and `loop_depth` counters.

## Dependencies

- `serde`: every tree type derives `Serialize` and `Deserialize`, because [`cache/`](../cache/README.md) stores the tree on disk.

## Files

- `lexer.rs`: `tokenize`, source text to a `Vec<Token>`, with plain, single-quoted, triple-quoted and f-strings, decimal and `0x` hex integer text, `let` and `const`, and the prompt sigils; it drops comments. The parser checks integer magnitudes against Jade's signed integer range.
- `parser.rs`: `parse`, tokens to a `Program`; operator precedence is its call chain from `parse_or` down to `parse_primary`, only file-scope bindings use `const`, local bindings use `let`, `pub` exposes a class member or makes a file level function importable, executable statements must be inside a function, a `class` is split into a `StructDef`, a `ClassMembers` record, an `ExtendBlock` and a `Name::new` constructor, a decorator on a function, binding or prompt becomes an `ExprKind::Decorator` with its own source span, a top-level `grammar Name = …` becomes a `GrammarDecl` (anywhere else it is refused), and a pipe is built as `ExprKind::RawPipe` for the per-file pass to flatten.
- [`../ir/`](../ir/README.md): the structured IR, `Program`, `Stmt` and `Expr`, an `ExprKind` with a `Span`, the small types later stages share, and helpers for applying decorators, rewriting type-decorated defaults and finding nested prompt dereferences.
- `error.rs` defines `Span`, `JadeError` and the compiler’s `Result` alias. Diagnostics show the source line and column, name the problem and suggest a correction when possible. `InFile` adds the import path and preserves the original location. `COMPILER_STACK_SIZE` reserves 3 GiB in debug builds and 256 MiB in release builds.
- `mod.rs`: the module declarations.
- `tests.rs`: the lexer and parser tests, with the helpers `parse_src`, which returns a `Program`, and `parse_src_err`, which returns the `JadeError` a bad program gets.

## Build and test

```sh
cargo test frontend::
```

## Who uses it

- `cli/check.rs`, `cli/build.rs` and `cli/check_fuzz.rs`: lex and parse each file first.
- `cli/fmt.rs`: reads the lexer's tokens to place the parentheses around a bare condition and to check its output.
- `type_inferer/`: `resolve.rs` rewrites the `Program`, and `infer/` and `movecheck.rs` read it.
- `mir/`: `imports.rs` merges the trees of every imported file, and `lower/` and `taskcheck.rs` read them.
- `infer/rewrite.rs`, `project/imports.rs` and `build/`: read the tree.
- [`cache/`](../cache/README.md): serializes the tree.
- `main.rs`, `cli/check_fuzz.rs` and `compiler/fuzz/`: run the compiler on a thread of `COMPILER_STACK_SIZE`.
- Every stage: reports errors as `JadeError` with a `Span`.
