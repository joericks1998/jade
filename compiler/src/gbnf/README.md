# `compiler/src/gbnf/`

## Purpose

gbnf is `std::gbnf`, the package whose one function, `gbnf.compile`, turns a GBNF grammar into a DFA over bytes. It runs inside the compiler: the checker compiles the literal on the right of `grammar Name = gbnf.compile("...")`, so a bad grammar is a build error, and the build turns the DFA into token tables for each model the grammar is used with ([`src/infer/`](../infer/README.md)). Nothing of it runs in a program.

## Dependencies

- `regex-automata`, with only its DFA builder and syntax: the GBNF becomes one regular expression, and `regex-automata` builds its DFA, which only accepts UTF-8.
- [`src/builtins/`](../builtins/README.md): `Package`, the shape of its entry.

## Files

- `mod.rs`: `GBNF_PKG`, the package entry; `compile`, which parses rules written `name ::= ...` with one named `root`, or a bare expression, writes them out as one regular expression with each rule that refers to itself unrolled `MAX_DEPTH` levels deep, and builds the `Dfa`, keeping only the states from which the grammar can still end; and `json_object`, the GBNF for a JSON object with given fields, each value an int, float, bool, char or string, for `grammarkit.json(City)`.
- `tests.rs`: what each piece of GBNF matches, where each error points, that random text never panics, and what a class's JSON object takes.

## Build and test

```sh
cargo test gbnf::
```

## Who uses it

- [`src/builtins/`](../builtins/README.md): lists `GBNF_PKG` in `PACKAGES`.
- `src/type_inferer/resolve.rs`: compiles each grammar declaration's literal and reports its errors.
- [`src/infer/`](../infer/README.md): `rewrite.rs` collects each declared grammar's `Dfa` and builds each `grammarkit.json(City)` with `json_object`, and `grammar.rs` builds the token tables from it.
