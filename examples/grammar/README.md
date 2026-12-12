# `examples/grammar/`

## Purpose

These fixtures pin grammars: `grammar Name = gbnf.compile("...")` declares one, and `?p |> Name` keeps the model's reply inside it, token by token, as the model writes it. Each runs on the scripted model, whose replies wander off the grammar on purpose; where a reply's token is ruled out, the scripted model's logits leave the lowest allowed token id the pick, so each output is fixed. See `design/grammar-constraints.md`.

## Dependencies

- `jade`, built with the grammar compiler in `compiler/src/gbnf/` and the token tables in `compiler/src/infer/grammar.rs`.
- `compiler/src/scripts/`: `golden.sh` and `errors.sh`.

## Files

- `yes_no/`: a grammar as a pipe stage, a reply steered into it, and a tap that keeps the whole text.
- `whole_reply/`: a converter around `?p |> G`, as `toInt(?q |> Number)`, reads the whole reply.
- `overflow/`: a reply that reaches `max_tokens()` before the grammar can end raises `PromptOverflow`.
- `thinking/`: with `dovata::promptkit`'s thinking on, the model thinks freely and the grammar shapes only the answer.
- `rules/`: GBNF with rules, one of them nested in itself.
- `batched/`: replies with different grammars running at once in one batch.
- `dovata_grammarkit/`: the predefined grammars of `dovata::grammarkit`, and one built from a class.
- `*_error.jde`, with their `.stderr`: a string as a grammar, `gbnf.compile` without `use std::gbnf` or without a literal, GBNF that does not compile, `G(?p)`, a grammar further down a pipe, one declared inside a function, and the removed `Grammar.new`.

## Build and test

```sh
JADE_SCRIPTED_MODEL=examples/grammar/yes_no/yes_no.replies ./target/debug/jade run examples/grammar/yes_no/yes_no.jde
./compiler/src/scripts/golden.sh
./compiler/src/scripts/errors.sh
```

## Who uses it

- The same jobs as every fixture under `examples/`: see [`examples/README.md`](../README.md).
