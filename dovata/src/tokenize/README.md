# `dovata/src/tokenize/`

## Purpose

tokenize gives a model's plan its tokenizer, as `TokenizerPlan`: the GGUF's tokenizer kind, BOS, EOS and stop ids, the embedding table's row count, the turn format, and the model's `tokenizer.json` kept as text so the plan's table hash over it is the same in every build. When a model is planned, `find` locates the `tokenizer.json` beside the model file; for a GGUF on disk, rebuilds it from the tokenizer the GGUF carries, saved in `~/.dovata/tokenizers` under its SHA-256; or fetches it from the model's Hub repo or its base model's repo, rebuilding it from the GGUF only when neither has one, and `describe` refuses one whose vocabulary differs from the GGUF's in any id, since a wrong tokenizer raises no error and the model just reads the wrong tokens. `Tokenizer` runs a plan's tokenizer on the CPU for encoding, decoding and streaming whole characters, behind the `tokenize` cargo feature; without it the plan's types still build and `describe` returns `TokenizeError::NotBuilt`.

## Dependencies

- `tokenizers`, with default features off and `fancy-regex` on: runs `tokenizer.json` in pure Rust, and reads its vocabulary for the check.
- `serde`: `TokenizerPlan` and the turn format are part of the plan's JSON.
- `serde_json`: writes the `tokenizer.json` rebuilt from a GGUF, with sorted keys so its hash never changes.
- `sha2`: the SHA-256 of the definition.
- `gguf/`: the GGUF's vocabulary, token types, merges, pre-tokenizer kind, special ids and `general.base_model.0.repo_url`.
- Environment: `HOME`, for `~/.dovata/tokenizers`.
- `load/`: `describe` takes a loaded `Model`.
- `hf_hub/`: `find` fetches `tokenizer.json` from the model's or its base model's repo, checking the Hugging Face cache first.

## Files

- `mod.rs`: `TokenizerPlan`, `Mismatch`, `VocabMismatch` and `TokenizeError`; reading the GGUF's vocabulary, token types and special ids; the hash.
- `find.rs`: `find`, the places a `tokenizer.json` comes from, in order.
- `embedded.rs`: `from_gguf`, which rebuilds a `tokenizer.json` from a GGUF's byte-level BPE tokenizer when its `tokenizer.ggml.pre` is `qwen2`, `llama-bpe`, `tekken`, `pixtral`, `gpt-2` or `smollm`, and refuses any other, and `save`, which keeps it under its hash.
- `vocab.rs`: `check_vocab`, which compares every id and accepts only the converter's `[PAD<id>]` padding and its rewrites of added tokens; behind the `tokenize` feature.
- `engine.rs`: `describe`, `Tokenizer` and `Stream`; behind the `tokenize` feature.
- `turns.rs`: `TurnFormat` and `Turns`, the fixed text a model's chat template wraps each role's turn in, which `template::turns` finds.
- `tests.rs`: tests on a small GGUF and `tokenizer.json` written in the test, and on Qwen3 0.6B's and SmolLM2 360M's real files when they are in the Hugging Face cache, where the tokenizer rebuilt from the GGUF must encode as the Hugging Face file does.

## Build and test

```sh
cargo test -p dovata -p dovata-chat-template -p refback
cargo test -p dovata --lib --locked --no-default-features   # every capability compiled out
cargo clippy -p dovata -p dovata-chat-template -p refback --all-targets
```

## Who uses it

- `memplan/`: carries `TokenizerPlan` in the plan and hashes it with the rest.
- `cli/plan.rs`: finds and describes the tokenizer for `dovata plan`, or takes the one `--tokenizer` names.
- `host/`: finds and describes each added model's tokenizer for its plan, and `Process::tokenizer` builds a `Tokenizer` from it for a program.
- `template/turns.rs`: fills in the plan's `Turns`.
- `chat_template/` (`dovata-chat-template`): uses `check_vocab` and `Mismatch`.
- `compiler/src/infer/plan.rs`: reads the plan's `TokenizerPlan`, its definition and its `Turns`, to build the tables a compiled program tokenizes with.
