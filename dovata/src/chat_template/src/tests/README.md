# `dovata/src/chat_template/src/tests/`

## Purpose

These are the unit tests of `dovata-chat-template`, a module of the crate compiled only under `cargo test` so they can reach private items such as the header reader and the vocabulary check. Almost all of them run offline against a tiny GGUF header and `tokenizer.json` that the tests build themselves, so they need no model file, no network and no GPU. The exceptions are `real.rs`, which runs only when environment variables name real model files, and two `#[ignore]` tests in `hf_hub.rs` that download from huggingface.co.

## Dependencies

- The crate's own modules: `Chat`, `Message`, `ChatError`, `vocab`, and `hf_hub`'s `base_repo`, `pick_gguf` and `RepoInfo`.
- `dovata::template`: `clock` and `pyjson`, tested in `template.rs`.
- `minijinja`, `serde` and `serde_json`: template values and the tool definitions the tests pass.

## Files

- `mod.rs`: the tests of `Chat` itself, such as encoding, rendering, special tokens and bad input, and the list of the other test modules.
- `fixture.rs`: builds a GGUF v3 header with no tensors and a WordLevel `tokenizer.json` from the same word list, `WORDS`, and makes a scratch folder named by process id and a counter, deleted when the test ends.
- `hf_hub.rs`: which GGUF in a repo `from_hub` picks and where it reads the base model's id from, offline; and the two network tests, which fetch `Qwen/Qwen3-0.6B-GGUF` and `unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF`. Built only with the `hf-hub` feature.
- `real.rs`: tests against a real GGUF named by `DOVATA_TEST_HEADER` and its tokenizer named by `DOVATA_TEST_TOKENIZER`, and the jinja2 comparison over `DOVATA_CHAT_TEMPLATE_CASES`, which runs only with `--features preserve_order`. With a variable unset, its test prints a note and passes.
- `template.rs`: the template environment, `tojson` and `strftime_now`, against strings CPython's `json.dumps` and `datetime.strftime` printed.
- `vocab.rs`: the vocabulary check, which refuses a mismatched pair and accepts converter padding.

## Build and test

```sh
cargo test -p dovata-chat-template
cargo test -p dovata-chat-template -- --ignored   # the two network tests
DOVATA_CHAT_TEMPLATE_CASES=/tmp/cases.json cargo test -p dovata-chat-template --features preserve_order \
    matches_jinja2_cases -- --nocapture
```

## Who uses it

- `cargo test -p dovata-chat-template`, locally and in `dovata-ci.yml`; nothing imports it.
