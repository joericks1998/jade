# `dovata/src/chat_template/`

## Purpose

`dovata-chat-template` is an optional Rust package that turns a conversation into the prompt string a model expects, by rendering the chat template in the model's GGUF header, and turns that prompt into token ids and back with the model's own `tokenizer.json`. It is its own crate beside dovata because a chat template is the programmer's to choose, while the tokenizer is part of the model's plan: dovata never depends on this package, and this package uses dovata's GGUF reader, its template environment and its vocabulary check. Every constructor that has both a GGUF and a tokenizer refuses a pair whose vocabularies differ, and the package never runs a model.

## Dependencies

- `dovata`, with default features off and `tokenize` and `template` on: `gguf::Gguf` and `load::preflight::HEADER_BUDGET` to read the header, `template` for the Jinja environment and turn names, and `tokenize::check_vocab` for the vocabulary check.
- `tokenizers` 0.23, with `fancy-regex` and no C or C++: runs `tokenizer.json`.
- `minijinja` and `minijinja-contrib` 3.0 with `pycompat`: render the templates, with Python's string and dict methods.
- `serde` and `serde_json`: `Message`, and the extra values a template reads.
- `hf-hub` 0.4.3 and `ureq` 2, behind the default `hf-hub` feature: `Chat::from_hub`, with range requests for the GGUF header.
- The `preserve_order` feature, off by default: turns on serde_json's `preserve_order` so a `serde_json::Value` keeps its key order through `tojson`; it changes key order for every crate in the build.
- Python 3 and `jinja2`: only for `jinja2_cases.py`.

## Files

- `Cargo.toml`: the package, its features and its dependencies.
- `jinja2_cases.py`: renders real chat templates from public Hub repos with jinja2, set up as `transformers` sets it up, and writes the cases the `matches_jinja2_cases` test compares against.
- `src/lib.rs`: `Chat`, with the constructors `from_files`, `from_hub`, `from_gguf` and `new`, `with_time` to pin the clock, `render`, `render_with`, `encode`, `decode`, `bos` and `eos`.
- `src/message.rs`: `Message`, one turn, with `role` and `content` as fields and every other key in a map, serialized as the dict a template sees.
- `src/header.rs`: reads the template, token list and special tokens from a GGUF header, starting at 8 MiB and doubling up to `HEADER_BUDGET`.
- `src/vocab.rs`: wraps `dovata::tokenize::check_vocab` and returns `ChatError::VocabMismatch`.
- `src/hf_hub.rs`: `from_hub`, behind `hf-hub`: picks a GGUF in the repo, range-fetches its header, and takes `tokenizer.json` from the repo or from the base model the header or model card names.
- `src/error.rs`: `ChatError`, whose messages name the file or GGUF key at fault.
- [`src/tests/`](src/tests/README.md): the package's unit tests.

## Build and test

```sh
cargo test -p dovata-chat-template
cargo test -p dovata-chat-template -- --ignored   # the two network tests
cargo clippy -p dovata -p dovata-chat-template -p refback --all-targets

# Compare against jinja2, from dovata/, after bumping minijinja
pip install jinja2
python3 src/chat_template/jinja2_cases.py /tmp/cases.json
DOVATA_CHAT_TEMPLATE_CASES=/tmp/cases.json cargo test -p dovata-chat-template --features preserve_order \
    matches_jinja2_cases -- --nocapture
```

## Who uses it

- `dovata-ci.yml`: builds, tests and lints it with dovata and `refback`.
- No other crate in this repository depends on it; it is for Jade users who want help building prompts.
