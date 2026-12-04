# `dovata/src/template/`

## Purpose

template builds the `minijinja` environment a GGUF's Jinja chat template renders in, set up like the `jinja2` environment Hugging Face's `transformers` builds in `_compile_jinja_template`, so a prompt rendered here is byte for byte the prompt the model's authors tested: `trim_blocks` and `lstrip_blocks` on, `{% break %}` and `{% continue %}`, Python's string and dict methods, jinja2's `iterable` test in place of minijinja's, `tojson` as Python's `json.dumps`, and the globals `raise_exception` and `strftime_now`, which formats in UTC rather than local time. `turns::find` renders a template with marker messages to find the fixed text each role's turn is wrapped in, which a plan's tokenizer records so Jade's `promptkit` builds prompts by joining strings. It is behind the `template` cargo feature; without it a plan's tokenizer records no turn format.

## Dependencies

- `minijinja`, with `loop_controls`, `preserve_order` and `serde`: the template engine; `preserve_order` keeps map keys in the order they were serialized, as a Python dict does.
- `minijinja-contrib`, with `pycompat`: Python's string and dict methods, such as `strip`, `split` and `items`.
- `tokenize/`: `TurnFormat` and `Turns`, the types `turns::find` returns.

## Files

- `mod.rs`: `TEMPLATE_NAME`; `environment`, which builds the environment and adds one template; `set_clock`, which registers `strftime_now` with a fixed time or the system clock; the `iterable` test; and `raise_exception`, whose error carries a `Raised` value with the template's message.
- `clock.rs`: `strftime`, the C locale conversions of C's `strftime` in UTC, including glibc's `-` flag, with unknown conversions printed as written.
- `pyjson.rs`: the `tojson` filter, which takes `indent`, `separators`, `sort_keys` and `ensure_ascii` as keyword arguments and prints floats and strings as Python does; and `dumps`, which the tests call.
- `turns.rs`: `find`, a template's turn format, or why it has none.
- `turns_tests.rs`: the tests of `turns.rs`.

## Build and test

```sh
cargo test -p dovata -p dovata-chat-template -p refback
cargo test -p dovata --lib --locked --no-default-features   # every capability compiled out
cargo clippy -p dovata -p dovata-chat-template -p refback --all-targets
```

## Who uses it

- `chat_template/` (`dovata-chat-template`): `Chat::new` calls `environment`, `Chat::with_time` calls `set_clock`, and `ChatError::from_render` looks for `Raised` to return `ChatError::Raised`; its tests in `src/tests/template.rs` compare `clock::strftime` and `pyjson::dumps` with what CPython prints.
- `tokenize/engine.rs`: `describe` calls `turns::find` to record the model's turn format in its plan.
