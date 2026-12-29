# `examples/`

## Purpose

Every `.jde` file here is a test fixture that pins what the language accepts, refuses and prints, and a language change starts by writing the fixture, then making the compiler match it. Executable statements live in `fn main()`, and only file-scope bindings use `const`. Functions called from another file use `pub fn`. Local bindings use `let` and public class members start with `pub`. `<name>.jde` must pass `jade check`, build, and print exactly its `<name>.expected` (exiting with the status in `<name>.expected-exit`, when there is one), while `<name>_error.jde` must fail `jade check` with the message recorded in `<name>.stderr`; a panic fails any fixture. A prompt dereference runs on the scripted model, which answers from `<name>.replies` beside the fixture or else echoes the prompt, so no fixture needs dovata or a GPU.

## Dependencies

- `jade`: checks, formats, builds and runs every fixture; no fixture imports from the Rust tree.
- `compiler/src/scripts/`: `golden.sh`, `errors.sh`, `memcheck.sh` and `skip-list.sh`, which hold the fixtures to their recorded files.
- cargo and `jade-rs`: the Rust package fixtures in `ffi/`.

## Files

One folder per language area, with one subfolder per case, each holding the `.jde` and its `.expected`; `_error.jde` fixtures sit beside the cases with their `.stderr`.

- `arithmatic/`: arithmetic, bitwise operators, shift bounds and unary operators.
- `arrays/`: arrays, and the refusal of an array of mixed types.
- `assignment/`: assigning booleans, comparisons and arithmetic.
- `async/`: `async fn`, `await`, task limits, deep nesting, `async fn` values and shared state.
- [`bytes/`](bytes/README.md): `std::bytes` buffers and construction.
- `classes/`: classes, inheritance, visibility, outside methods, type decorators, typed declarations, destructors and their refusals.
- `closures/`: named functions and the pipe in place of closures, and the closure refusal.
- [`collections/`](collections/README.md): methods shared by strings, arrays and dicts.
- [`control_flow/`](control_flow/README.md): `if`, `elif`, `while`, `break`, `continue` and parenthesized conditions.
- `decorators/`: `@dec` on a `const` and on a `prompt`.
- [`dicts/`](dicts/README.md): dicts, `toDict` and `toString`.
- [`env/`](env/README.md): `std::env`.
- `exceptions/`: `try`, `catch`, `raise`, error values and leaving a `try` by `return` or `break`.
- [`ffi/`](ffi/README.md): Rust packages, each its own project.
- `for_loop/`: `for` over a collection.
- [`fs/`](fs/README.md): `std::fs` and the standard streams.
- `functions/`: calls, defaults, function values, recursion, scope and return paths.
- [`grammar/`](grammar/README.md): grammars, `grammar G = gbnf.compile("...")` and `?p |> G`, `dovata::grammarkit`, and their refusals.
- [`http/`](http/README.md): `std::http`.
- [`imports/`](imports/README.md): `use`, project libraries and source packages.
- `llm/`: prompt dereferences: typed replies, streaming, several prompts, KV cache behavior and batched replies.
- `llvm/`: cases first written for the LLVM backend: `in` on a dict, keyword arguments and `std::math`.
- [`numbers/`](numbers/README.md): ints, floats, hex, the sized number types and `std::math` edge cases.
- [`path/`](path/README.md): `std::path`.
- [`pipe/`](pipe/README.md): `|>`, pipe stages and handles.
- `promptkit/`: `dovata::promptkit` with one and several models, with `.replies` files, and its refusals.
- [`random/`](random/README.md): `std::random`.
- [`sh/`](sh/README.md): `std::sh`.
- [`streams/`](streams/README.md): `yield` and generators.
- `strings/`: string methods, f-strings, triple quotes, Unicode and `write`.
- [`time/`](time/README.md): `std::time`.
- `trust/`: taint tracking, where a value from outside the program is refused at a sink such as `sh`.
- [`uhttp/`](uhttp/README.md): `std::uhttp`.

## Build and test

```sh
cargo build
./target/debug/jade check examples/classes/prompt_fields/prompt_fields.jde
./target/debug/jade run   examples/strings/fstrings/fstrings.jde
./target/debug/jade fmt --check examples/strings/fstrings/fstrings.jde   # CI checks every fixture but the control_flow/conditions/*_error.jde
./compiler/src/scripts/golden.sh                    # every example's output matches its .expected
./compiler/src/scripts/errors.sh                    # or --bless to rewrite the .stderr files, then read them
./compiler/src/scripts/memcheck.sh                  # every example under AddressSanitizer
```

## Who uses it

- The `build` job in `.github/workflows/ci.yml`: runs `jade check` on every fixture, `jade fmt --check` on the tree, `errors.sh` and `golden.sh`; the `macos` job runs the same but the format check.
- The `memcheck` job in `ci.yml`: runs `memcheck.sh` over every example.
- `compiler/src/cli/check.rs`, `check_fuzz.rs` and `tests.rs`: `cargo test` checks every fixture in process, mutates each one and fails on a panic, and checks that `jade fmt` keeps each one's tokens.
- The fuzz jobs in `ci.yml` and `fuzz-nightly.yml`: seed the `check` fuzz target's corpus with every `.jde` here.
- `vscode/test/grammar.js`: tokenizes every fixture with the extension's grammar.
- `bench/`: `compare.py` times `jade build` on five fixtures, and `bench.py` and `bench_full.py` run `functions/recursion/`.
