# Jade

*The AI-native programming language.*

Most languages treat a model call like any other library call. You get a string back, and then you parse it, validate it, and write the retry loop yourself. Jade moves that work into the language. A prompt is a type. Dereferencing it calls the model. The type you ask for is a contract the compiler enforces.

```jade
use dovata::grammarkit

prompt p = "How many moons does Mars have? Reply with just the number."
let n = toInt(?p |> grammarkit.int)   // n is an int, or the program raises. Never a string to parse.
```

That line runs in two stages. First, the grammar limits how the model generates its reply: the GPU masks every token that would leave it, so a reply shaped like prose or wrapped in a code fence is ruled out before a single token of it exists. Second, `toInt` reads the value. If the reply runs out of tokens before the grammar can end, the program raises `PromptOverflow` instead of handing you a string to parse. The glue code you would otherwise write by hand is the language's job.

On this branch, Jade 2.0 compiles model inference into the program itself. A program that dereferences a prompt runs a model the dovata process holds, as Metal kernels on Apple Silicon or as PTX on an NVIDIA GPU under Linux, and `toInt(?p)`, `toFloat`, `toBool` and `toChar` read their value out of the reply. Grammars constrain sampling on the GPU (`grammar G = gbnf.compile("...")`, then `?p |> G`); `City(?p)` is not compiled yet.

Prompts live wherever values live, including inside classes. You dereference them right where you use them.

```jade
class Agent {
    @public prompt system = "You are a careful code reviewer."
}

let a = Agent {}
let review = a~>system        // or the explicit a.(?system)
```

*This README is for people working on Jade.* If you want to use Jade, install it, learn the syntax, or browse the standard library, go to [jadelang.org](https://jadelang.org).

---

## What is in this repo

The repo holds two programs and an editor extension. Each is a directory with its own manifest and `README.md`, and each has its own version and its own releases.

| directory | what it is |
|---|---|
| [`compiler/`](compiler/README.md) | `jade`, the compiler and the rest of the toolchain: lexer, parser, type checker, LLVM backend, package manager and CLI. Start here to work on the language. |
| [`dovata/`](dovata/README.md) | the process that holds a model's memory, plans where every tensor lives, and hands that memory to compiled programs. |
| [`vscode/`](vscode/README.md) | the VS Code extension: syntax highlighting for `.jde` files. Not a Cargo crate. |

[`jade-rs/`](jade-rs/README.md) is the crate a Rust library depends on to be called from a Jade program: `#[jade::export]` and the runtime its code calls. It is two workspace members, the crate and its proc macro in `jade-rs/macros/`, and has no release of its own yet.

The rest is shared:

- [`examples/`](examples/README.md) is the `.jde` fixture suite. CI checks every one, and builds and runs most of them.
- [`design/`](design/README.md) holds design documents for work in progress.
- [`docs/`](docs/README.md) is the jadelang.org site, for people using Jade.
- [`bench/`](bench/README.md) holds benchmarks against CPython.
- [`.github/workflows/`](.github/workflows/README.md) tests and releases all three.

The root `Cargo.toml` is the workspace and nothing else. A bare `cargo build` or `cargo test` here means the compiler; name dovata's and jade-rs's packages with `-p`, as in `cargo build -p dovata` or `cargo test -p jade-rs -p jade-rs-macros`.

---

## Build from source

```sh
git clone https://github.com/joericks1998/jade
cd jade
cargo build              # the compiler, at target/debug/jade
cargo build -p dovata    # dovata, at target/debug/dovata
```

The compiler needs Rust 1.85 or later and LLVM 18; [`compiler/README.md`](compiler/README.md#build-and-test) says how to install them. dovata needs no LLVM.

---

## Sending a change

Open an issue before starting anything substantial. Bug fixes and small improvements can go straight to a pull request.

Run these before you open it:

```sh
# The compiler and jade-rs
cargo build
cargo test
cargo test -p jade-rs -p jade-rs-macros
cargo clippy --all-targets
cargo clippy -p jade-rs -p jade-rs-macros --all-targets
cargo fmt -p jade -p jade-rs -p jade-rs-macros --check
./compiler/src/scripts/errors.sh
./compiler/src/scripts/golden.sh
./compiler/src/scripts/ffi-gate.sh

# dovata, if you changed it
cargo test -p dovata -p dovata-chat-template -p refback
cargo clippy -p dovata -p dovata-chat-template -p refback --all-targets

# The VS Code extension, if you changed it
cd vscode/test && npm ci && npm test
```

CI is defined in `.github/workflows/`, one workflow per program, and runs on every pull request against `main` that touches that program. The compiler's, `ci.yml`, runs the cargo commands above, then `jade check` and `jade fmt --check` over every fixture in `examples/`, then its gates: `compiler/src/scripts/errors.sh`, which holds each rejected-program fixture to its recorded diagnostic; `compiler/src/scripts/golden.sh`, which builds every example and compares its output with the recorded `.expected` file, running prompt examples on a scripted test model so no dovata or GPU is needed; and `compiler/src/scripts/ffi-gate.sh`, which builds and runs a real Rust package wrapping a crates.io crate and the system zlib. Parallel jobs run the tests and gates on macOS, every golden example under AddressSanitizer, a minute of fuzzing `jade check`, and on a pull request a speed comparison against the merge base; `compiler/tests/` runs the `jade` command line end to end and fuzzes its arguments.

Clippy runs without `-D warnings`, so existing warnings do not fail the build. Do not add new ones.

One rule to know before you touch a version. *A version bump ships a release.* Each program releases from its own version: the compiler from `compiler/Cargo.toml`, tagged `v2.0.1`, and dovata from `dovata/Cargo.toml`, tagged `dovata-v3.2.0`. On merge to `main`, each program's CI reads its version, and if no matching tag exists it creates one and starts that program's release build. Only bump a version when you mean to publish it. The details are in [`.github/workflows/README.md`](.github/workflows/README.md).

---

## License

MIT. See [LICENSE](LICENSE).
