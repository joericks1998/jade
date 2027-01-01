# `compiler/src/`

## Purpose

src is the source of the `jade` package: `lib.rs` is the `jade` library, which holds every stage of the compiler, and `main.rs` is the `jade` binary, a clap definition of the command line that hands each subcommand to a `run_*` function in `cli/`. Each stage, from `frontend/` through `type_inferer/`, `mir/`, `codegen/` and `link/`, is one module folder that `lib.rs` declares, and each built-in package the checker knows, `array`, `bytes`, `core`, `dict`, `future` and `string`, is a top-level module beside them; `lib/` and `dovata/` hold packages written in Jade, which the compiler embeds with `include_str!`.

## Files

- `lib.rs`: declares the library's modules, mounts `lib/` as `stdlib`, and refuses to compile on a non-Unix target.
- `main.rs`: the `jade` command line; it installs `stdio`'s broken pipe hook, then runs the subcommand.
- [`errors/`](errors/README.md) defines source locations and formats compiler diagnostics.
- [`frontend/`](frontend/README.md): the lexer and parser, from source text to `Ir`.
- [`ir/`](ir/README.md) defines one `Ir` for parsing and inference. Declarations stay in source order. The methods `functions()`, `classes()`, `constants()` and `imports()` select declarations without copying them.
- [`type_inferer/`](type_inferer/README.md): the per-file pass and type inference over the merged program.
- [`mir/`](mir/README.md): merges imports and lowers the checked program to MIR, the typed middle layer.
- [`codegen/`](codegen/README.md): MIR to LLVM IR and object files.
- [`link/`](link/README.md): joins the object files into a binary with LLD, run as its own program.
- [`build/`](build/README.md): the driver that runs the stages in order for `jade build`, `run`, `test` and `check`.
- [`infer/`](infer/README.md): compiles a prompt dereference against the plan of a model the dovata process holds.
- [`cli/`](cli/README.md): one module per `jade` subcommand.
- [`cache/`](cache/README.md): the content-addressed store of each file's tree after the per-file pass, under `~/.jade/cache`.
- [`project/`](project/README.md): finds the project root, parses `jade.toml`, and turns a `use` path into a file or package.
- [`pkg/`](pkg/README.md): the package manager behind `jade pkg`.
- [`rustpkg/`](rustpkg/README.md): builds a project's Rust packages with cargo.
- [`builtins/`](builtins/README.md): the registry of packages, primitive methods and arities a program can call without writing them.
- [`core/`](core/README.md): the built-in names a program uses without a `use` line.
- [`array/`](array/README.md), [`bytes/`](bytes/README.md), [`dict/`](dict/README.md), [`string/`](string/README.md), [`future/`](future/README.md): the names of each built-in type's methods and of its `std` package.
- [`lib/`](lib/README.md): the std library written in Jade.
- [`dovata/`](dovata/README.md): the dovata library, the Jade packages a program imports as `use dovata::<name>`.
- [`stdio/`](stdio/README.md): stdout writes that end quietly when the reader closes the pipe.
- [`scripts/`](scripts/README.md): the gates CI runs over the built `jade` binary.

## Build and test

```sh
cargo build
cargo test
cargo clippy --all-targets
cargo fmt -p jade --check
./compiler/src/scripts/errors.sh
./compiler/src/scripts/golden.sh
./compiler/src/scripts/ffi-gate.sh
```

## Who uses it

- `compiler/Cargo.toml`: builds the `jade` library and binary from `lib.rs` and `main.rs`.
- `compiler/tests/`: runs the built `jade` binary end to end.
- `compiler/fuzz/`: calls `jade::cli::check` through the library.
- `.github/workflows/ci.yml`: builds, tests and lints this source, and runs the gates in `scripts/`.
