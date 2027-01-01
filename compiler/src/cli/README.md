# `compiler/src/cli/`

## Purpose

cli holds one module per `jade` subcommand; `src/main.rs` is only the clap definition that parses arguments and calls a `run_*` function here. A command prints its message to stderr and calls `process::exit(1)` on a user error rather than returning a `Result` to `main`. Jade has one engine, the compiler, so `jade run` and `jade test` build into a scratch directory and run the binary, and `jade check` runs everything short of LLVM.

## Dependencies

- [`build/`](../build/README.md): `build`, for every compile, and `would_build`, for `jade check`.
- [`frontend/`](../frontend/README.md) and [`type_inferer/`](../type_inferer/README.md): lexing, parsing and the per-file pass before the driver takes over.
- [`project/`](../project/README.md): the project root, `jade.toml`, the entry file, scripts and `walk_imports`.
- [`pkg/`](../pkg/README.md): `ensure_ready` before a build, and the manifest and lock behind `jade pkg`.
- [`rustpkg/`](../rustpkg/README.md): builds a Rust package when `jade pkg add` adds one.
- [`cache/`](../cache/README.md): the check cache, and its statistics and cleanup.
- [`codegen/`](../codegen/README.md): `default_lib_cache`, the std library's compiled instances under `~/.jade/lib`.
- `reqwest`: `jade upgrade` and `jade reinstall` download a release from GitHub.

## Files

- `run.rs`: `jade run`, which runs the project entry file, a `.jde` file or a `[scripts]` entry, and exits with the binary's status, 128 plus the signal number when a signal killed it.
- `check.rs`: `jade check`, which caches each file's tree by its hash, walks imports without fetching anything, and calls `would_build`; also `check_source` and `check_detached`, the same stages on a string, which the fuzzers call.
- `check_fuzz.rs`: the stable fuzzer in `cargo test`, which checks every example mutated a fixed set of ways, deeply nested input and every file in `compiler/fuzz/regressions/`, and fails on any panic.
- `build.rs`: `jade build` and its `--emit ir`, `mir`, `asm` and `kernels`; `compile_file` and `try_compile_file`, the compile step `run` and `test` share, which calls `pkg::ensure_ready` first; and `check_package_sources`, which holds a `[package]` entry's `sources` list to what it imports.
- `test.rs`: `jade test`, which builds and runs every `test_*.jde` and `*_test.jde` under the project root; a test passes when it exits 0.
- `fmt.rs`: `jade fmt`, which works on source text so comments survive, fixes indentation and trailing whitespace, puts a bare `if`, `elif` or `while` condition in parentheses, and refuses to write a file whose tokens changed otherwise.
- `new.rs`: `jade new` and `jade init`, from the `basic` or `llm` template.
- `pkg.rs`: `jade pkg add`, `remove`, `install`, `update` and `list`; `add` takes a Rust package from a `Cargo.toml` or `--rust`, a Jade source package otherwise, and removes an entry it created when it fails.
- `env.rs`: `jade env`, the version, binary path, platform, cache statistics and project, or `--json`.
- `cache.rs`: `jade cache info` and `jade cache clean`.
- `upgrade.rs`: `jade upgrade`, `jade reinstall` and `jade uninstall`, which replace or remove the toolchain itself, not a project's dependencies.
- `mod.rs`: the module declarations and `format_bytes`.
- `tests.rs`: unit tests of the decisions each command makes before it touches the world, such as formatting, the default output path, the `sources` comparison, the release archive name and what `new` scaffolds.

## Build and test

```sh
cargo test cli::
cargo test --test cli --test cli_fuzz          # the binary, end to end, in compiler/tests/
JADE_BLESS=1 cargo test --test cli help        # rewrite the pinned help text in compiler/tests/cli_help/
./target/debug/jade env                        # quickest smoke test of the binary
```

## Who uses it

- `src/main.rs`: calls a `run_*` function for each subcommand.
- `compiler/fuzz/fuzz_targets/check.rs`: `check::check_detached`.
- `compiler/tests/`: runs the built binary, so every command, from outside the process.
