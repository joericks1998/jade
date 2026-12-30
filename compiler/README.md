# `compiler/`

## Purpose

compiler is the `jade` crate: the lexer, parser, type checker, MIR, LLVM code generator, linker, package manager and CLI, written in Rust. Source flows one way through it, from `src/frontend/` to `src/type_inferer/`, `src/mir/`, `src/codegen/` and `src/link/`, and `src/build/` runs those steps in order inside one process, with no build daemon and no system linker. A program `jade build` emits links only the C library, through LLD's `ld.lld` or `ld64.lld`, which a release installs in `<prefix>/lib/jade/`, so a released `jade` needs nothing else installed.

## Dependencies

- LLVM 18, through `inkwell` and `llvm-sys`: `src/codegen/` generates code through it, and `jade build` cannot work without it.
- LLD 18, the `ld.lld` or `ld64.lld` program from the same LLVM install: `src/link/` runs it to link every program, and `build.rs` records the install's `bin/` so a build from source finds it.
- Rust 1.85 or later: the crate uses edition 2024.
- [`dovata/`](../dovata/README.md), with no default features: reads the dovata process's records, which models it holds, where each one's memory is, and its plan.
- `clap`: parses the command line in `src/main.rs`.
- `serde`, `serde_json`, `bincode`: the on-disk cache and the records the compiler reads and writes.
- `toml`, `toml_edit`: reads `jade.toml`, and edits it for `jade add` and `jade remove` without losing comments.
- `sha2`: content hashes for the cache, the package manager and the code generation caches.
- `reqwest`: downloads packages and the release `jade upgrade` installs.
- `object`: reads the `jade_meta` records `#[jade::export]` puts in a Rust package's built library.
- `libloading`: tests load `libcuda.so.1` to run the generated PTX on an NVIDIA GPU when one is present.

## Files

- `Cargo.toml`: the `jade` package, its version and its dependencies; a new version here ships a release.
- `build.rs`: refuses a non-Unix target, and records where LLVM's tools are and a hash of the sources, which the GPU kernels' cached object is found by.
- `rustfmt.toml`: the formatting `cargo fmt -p jade` holds the code to.
- [`src/`](src/README.md): `main.rs`, the `jade` binary's command-line definition, `lib.rs`, the library the binary and the tests use, and one folder per compiler stage or `std` package.
- [`fuzz/`](fuzz/README.md): the cargo-fuzz target for `jade check` and the crashes it found.
- [`ld/`](ld/README.md): the linker a release ships beside `jade`, LLD with only its ELF and Mach-O drivers, and the script that builds it.
- `tests/`: end-to-end tests that run the real `jade` binary in a sandbox: `cli.rs`, `cli_fuzz.rs`, which fuzzes command lines, `saved_prompts.rs`, which restarts programs that save their prompts, `growing_cache.rs`, whose caches start small, `shared_model.rs`, which runs programs at once on one model, `common/`, the sandbox, and `cli_help/`, the recorded help text of each subcommand.

## Build and test

```sh
# LLVM 18
brew install llvm@18                                                         # macOS
sudo apt-get install llvm-18-dev libpolly-18-dev libzstd-dev lld-18         # Debian and Ubuntu
sudo apt-get install zlib1g-dev pkg-config                                   # for the FFI gate's package
export LLVM_SYS_180_PREFIX=/opt/homebrew/opt/llvm@18   # macOS; .cargo/config.toml sets this by default
export LLVM_SYS_180_PREFIX=/usr/lib/llvm-18            # Debian and Ubuntu
export LLVM_SYS_181_PREFIX=/usr/lib/llvm-18            # the name llvm-sys 181 reads

# From the repo root
cargo build                    # debug build, at target/debug/jade
cargo build --release          # at target/release/jade
cargo test
cargo clippy --all-targets
cargo fmt -p jade --check
./compiler/src/scripts/errors.sh
./compiler/src/scripts/golden.sh
./compiler/src/scripts/ffi-gate.sh
./target/debug/jade run examples/strings/fstrings/fstrings.jde   # prints "hello, Jade!"
./target/debug/jade check examples/classes/basic/basic.jde       # prints "ok"
```

## Who uses it

- `.github/workflows/ci.yml`: builds, tests and lints the compiler, runs the gates in `src/scripts/`, the fuzz smoke run, the ASan memory check, the macOS tests and the base against head performance comparison, and tags a release when the version is new.
- `.github/workflows/release.yml`: builds the `jade` binaries for Linux x86_64 and macOS arm64 that a release ships.
- `.github/workflows/fuzz-nightly.yml` and [`fuzz/`](fuzz/README.md): fuzz `jade check` through the `jade` library.
- `bench/compare.py`: compares the programs two `jade` builds produce, and how long they take to build.
- `docs/static/install.sh` and `jade upgrade`: download the released binary.
