# `.github/workflows/`

## Purpose

The workflows test and release the three parts of the repo that ship: `jade`, the compiler, from `compiler/Cargo.toml`'s version with `v*` tags; dovata from `dovata/Cargo.toml`'s with `dovata-v*` tags; and the VS Code extension from `vscode/package.json`'s with `vscode-v*` tags. Each part's CI runs only for changes that can affect it, and on `main` its `tag-release` job pushes a tag when the version has none yet and sends a `repository_dispatch` event that starts the matching release workflow, so a merge that changes no version releases nothing. The compiler's release is the repo's latest GitHub release, because `jade upgrade` and `docs/static/install.sh` read that release's tag as jade's version.

## Dependencies

- GitHub Actions, with GitHub Pages for the docs site and GitHub releases for the programs.
- LLVM 18: every job that builds the compiler, from `apt` on Ubuntu and `brew install llvm@18` on macOS.
- `zlib1g-dev` and `pkg-config`: the FFI gate's Rust package links the system zlib.
- Rust nightly and `cargo-fuzz`: the fuzz jobs.
- Node, `npm` and `@vscode/vsce`: the docs build and the extension's test and package steps.
- `softprops/action-gh-release`: publishes each release, with `make_latest` true only for the compiler.
- The `VSCE_PAT` secret: a Visual Studio Marketplace token for the `joericks` publisher.

## Files

- `ci.yml`: the compiler's CI, for every change but `vscode/` and the parts of dovata the compiler does not link. It builds, tests and lints the compiler and `jade-rs`, checks every example, and runs `errors.sh`, `golden.sh` and `ffi-gate.sh`; beside that it runs the tests and gates on macOS, where it also builds the linker a release ships, `memcheck.sh` under AddressSanitizer, `threadcheck.sh` under ThreadSanitizer, a minute of fuzzing, and on a pull request `bench/compare.py` against the merge base. On `main`, `tag-release` tags `v<version>` and dispatches `release`.
- `release.yml`: builds `jade` and the linker in `compiler/ld/` for Linux x86_64 and Apple Silicon, links a program with them, and publishes them as the latest release, on a `v*` tag, the `release` dispatch or a manual run.
- `dovata-ci.yml`: for changes to `dovata/`, the root `Cargo.toml` or `Cargo.lock`, builds and tests dovata, dovata-chat-template and refback with `--locked` on Ubuntu and macOS, with every feature off, refback on Metal, and clippy. On `main`, `tag-release` tags `dovata-v<version>` and dispatches `release-dovata`.
- `dovata-release.yml`: builds `dovata` and `gguf-inspect` for Linux x86_64 and Apple Silicon, checks that `dovata --version` matches the tag, and publishes them.
- `vscode-ci.yml`: for changes to `vscode/`, `examples/` or the `.jde` files in `compiler/src/`, checks that the extension's JSON files parse, runs `vscode/test/` and packages the extension with `vsce`. On `main`, `tag-release` tags `vscode-v<version>` and dispatches `release-vscode`.
- `vscode-release.yml`: packages the extension, publishes it to the Marketplace and attaches the `.vsix` to a GitHub release.
- `fuzz-nightly.yml`: fuzzes the `check` target in `compiler/fuzz/` for half an hour every night, keeping the corpus in the Actions cache and uploading any crashing input.
- `deploy-docs.yml`: builds `docs/` and publishes it to jadelang.org when `docs/` or `dovata/install.sh` changes on `main`, with `dovata/install.sh` copied in as `/dovata/install.sh`.

## Who uses it

- Pull requests and pushes to `main`: every change runs the CI workflows for the parts it touches.
- `jade upgrade` and `docs/static/install.sh`: download what `release.yml` publishes.
- `dovata upgrade` and `dovata/install.sh`: download what `dovata-release.yml` publishes, taking the newest `dovata-v*` tag.
