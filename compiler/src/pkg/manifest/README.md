# `compiler/src/pkg/manifest/`

## Purpose

manifest holds the tests of `pkg/manifest.rs`, the edits `jade pkg add` and `remove` make to a project's `jade.toml` through `toml_edit`. Each test writes a `jade.toml` into a fresh directory under the system's temporary directory, edits it, and parses the result back as a `ProjectManifest`.

## Dependencies

- `pkg/manifest.rs`: the module under test, which declares it as `mod tests`.
- [`project/`](../../project/README.md): `ProjectManifest`, which reads each edited file back, and `validate` on its dependency entries.
- `toml`: parses the edited file.

## Files

- `tests.rs`: checks that `add_dependency` writes a source archive, a Rust path package with its package name and a crates.io Rust package, keeps comments and unrelated sections, replaces an existing entry whole, and leaves the file as it was when the same dependency is added again; that `add_entry` carries a declared Rust dependency over with its package name; and that `remove_dependency` deletes the entry, reports one that is absent, drops a `[dependencies]` table it empties and keeps the rest of the file.

## Build and test

```sh
cargo test pkg::
```

## Who uses it

- `cargo test`, and so the Test steps of `.github/workflows/ci.yml`, on Linux and macOS.
