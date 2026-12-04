# `compiler/src/pkg/`

## Purpose

pkg is the package manager behind `jade pkg add`, `remove`, `install`, `update` and `list`: it turns the `[dependencies]` of `jade.toml` into a pinned `jade.lock` and a populated `libs/`, and hands every dependency to import resolution through `resolved_libraries`. A dependency is either a source package, Jade source from a path, a git repository or a `.tar.gz` archive, locked by a hash of its files, or a Rust package, which cargo builds through [`rustpkg/`](../rustpkg/README.md) and which never appears in the lock. There is no registry and no version solving: a source dependency names where it lives, and when two versions are named the higher wins.

## Dependencies

- [`project/`](../project/README.md): `ProjectManifest`, `DependencyEntry`, `LibraryEntry` and the `abi` kinds.
- [`rustpkg/`](../rustpkg/README.md): `rustpkg::dependencies` lists a manifest's Rust packages.
- `reqwest`: `HttpFetcher` downloads archives.
- `sha2`: archive digests and the tree hash a source package is locked by.
- `toml_edit`: edits `jade.toml` without losing its comments and layout.
- `serde`, `toml`: read and write `jade.lock`.
- The `git` and `tar` programs: check out and unpack source packages, for `jade pkg` only.

## Files

- `mod.rs`: `resolve`, `materialize`, `verify_in_sync`, `ensure_ready`, which `jade run` and `jade build` call first, `resolved_libraries`, and `refresh_local` and `verify_local_unchanged`, which re-hash a local `path` package on every install or fail `--locked` when it changed; also `LIBS_DIR`, `ANY_PLATFORM` and `compare_versions`.
- `source.rs`: source packages, their `[package]` section, the tree hash, git checkouts, archive unpacking, installing into `libs/<name>-<version>/`, and the dependencies a package declares, rewritten for the project that adds it.
- `lock.rs`: the `jade.lock` format, `Lockfile`, `LockedPackage` and `LockedArtifact`, with its read and write.
- `fetch.rs`: the `Fetcher` trait every download goes through, so tests run offline against canned responses, `HttpFetcher`, `sha256_hex` and `platform_tag`.
- `manifest.rs`: `add_dependency`, `add_entry` and `remove_dependency`, format-preserving edits to `jade.toml`.
- [`fetch/`](fetch/README.md), [`lock/`](lock/README.md), [`manifest/`](manifest/README.md): each holds the `tests.rs` of the file of the same name.
- `tests.rs`: the package manager's tests, all offline.

## Build and test

```sh
cargo test pkg::
```

## Who uses it

- `cli/pkg.rs`: the `jade pkg` commands.
- `cli/build.rs`: `ensure_ready` before every build, run and test.
- `mir/imports.rs` and `cli/check.rs`: resolve imports against `resolved_libraries`.
