# `compiler/src/pkg/lock/`

## Purpose

lock holds the tests of `pkg/lock.rs`, which reads and writes `jade.lock`, the file that pins each source package of a project. The tests write lock files into fresh directories under the system's temporary directory.

## Dependencies

- `pkg/lock.rs`: the module under test, which declares it as `mod tests`.

## Files

- `tests.rs`: checks that a `Lockfile` survives a write and read with every field and every platform's artifact, that `write` sorts packages by name and gives the same bytes each time, that a missing file reads as `None` while a malformed file or a newer `LOCK_VERSION` is an error naming the file or version, and the helpers `source_path`, `source_url`, `install_dir` and `get`; it has its own `TempDir`, since the crate has no `tempfile` dependency.

## Build and test

```sh
cargo test pkg::
```

## Who uses it

- `cargo test`, and so the Test steps of `.github/workflows/ci.yml`, on Linux and macOS.
