# `compiler/src/cache/`

## Purpose

cache is a content-addressed store of each file's tree after the per-file pass, kept under `~/.jade/cache`. `jade check` hashes the source file with SHA-256, and on a hit it skips lexing, parsing and the per-file pass and runs the later checks on the cached tree. An entry is used only when both the crate version, `JADE_VERSION`, and the shape of the serialized types, `CACHE_FORMAT_VERSION`, match the ones that wrote it.

## Dependencies

- [`ir/`](../ir/README.md) defines the cached `Ir`. The cache stores declarations and their explicit annotations. Node IDs, expression types and function instances are rebuilt after imports are merged.
- `sha2`: the hash of the file's raw bytes that keys each entry.
- `bincode`: the tree in `ir.bin`.
- `serde`, `serde_json`: each entry's `meta.json`, with its versions, source path and hash.
- [`type_inferer/`](../type_inferer/README.md): the tests run `type_inferer::resolve` to round-trip a tree that pass rewrote.

## Files

- `mod.rs`: `file_hash`, `read_ir_cache` and `write_ir_cache`, `cache_root`, and `list_entries` and `purge_entries` for `jade cache`; also `CACHE_FORMAT_VERSION`, which a change to any serialized shape, or a parser or per-file pass that starts refusing what it accepted, must bump.
- `tests.rs`: the cache tests, which redirect the root with a thread-local override instead of setting `HOME`, and a test that pins `CACHE_FORMAT_VERSION`.

## Build and test

```sh
cargo test cache::
./target/debug/jade cache info
./target/debug/jade cache clean
```

## Who uses it

- `cli/check.rs`: the fast path that reads and writes a file's tree.
- `cli/cache.rs`: `jade cache info` and `jade cache clean`, its statistics and cleanup.
- `cli/env.rs`: `jade env`, which reports the cache root and how many entries are stale.
