# `compiler/src/rustpkg/`

## Purpose

rustpkg builds a project's Rust packages, the crates named in `jade.toml` with `abi = "rust"` that depend on [`jade-rs`](../../../jade-rs/README.md) and mark functions and structs with `#[jade::export]`, and reads what they export. It writes one `staticlib` crate per project under `~/.jade/rust/<hash>/` with every Rust package as a dependency, so the program links one copy of Rust's standard library, builds it with `cargo rustc --release`, and reads the `jade_meta` records `#[jade::export]` put in the archive. The result is a `Build`: the staticlib and the system libraries to link, and each package's function signatures and struct fields, checked against C's layout rules.

## Dependencies

- cargo, from `CARGO` or `PATH`: builds the generated crate, and `cargo metadata --offline` matches each dependency to its crate.
- `object`: reads the `__jade_meta` or `.jade_meta` section of each object file in the staticlib.
- `serde_json`: the records and cargo's JSON messages.
- `sha2`: the hash of the project's path that names the generated crate.
- [`project/`](../project/README.md): the manifest and its `DependencyEntry` values.
- `jade-rs/src/meta.rs` and `jade-rs/src/c.rs`: the record format, `FORMAT`, and the C forms, which `meta.rs` here must match.

## Files

- `mod.rs`: `build`, `dependencies`, `class_name`, which names the struct `Point` of crate `geo` as `Point$rgeo`, `jade_home`, the `~/.jade` root found from `HOME`, and the `Build`, `Package` and `Link` types.
- `cargo.rs`: writes the generated crate's `Cargo.toml` and `lib.rs` through `write_if_changed`, runs cargo, and reads its output: the staticlib, rustc's `native-static-libs` note, its diagnostics and the dependency to crate map.
- `meta.rs`: `read_library` and `split_records` read the records out of a library, `c_layout` lays a struct out by C's rules, and `check` refuses a struct whose layout disagrees with rustc's or a function whose types have no C form.
- `tests.rs`: tests each step on its own, and builds `examples/ffi/rust_values` once for real.

## Build and test

```sh
cargo test rustpkg::
./compiler/src/scripts/ffi-gate.sh   # a real Rust package builds and runs
```

## Who uses it

- `mir/imports.rs`: calls `build` the first time a `use` names a Rust package, turns each struct into a class and each function into a signature, and passes the `Link` on.
- `type_inferer/infer/native.rs`: turns each exported `Function` into a `NativeSig`.
- `mir/` and [`link/`](../link/README.md): carry the `Link` to the linker, which links the staticlib and its system libraries.
- `cli/pkg.rs`: builds a Rust package when `jade pkg add` adds one.
- [`pkg/`](../pkg/README.md): `dependencies` lists a manifest's Rust packages.
- `codegen/libcache/mod.rs`: `jade_home` locates the std library cache.
