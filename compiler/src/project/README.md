# `compiler/src/project/`

## Purpose

project holds everything about a Jade project, as opposed to a single file: finding the project root, parsing `jade.toml`, and turning a `use` path into a file, a std package or a Rust package. The resolution rules live here once so the build, through `mir/imports.rs`, and the import walk `jade check` runs give the same answer; a `[lib.<name>]` section registers a directory of `.jde` modules under a name anchored at the root, so `use utils.math` works from anywhere in the tree. The package manager reuses that mechanism, returning each dependency as a `LibraryEntry` merged into the `[lib]` map, and a Rust package's entry carries its name in `rust`, which `resolve_library_import` answers with `ImportKind::Rust`.

## Dependencies

- `serde`, `toml`: parse `jade.toml`.
- [`frontend/`](../frontend/README.md): the walk lexes and parses each module to find its own imports.
- [`builtins/`](../builtins/README.md): `is_std_package`, which names the packages compiled into `jade`.

## Files

- `mod.rs`: the manifest types, `ProjectManifest`, `ProjectSection`, `PackageSection`, `ModelSection`, `LibraryEntry`, `DependencyEntry` and `Abi`, whose deserializer refuses the removed `"c"` and `"jade"` kinds; `PackageSection::validate` and `DependencyEntry::validate`, which refuses a missing `abi`; `find_project_root` and `find_project_root_from`, which walk up to a `jade.toml` with a `[project]` or `[package]` section; `load_project`; `prepare_project_entry`, which recognizes the configured project entry, requires a `main` function and adds its call (awaiting it if async) to the program; `find_model_name_from` and `find_model_section_from`, the nearest `[model]` name, `evict` and `save_prompts`; `resolve_library_import`, `resolve_relative_import` and `ambiguous_bare_import`; and `find_test_files` for `jade test`.
- `imports.rs`: `resolve_import`, the one answer to what a `use` names, as an `ImportTarget`; `walk_imports`, which resolves every import reachable from a file and returns the first one it cannot, with its span; `reachable_jade_modules`, the same walk keeping the modules it visits; and `program_import_paths`.
- `tests.rs`: resolution tests and import-walk tests for missing modules, breakage several levels down, cycles and per-module directories.

## Build and test

```sh
cargo test project::
./compiler/src/scripts/golden.sh   # builds examples/imports/ among the rest
```

## Who uses it

- `mir/imports.rs`: resolves each `use` at compile time.
- `cli/check.rs`: `walk_imports`.
- `cli/build.rs`: the project root and entry file, and `reachable_jade_modules` to hold a `[package]`'s `sources` to what its entry imports.
- `cli/run.rs`, `cli/test.rs`, `cli/env.rs` and `cli/pkg.rs`: find the project root and read its manifest, scripts and test files.
- `build/mod.rs`: the `[model]` name and the `evict` and `save_prompts` settings.
- [`pkg/`](../pkg/README.md) and [`rustpkg/`](../rustpkg/README.md): the manifest and dependency types.
