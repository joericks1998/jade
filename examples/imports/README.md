# `examples/imports/`

## Purpose

The fixtures for `use`: a sibling file, a class from another file, a directory registered as a library in `jade.toml`, a source package, and the imports `jade check` must refuse. The check runs each fixture by its path, so a `use` resolves from the file that wrote it, and `project_lib/` carries its own `jade.toml` so that a build reading the project root from the wrong place fails.

## Dependencies

- `jade`: checks, builds and runs the fixtures.
- `compiler/src/project/`: reads `jade.toml`, the project root and `use` paths, under test.

## Files

- `basic/basic.jde`, `basic.expected`: imports the sibling `math_lib.jde`, with its own `math_lib.expected`, by module name and calls its functions.
- `class_methods/class_methods.jde`, `class_methods.expected`: uses `shapes::Point` as a parameter type and checks the imported class defaults and methods; `shapes.expected` beside it.
- `project_lib/`: `jade.toml`, with a `[lib]` entry, `app/project_lib.jde` and `app/project_lib.expected`, which reach `shared/units.jde`, with `shared/units.expected`, outside the importing file's directory.
- `source_package/`: `app/` imports the source package in `geometry/`; `app/jade.toml`, `app/jade.lock`, `app/source_package.jde` and `app/source_package.expected`, `app/not_exported_error.jde` and `app/not_exported_error.stderr`, which calls a function `geometry/jade.toml`'s `exports` leaves out, and `geometry/geometry.jde`, `geometry/shapes.jde` and their `.expected` files.
- `missing_error/missing_error.jde`, `missing_error.stderr`: refuses a module that does not exist.
- `std_hooks_error.jde`, `std_hooks_error.stderr`: refuses `std::__sys`, the hook package the std library calls into, as an undefined name.

## Build and test

```sh
./target/debug/jade run examples/imports/basic/basic.jde
./compiler/src/scripts/golden.sh   # each example's output matches its .expected file
./compiler/src/scripts/errors.sh   # each rejected program keeps its recorded error
```

## Who uses it

- `compiler/src/scripts/golden.sh` and `errors.sh`: hold each fixture to its `.expected` or `.stderr`.
- CI and `cargo test`: check, format-check and fuzz every fixture, as [`examples/README.md`](../README.md) lists; `every_example_matches_its_expected_check_result` in `compiler/src/cli/check.rs` checks each one by path.
