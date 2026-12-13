# `compiler/src/codegen/libcache/`

## Purpose

libcache is the cache of compiled std library instances that `jade build` keeps under `~/.jade/lib/<version>/<triple>/`, where an instance is one library function at one set of argument types. An instance whose types are all built in, and which calls only instances like it, is compiled once per machine into an object stored under the SHA-256 of the compiler's version, the target, the pipeline and the instance's IR as bitcode, and every later build that needs it links the same object; a small one is copied into each caller instead, and the rest compile with the program. The program's module defines, once, the mutable state and class-dependent functions those objects only declare, and any failure before linking falls back to building the program in one module. A program that runs a model also keeps its inference code here, as one object that an edit to the program leaves alone.

## Dependencies

- `sha2`: each object's key, and the `jade.lib.` symbol taken from an instance's label.
- `inkwell`: a module, context and target machine per instance, built on up to 8 threads.
- [`../func/`](../func/README.md): `lower`, for each instance's functions.
- [`src/mir/`](../../mir/README.md): the program's functions, and `Func::library`, which marks a library instance.
- [`src/rustpkg/`](../../rustpkg/README.md): `jade_home`, under which `default_root` puts `lib`.

## Files

- `mod.rs`: the cache. `objects` builds each instance's module, computes its key, links a hit or writes a miss with `write_atomic`, builds the program's module with what the library modules declared, and returns the objects with a `Report`; `default_root` is `~/.jade/lib`.
- `plan.rs`: `LibPlan`, which decides whether each function compiles with the program, gets a cached object, goes in the inference module, or is copied into each caller, and gives each cached instance its symbol.
- `shared.rs`: `Cx::state` and `Cx::shared_fn`, through which every piece of mutable state and every class-dependent support function is made, and `Cx::define_exports`, which defines in the program what the library objects declared.
- `tests.rs`: builds and runs real programs, each with a cache root of its own under the system's temp directory, to check hits, copies, demotion, concurrent builds, damaged objects and that every key is stable.

## Build and test

```sh
cargo test codegen::libcache
HOME=$(mktemp -d) ./compiler/src/scripts/golden.sh   # every example from a cold cache
```

## Who uses it

- `../mod.rs`: `objects` calls `libcache::objects` when given a cache root, and builds the program's module from `LibPlan`.
- Every file in codegen that makes a global or a class-dependent function: goes through `Cx::state` or `Cx::shared_fn`.
- `../infer/nvidia/kernels.rs`: `write_atomic`, to keep the kernels' object.
- `src/build/mod.rs`: `binary` reads the `Report`, links without the cache when a cached object does not link, and warns about the directory.
- `src/cli/build.rs`: `default_root`, as `codegen::default_lib_cache`.
