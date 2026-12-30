# `compiler/src/codegen/`

## Purpose

codegen turns a checked program's MIR into LLVM IR, and LLVM optimizes the IR and writes it as object files: the program's own, plus one per std library instance kept in the cache under `~/.jade/lib`, which `src/link/` then joins with the C library into a binary. Every value has a type the compiler knows, so an `int` is an `i64` in a register, a struct is a fixed layout, and what v1 called the runtime is emitted here into each program as internal `jade.*` functions, generated the first time something asks for one through `Cx::support`. A program that runs no model and calls no Rust package links only the C library; `Cx::libc` declares the C functions it uses, and a test pins the list.

## Dependencies

- `inkwell`, with LLVM 18: building the IR, optimizing it with `default<O2>`, and writing objects and assembly.
- `sha2`: the library cache's keys and the `jade.lib.` symbol names of cached instances.
- [`src/mir/`](../mir/README.md): the input, one MIR program.
- [`src/infer/`](../infer/README.md): `infer::plan`, the model's plan a program that dereferences a prompt carries.
- [`src/type_inferer/`](../type_inferer/README.md): type names for error messages and printing.
- [`src/rustpkg/`](../rustpkg/README.md): `jade_home`, the root of the library cache.
- The C library, libc on Linux and libSystem on macOS: every function a compiled program calls outside its own code.

## Files

- `mod.rs`: `Cx`, the module being built, with `support`, `libc` and string literals; builds the program's module, emits the C `main`, makes the target machine, and holds the entry points `ir`, `asm`, `kernels`, `objects` and `default_lib_cache`.
- `start.rs`: `_start` for Linux on x86-64 and AArch64, written into the program as inline assembly so linking needs no C development package.
- `sanitize.rs`: the AddressSanitizer and ThreadSanitizer builds, switched on by `JADE_SANITIZE=address` or `thread`, which skip the library cache so the std library is instrumented too.
- `rustpkg.rs`: calls into a Rust package through its `#[jade::export]` wrapper: each type's C form, building one from a Jade value, reading the result back, freeing it, and raising its error.
- `tests.rs`: builds small programs, runs them and checks their output, including the pinned list of C library functions a program may declare.
- [`func/`](func/README.md): `F`, the builder every function is written in, raising errors, and lowering one MIR function.
- [`memory/`](memory/README.md): each type's layout, and reference counting.
- [`support/`](support/README.md): the support code for strings, bytes, arrays, dicts, comparison, printing, sized numbers and `toDict`.
- [`tasks/`](tasks/README.md): `async fn`, futures, channels, the job queue and its worker threads.
- [`sys/`](sys/README.md): the `__sys` hooks the std library written in Jade calls.
- [`infer/`](infer/README.md): the code a prompt dereference compiles to: the model's tables, its memory, the GPU and the next token.
- [`libcache/`](libcache/README.md): the std library's object cache.

## Build and test

```sh
cargo test codegen::
cargo test codegen::libcache    # the library cache, each test with a cache root of its own
./compiler/src/scripts/golden.sh
HOME=$(mktemp -d) ./compiler/src/scripts/golden.sh   # the same, from a cold cache
./compiler/src/scripts/memcheck.sh                   # every golden example under AddressSanitizer
./compiler/src/scripts/threadcheck.sh                # every golden example under ThreadSanitizer
./target/debug/jade build --emit ir file.jde    # the IR, before optimization, in one module
./target/debug/jade build --emit asm file.jde   # this machine's assembly, optimized, in one module
```

## Who uses it

- `src/build/`: `build::compile` calls `ir`, `asm` and `kernels` for `--emit`, and `objects` for a binary, which it hands to `src/link/`.
- `src/cli/build.rs`: `default_lib_cache` for `jade build`, `jade run` and `jade test`.
- `src/link/`: `sanitize::address` decides whether to link compiler-rt's AddressSanitizer runtime.
- `src/infer/plan/tests.rs`: `ir`, to check the IR a prompt compiles to.
