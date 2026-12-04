# `compiler/src/link/`

## Purpose

link is the last step of `jade build`: it joins the program's object file, the std library's cached objects, a Rust package's staticlib when the program calls one, and the C library into the binary the operating system runs, Mach-O on macOS and ELF on Linux. It runs LLD, LLVM's linker, inside the compiler, so building a program needs no `cc`, no Xcode tools and no development packages; on macOS it writes a stub listing the symbols the objects take from `libSystem`, and for a model the Objective-C runtime and Metal, and on Linux it links against glibc's `libc.so.6`, or musl's loader where there is no glibc. Jade files a program imports are not linked, since `mir/imports.rs` has already merged their source into one program.

## Dependencies

- LLD 18, as `liblldMachO.a` and `liblldELF.a` from the same LLVM install the compiler links: `compiler/build.rs` compiles `lld.cpp` against them.
- [`rustpkg/`](../rustpkg/README.md): `rustpkg::Link`, a Rust package's staticlib and the system libraries rustc names for it.
- Apple's SDK, found with `xcrun`: only for a program that calls a Rust package on macOS.
- compiler-rt's static ASan runtime, from `libclang-rt-18-dev` or the archive `JADE_ASAN_RUNTIME` names, and glibc's `libc_nonshared.a`: only for a `JADE_SANITIZE=address` build on Linux.

## Files

- `mod.rs`: `link`, which puts the program's object first, since it defines the state the cached library objects declare, then runs LLD; the macOS stubs, the search for the C library on Linux, the Rust packages' system libraries and the ASan runtime; and its tests.
- `lld.cpp`: the C entry point into LLD's Mach-O and ELF drivers, which picks the driver from `argv[0]`, collects what LLD prints and runs one link at a time; the only C++ in the compiler.

## Build and test

```sh
cargo test link::
```

## Who uses it

- `build::binary`: links the objects codegen wrote, and links again when a link with a cached object fails.
