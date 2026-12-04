# `compiler/ld/`

## Purpose

ld is the linker `jade build` runs to join a program's objects into a binary: LLD, LLVM's linker, with only its ELF and Mach-O drivers. Release CI builds it from the same static LLD and LLVM libraries as `jade` and ships it as `ld.lld` on Linux and `ld64.lld` on macOS, in `<prefix>/lib/jade/`, where `compiler/src/link/` looks first. It is a separate program so the compiler makes no foreign call into LLD; a build from source uses the `ld.lld` of its own LLVM install instead.

## Dependencies

- LLVM 18 with LLD's static libraries, `liblldELF.a`, `liblldMachO.a` and `liblldCommon.a`: on Debian and Ubuntu from `llvm-18-dev` and `liblld-18-dev`, on macOS from Homebrew's `llvm@18`.
- A C++ compiler, `c++` or the one `CXX` names.

## Files

- `main.cpp`: calls `lld::lldMain` with the ELF and Mach-O drivers, which picks one from the name the program was run as.
- `build.sh`: compiles `main.cpp` and links it statically against an LLVM install's LLD and LLVM libraries, with the flags that install's `llvm-config` gives.

## Build and test

```sh
compiler/ld/build.sh /usr/lib/llvm-18 ld.lld                  # Linux
compiler/ld/build.sh "$(brew --prefix llvm@18)" ld64.lld      # macOS
./ld.lld --version
```

## Who uses it

- `.github/workflows/release.yml`: builds it, packs it into the release tarball as `lib/ld.lld` or `lib/ld64.lld`, and links a program with it before publishing.
- `docs/static/install.sh` and `jade upgrade`: install it in `<prefix>/lib/jade/`.
- `compiler/src/link/`: runs it, through `find_lld`.
