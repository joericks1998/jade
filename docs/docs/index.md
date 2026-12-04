---
id: index
title: Jade Documentation
sidebar_label: Installation
slug: /
---

Jade is an AI-native programming language. A `prompt` is a type, dereferencing it with `?` calls a model, and the type you ask for is a contract the compiler enforces. See [LLM Integration](llm) for the whole story.

Around that idea, Jade is an ordinary general-purpose language.

*Values.* `int`, `float`, `bool`, `str`, `char`, `bytes`, arrays, dicts, and user-defined classes, bound with `let`.

*Control flow.* `if`, `elif`, `else`, `while` and `for` loops, and `try`, `catch`, `raise` for exceptions.

*Functions.* `fn` definitions with `return`, functions passed by name as values, recursion, and decorators. A class holds its methods, and can inherit fields and methods from parents it names.

*Concurrency.* `async fn` and `await`, plus `pipe fn` and `yield` for streams.

*Everything else.* Multi-file `use` imports, f-string interpolation, and the pipe operator `|>`.

The standard library covers math, strings, arrays, dicts, file I/O, time, HTTP, shell commands, environment variables, paths, and random numbers. You import each one with `::` notation, such as `use std::math`. JSON needs no import: `toDict(text)` reads it into a dict, and `toString(d)` writes one.

One compiler runs the language. `jade build` compiles a native binary through LLVM, and `jade run` builds the file and runs that binary. A binary links the C library and nothing else.

A program that dereferences a prompt runs the model on the machine itself, on an NVIDIA GPU under x86-64 Linux or on an Apple Silicon Mac, over memory the [dovata](dovata) process holds. Install dovata with `curl -fsSL https://jadelang.org/dovata/install.sh | sh`, start it with `dovata start`, and add a model with `dovata add <model>`.

## Installation

Jade runs on macOS and Linux. Windows is not supported; see [below](#windows).

### macOS and Linux (recommended)

The fastest way to install Jade is the official install script. Open a terminal and run:

```bash
curl -fsSL https://jadelang.org/install.sh | sh
```

The script works out which prebuilt archive you need, downloads it from the [latest release](https://github.com/joericks1998/jade/releases/latest), verifies its checksum, and installs it to `/usr/local/bin/jade`. Two builds ship: macOS on Apple Silicon, and Linux on x86_64. On an Intel Mac, either run the Apple Silicon build under Rosetta 2 or [build from source](#build-from-source).

The archive holds the one binary. Before Jade 2.0 it also carried runtime archives and inference providers in a `lib/jade` directory; a 2.0 program links the C library alone, through the linker built into `jade`, so there is nothing else to install.

To install somewhere else, set `JADE_INSTALL_DIR` before running the script:

```bash
JADE_INSTALL_DIR=~/.local/bin curl -fsSL https://jadelang.org/install.sh | sh
```

### Windows

Jade does not support Windows. The support code `jade` builds into every program is written against POSIX, and programs are linked for macOS and Linux alone. There is no native Windows build.

Use [WSL2](https://learn.microsoft.com/en-us/windows/wsl/install) and follow the Linux instructions above.

### Build from Source

You need two things installed.

*Rust 1.85 or later.* Install it from [rustup.rs](https://rustup.rs). The crate uses edition 2024, so an older toolchain will not build it.

*LLVM 18.* `jade build` compiles and links in-process rather than shelling out to a separate compiler, so LLVM and its linker, LLD, are build dependencies of the toolchain itself. A released `jade` binary needs nothing installed; only building from source does.

Install LLVM, then point `LLVM_SYS_181_PREFIX` at it. That variable is how the build finds your installation.

```bash
brew install llvm@18                                              # macOS
sudo apt-get install llvm-18-dev libpolly-18-dev libzstd-dev liblld-18-dev   # Debian and Ubuntu

git clone https://github.com/joericks1998/jade
cd jade
export LLVM_SYS_181_PREFIX=/opt/homebrew/opt/llvm@18   # or /usr/lib/llvm-18
cargo build --release
```

The binary lands at `target/release/jade` and works from there. It needs nothing else from the checkout, so you can copy it to another machine on its own.

The repository's own [README](https://github.com/joericks1998/jade#build-from-source) covers the debug build and the extra tools the test suite needs.

### Updating and removing

```bash
jade upgrade      # fetch and install the latest release
jade reinstall    # reinstall the current version, for a damaged installation
jade uninstall    # remove the binary, and any lib/jade an older release left
```

`jade uninstall` prints every path before it removes anything. It leaves `~/.jade` alone, which holds your build cache and anything an older release stored there, unless you pass `--purge`. See the [CLI Reference](cli) for the full flags.

### Verify

```bash
jade --help    # the list of subcommands
jade env       # version, platform, cache, and project
```
