# dovata: the JADE OS model memory and inference layout planner

A Rust library the Jade compiler uses at build time. dovata reads a model's GGUF file
and a layout file describing its compute graph, decides where every tensor lives on the
target machine, and quantizes the weights with existing open-source tools. It hands the
compiler a plan: for each tensor, a memory region and a byte offset into it; the step's
ops; and the model's tokenizer. The compiler generates the GPU code from the ops and
calls dovata's tokenizer for the text going in and out, so it never reads the model's
files itself.

dovata is also the process that holds models in memory. `dovata start` starts it, with
no models; `dovata add` loads a model into it, from a file or a Hugging Face link; and
it runs until `dovata kill` stops it. There is one dovata process per user, so every
model's memory is managed in one place. A compiled Jade program maps a model's memory
into itself, every region where its offsets expect it, and runs its own kernels on it.
All of it works the same from the command line and from code. dovata never runs a
model's math.

The first targets are NVIDIA GPUs on Linux, Apple Silicon on macOS, and CPU only.

dovata lives in the Jade repo, beside the compiler, as its own crate and its own
programs. It has its own version, in `dovata/Cargo.toml`, and its own releases, tagged
`dovata-v3.2.0` and so on. It joined the repo at 3.2.0; its history from
`jadeinc/dovata` came with it.

## What changed in 3.0

Up to 2.x, dovata was a runtime: a provider library a running Jade program loaded to do
inference through llama.cpp, with request paths, sampling, a wire protocol, and remote
providers next to it. That code is in the `v2.*` tags.

3.0 moves the work to build time. The work is GPU-bound, and the compiler is what should
emit the machine code, so a runtime engine between the program and the GPU was overhead.
The interface is a Rust crate the compiler takes as a cargo dependency, with no C ABI.

The process came back on 2026-11-03, without the request path. The 2.x daemon took a
message per inference step. The dovata process takes requests only to add and remove
models and to stop, each left in its run directory with a signal; since 3.2.2 nothing
else crosses to it. It writes down where each model's memory is, and a program, or the
Jade compiler building one, reads that and opens the memory itself; the program's
kernels then use that memory directly. The files are dovata's own, read through its
library of the same version, not a protocol other projects implement.

## Where the rewrite stands

The runtime has been removed. dovata now has these parts:

| | |
|---|---|
| [`src/gguf/`](src/gguf/README.md) | GGUF header reader and the `gguf-inspect` CLI: metadata, the tensor index, each tensor's size and file offset, split parts. No llama.cpp. |
| [`src/load/`](src/load/README.md) | preflight, which refuses a file that cannot be planned; `Model`, which treats a split GGUF as one model; the model's shape and KV cost |
| [`src/layout/`](src/layout/README.md) | layouts: each architecture's compute graph as data in ggml's op names, and the binder that resolves one against a model. A built-in layout is one supported architecture. |
| [`src/hf_hub/`](src/hf_hub/README.md) | getting a model: a local path, or one GGUF from the Hugging Face Hub, all parts of a split one. Never quantizes; the code default is the unquantized file. |
| [`src/quantize/`](src/quantize/README.md) | quantizing by running llama.cpp's `llama-quantize` program, only when a program such as the Jade compiler asks, and installing the llama.cpp build that holds it |
| [`src/target/`](src/target/README.md) | the machine a plan is for: its memory, largest GPU buffer and page size, as Apple, CPU or CUDA, and the kinds of memory a region can be |
| [`src/window/`](src/window/README.md) | splits a mapped model file into page-aligned windows no larger than one GPU buffer, so every weight fits in one |
| [`src/arena/`](src/arena/README.md) | packs one step's short-lived tensors into shared memory, reusing bytes between tensors that are never alive together |
| [`src/memplan/`](src/memplan/README.md) | the planner: binds a layout, works out each tensor's lifetime, gives every tensor a region and offset on one target using `window` and `arena`, checks and hashes the result, and carries the step's ops and the tokenizer for the compiler |
| [`src/tokenize/`](src/tokenize/README.md) | the model's tokenizer, as part of its plan: finds and checks the model's `tokenizer.json`, describes it for the plan, and runs it, text to token ids and back, so the compiler never reads a tokenizer itself |
| [`src/moe/`](src/moe/README.md) | MoE expert ranking: which experts each layer uses most |
| [`src/chat_template/`](src/chat_template/README.md) | `dovata-chat-template`, an optional package for Jade users: builds a model's prompt from the chat template in its GGUF. Chat templates are the programmer's to choose, so it is its own crate; dovata never depends on it, and it uses dovata's vocabulary check. |
| [`src/machine/`](src/machine/README.md) | the current machine: its memory, page size, GPUs and their limits, and how memory is used right now |
| [`src/host/`](src/host/README.md) | the dovata process: holds every model added to it, loaded into memory or, on an NVIDIA GPU, into VRAM, checks each fits beside the others, reports how much is resident, and keeps a record in its run directory of where each model's memory is, as file paths, named shared memory and VRAM handles, for programs to open by themselves; requests reach it by signal. And the library calls that start it, read what it holds, add and remove models, map them and stop it |
| [`src/cli/`](src/cli/README.md) | `dovata`, the command line: `dovata start`, `add`, `remove`, `status`, `check` and `kill` run the dovata process and its models, `dovata machine` reports this machine, and `dovata plan` plans a model, downloading or quantizing it first when asked |
| [`src/refback/`](src/refback/README.md) | `refback`, the test-only reference backend: sets up a plan's memory for real and checks every tensor against the model file. Its own crate, never published. |

A model too large for VRAM keeps its KV cache, scratch and as many weights as fit there,
and the GPU reads the other weights from host memory over PCIe. Still to come: CUDA in
`refback`; paging MoE experts into VRAM, which `design/dovata-vram-cache.md` proposes;
and the hybrid
architectures with recurrent state, such as Qwen3.6. The dovata process holds a model in
VRAM since 3.2.3, written on a Mac and still to be tried on an NVIDIA machine.

## Why each capability sits where it does

Every child of `src/` is one capability, named for what it does, and the ones that can
be compiled out sit behind a cargo feature. They are flat rather than nested, because
the grouping that helps a reader is the table above, not a directory tree. A flat tree
invites one question about each directory: why is it here, and not inside a neighbor?

- `load/` is separate from `gguf/` because it is policy. The GGUF reader reports what
  any file says, even a truncated one, and `load/` decides whether that is enough to
  plan from.
- `gguf/` has no dependencies, because it has to run on a laptop against a model no GPU
  has touched. `load::preflight` reads every model through it, and `gguf-inspect`, a
  binary of this package, is its command-line tool.
- `hf_hub/` is a peer of `load/`, not part of it, because it is the one capability that
  talks to the network. Its pure half, which picks the file to download, always builds;
  the download itself is behind the `hf-hub` feature.
- `quantize/` is never called implicitly. Fetching and planning never quantize, so a
  program that wants a smaller model, such as the Jade compiler, calls it directly. The
  quant-type table always builds; running `llama-quantize` is behind the `quantize`
  feature. llama.cpp is not in this repo: dovata installs one pinned build of llama.cpp's
  own release into `~/.dovata/llama.cpp`, and `llama-quantize` is the only part of it
  dovata uses.
- `layout/` is separate from the planner because a layout is the contract with the Jade
  compiler's kernels, and the planner only decides where its tensors live. Each built-in
  layout is one architecture dovata supports.
- `memplan/` is separate from `layout/` because the same layout plans differently on every
  target machine. It hands the compiler an address table of region and offset pairs.
- `target/` is separate from `memplan/` because four capabilities share it: `memplan/`,
  `machine/`, `cli/` and `refback/`. It is not in `machine/` because `machine/` can be
  compiled out, and the planner needs a target in every build.
- `window/` and `arena/` are separate from `memplan/` because each is one packing method,
  a pure function of sizes and offsets that knows nothing about models. The planner
  decides what goes where; `window` decides how a mapped file fits in GPU buffers, and
  `arena` decides how short-lived tensors share bytes.
- `tokenize/` is separate from `memplan/` because the planner places memory and the
  tokenizer runs text; the plan only carries the tokenizer's description and hashes it.
  It is not in `chat_template/` because the tokenizer is part of running the model,
  which the plan describes, while a chat template is the programmer's choice. Running it
  is behind the `tokenize` feature.
- `moe/` is behind the `moe` feature. The planner will use its ranking to decide which
  experts stay resident in VRAM.
- `machine/` is separate from `memplan/` because the planner never reads hardware: the Jade
  compiler may build on one machine for another. `machine` reads only the machine it
  runs on, and `Machine::target` turns that into a planner target when the two are the
  same. Its parsers always build; running the system tools is behind the `machine`
  feature.
- `host/` is separate from `memplan/` because the planner is a pure function the
  compiler calls at build time, and `host` is a running process that maps memory and
  passes it between processes. It is not in `refback/` because `refback` checks a plan
  and is never published, and `host` is what ships. It is behind the `host` feature,
  and its unsafe calls are in two files: `memory.rs` for the system's memory calls and
  `cuda.rs` for NVIDIA's driver, which it opens at run time rather than links, so the
  released program runs on machines without it.
- `cli/` is the one place that prints for a person. The library returns values, and the
  `dovata` program formats them.
- `refback/` is a separate crate because it checks a plan through Metal: it builds
  Metal buffers and runs a shader, which takes Apple's framework and a good deal of
  unsafe code that only a checker needs. `host` maps memory too, but through libc
  and NVIDIA's driver alone, behind its feature, since it is part of what ships.

Outside `src/`:

| | |
|---|---|
| `docs/` | `moe-expert-offload.md`, the design of the 2.x expert pager |

## Building and testing

These run from the repo root, where the workspace is. Each names dovata's package,
because a bare `cargo build` there builds the compiler, which needs LLVM 18. Inside
`dovata/`, cargo picks dovata by itself.

```sh
# The library. Runs anywhere; no model and no GPU. The quantize tests also run
# llama.cpp's llama-quantize, and skip when it is not installed:
# cargo run -p dovata --bin dovata -- setup
cargo test -p dovata

# With every capability compiled out, the check that the boundaries are real
cargo test -p dovata --lib --no-default-features

# Look at a model file
cargo run -p dovata --bin gguf-inspect -- /path/to/model.gguf

# This machine's memory and GPUs, and their use
cargo run -p dovata --bin dovata -- machine info
cargo run -p dovata --bin dovata -- machine watch

# Plan a model for this machine
cargo run -p dovata --bin dovata -- plan /path/to/model.gguf

# Start the dovata process, hold a model in it, look at it, and stop it
cargo run -p dovata --bin dovata -- start
cargo run -p dovata --bin dovata -- add https://huggingface.co/unsloth/Qwen3-0.6B-GGUF --quant Q4_K_M
cargo run -p dovata --bin dovata -- status
cargo run -p dovata --bin dovata -- kill

# The process test: starts the real program, adds a model, maps it, and stops it
cargo test -p dovata --test host-process

# Check a plan on real memory: the CPU, then Metal on a Mac
cargo test -p refback
cargo test -p refback --features metal
```

dovata is pure Rust. One dependency, `ring`, which every download uses for HTTPS,
compiles a little C, so a build needs a C compiler too. Xcode's command line tools
and every Linux distribution's build tools have one.

## Installing

The programs `dovata` and `gguf-inspect` are released for Apple Silicon Macs and for
x86_64 Linux. This installs the newest dovata release into `/usr/local/bin`, from the
same site as the compiler's installer:

```sh
curl -fsSL https://jadelang.org/dovata/install.sh | sh
```

`DOVATA_INSTALL_DIR` picks another directory. The script checks the download against
the release's `checksums.txt` before installing anything, then runs `dovata setup`,
which installs the llama.cpp build dovata quantizes with into `~/.dovata/llama.cpp`.
On Linux it then turns on huge pages for the RAM dovata holds models in, with `sudo
dovata setup huge-pages`, since a GPU reads RAM far better on 2 MB pages than on 4 KB
ones; `dovata start` also turns them on until the next reboot when it may, and `dovata
machine info` says whether they are on. Run it as yourself; it asks for sudo only to write
to the install directory and to turn huge pages on. The file
lives here, as `dovata/install.sh`, and `deploy-docs.yml` copies it to the site.

`dovata upgrade` installs a newer release over the one you have, checked the same way,
and then its llama.cpp build.

Another Rust project can take the library as a cargo dependency on a release tag.
Cargo finds the `dovata` package inside the repo by its name:

```toml
dovata = { git = "https://github.com/joericks1998/jade", tag = "dovata-v3.2.0" }
```

## Releasing

A release is a version bump. Change `version` in `dovata/Cargo.toml`, run
`cargo build -p dovata` so the repo's `Cargo.lock` follows, and merge to `main`. When
`dovata-ci.yml` passes on `main`, it tags `dovata-v<version>` and `dovata-release.yml`
publishes the programs. The compiler's version is separate, so a dovata release does
not release the compiler, and the other way around. The details are in
[`.github/workflows/README.md`](../.github/workflows/README.md).
