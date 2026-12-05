# `dovata/src/cli/`

## Purpose

cli is `dovata`, the package's command-line program and the one place in dovata that prints for a person; the library returns values and these files parse arguments and format them. `dovata start`, `add`, `remove`, `status`, `check` and `kill` run the dovata process and the models in it, `dovata host` is that process itself, `dovata machine` reports this machine's memory and GPUs, `dovata plan` places a model's tensors in memory, or with a held model's name prints the plan dovata made for it, and `dovata setup` and `upgrade` install the llama.cpp build dovata quantizes with, huge pages on Linux, and newer dovata releases. A bad or incomplete command line exits with 2 and a command that fails exits with 1.

## Dependencies

- `host/`: starts, signals and reads the dovata process, maps models for `check`, and turns on huge pages for `setup huge-pages`.
- `machine/` and `target/`: this machine's memory, GPUs and use, and the planner target built from them.
- `hf_hub/`, `load/`, `layout/`, `quantize/`, `tokenize/` and `memplan/`: get, quantize and open a model, find and check its tokenizer, and plan it.
- `quantize::install`: the download, checksum and unpacking that `setup` and `upgrade` share with installing llama.cpp.
- The `machine`, `host` and `quantize` cargo features, all on by default: the binary requires them.
- `stty` and a terminal with an alternate screen: the full screen of `dovata machine watch`.
- `sudo`: only when `upgrade` cannot write the install directory, and for `setup huge-pages`.

## Files

- `main.rs`: dispatches to each command, prints the help and the version, points a held model's name given as the command to `dovata plan` and `dovata status`, and holds what they share: `Fail`, which picks the exit code, `out`, which stops quietly when standard output is closed, and size formatting and parsing.
- `host.rs`: `dovata start`, `add`, `remove`, `status`, `check`, `kill` and the hidden `host`, with the status text, the byte-for-byte weight comparison `check` makes, and the lines `machine usage` and `watch` show for the process.
- `machine.rs`: `dovata machine info`, `usage`, `watch` and `target`, with `watch`'s full screen and its line mode for a file or pipe.
- `plan.rs`: `dovata plan`: getting and, when `--quant` asks, quantizing the model, finding its tokenizer, building the target, and the plan's summary or `--json`; for the name of a model the process holds, that model's plan as the process keeps it. `dovata add` reuses its parsing, its model download and its tokenizer search.
- `install.rs`: `dovata setup`, `setup huge-pages` and `upgrade`: installing the pinned llama.cpp build, finding the newest `dovata-v*` release and replacing the programs, with sudo when it must.

## Build and test

```sh
cargo test -p dovata
cargo test -p dovata --test host-process   # starts the real program, adds a model, maps it, stops it
cargo run -p dovata --bin dovata -- machine info
cargo run -p dovata --bin dovata -- plan /path/to/model.gguf
cargo run -p dovata --bin dovata -- start
cargo run -p dovata --bin dovata -- add https://huggingface.co/unsloth/Qwen3-0.6B-GGUF --quant Q4_K_M
cargo run -p dovata --bin dovata -- status
cargo run -p dovata --bin dovata -- kill
```

## Who uses it

- People at a terminal.
- `host/client.rs`: `host::start` runs this program as `dovata host`, found on `PATH` or through `DOVATA_PROGRAM`.
- `host/process_test.rs`: the `host-process` test runs the built program.
- `dovata/install.sh`: runs `dovata setup`, and `sudo dovata setup huge-pages` on Linux.
- `dovata-ci.yml`: runs `dovata setup`, `--version`, `machine info` and `machine target` on each runner.
- `dovata-release.yml`: builds and ships the program, and checks `dovata --version` against the release tag.
