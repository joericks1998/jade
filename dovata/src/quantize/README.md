# `dovata/src/quantize/`

## Purpose

quantize makes a quantized copy of a GGUF, such as BF16 into Q4_K_M, by running llama.cpp's own `llama-quantize`, so the output's block layouts are exactly what the compiler's kernels expect and dovata never reimplements them or links llama.cpp's unstable ABI. It runs only when a caller asks, refuses inputs that are already the type asked for or already quantized, and checks the output's `general.file_type` afterward. The program comes from the pinned build `LLAMA_BUILD`, which `dovata setup` installs into `~/.dovata/llama.cpp`, or from `PATH`, and running it needs the `quantize` feature.

## Dependencies

- `llama-quantize`, from llama.cpp's release build b12110 for macOS arm64 or x86_64 Linux, or from `PATH`: does the quantizing. The Linux build needs glibc 2.34 or newer and GCC's OpenMP library, `libgomp.so.1`.
- `ureq`, behind the `quantize` feature: downloads llama.cpp's archive.
- `sha2`: checks the archive's SHA-256.
- `tar`, the system's: unpacks the archive.
- `load/`: opens the input and the output as a `Model`, and finds split parts with `split_paths`.
- `gguf/`: `fixture.rs` writes its model with `gguf::write`.

## Files

- `mod.rs`: `Ftype`, one variant per `llama_ftype` with its number, spelled and parsed as `llama-quantize` spells them; `QuantSpec`, `QuantReport` and `QuantError`; `default_output`, which names a copy `<stem>.<FTYPE>.gguf` beside the input, or under `models--org--repo/dovata/<commit>/` for an input in a Hugging Face cache; `prepare`, every check that needs no llama.cpp; and the `quantize()` that returns `NotBuilt` with the feature off.
- `exec.rs`: behind the `quantize` feature, `quantize`, which finds or installs `llama-quantize`, runs it with absolute paths, keeps a split model split when `keep_split` is on, copies its log to standard error, quotes the last 20 lines on failure, and checks the output's type.
- `install.rs`: behind the `quantize` feature, `LLAMA_BUILD`, each archive's SHA-256, and `install`, which downloads, checks and unpacks the build in a private directory and renames it into place; `download`, `sha256_hex`, `untar` and `work_dir` are public for `dovata upgrade`.
- `fixture.rs`: test-only; writes a tiny two-layer F32 `llama` model that llama.cpp's loader accepts, whole or as two split parts, and `scratch_dir`, a per-test temporary directory.

## Build and test

```sh
cargo run -p dovata --bin dovata -- setup                  # install llama.cpp's build; the tests that run llama-quantize skip without it
cargo test -p dovata --lib quantize
cargo test -p dovata --lib --no-default-features quantize  # the part that needs no llama.cpp
```

## Who uses it

- `cli/plan.rs`: `dovata plan --quant TYPE` quantizes a fetched model the Hub offers in no such type, into `default_output`, with `--allow-requantize` when given.
- `cli/install.rs`: `dovata setup` installs llama.cpp's build; `dovata upgrade` uses `download`, `sha256_hex`, `work_dir` and `untar` for dovata's own releases.
- `hf_hub/`: names models with `Ftype`, `model_stem` and `split_suffix`, and its tests write models with `fixture`.
- `host/server.rs`: reports a model's file type by its `Ftype` name.
- `.github/workflows/dovata-ci.yml`: runs `dovata setup` before the tests, so the quantize tests run against the llama.cpp the release installs.
