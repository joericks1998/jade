# `dovata/src/hf_hub/`

## Purpose

hf_hub turns a model source, a local path or a Hugging Face Hub link such as `https://huggingface.co/unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF`, into the paths of exactly one model's GGUF files, every part of a split model, opened together as one `load::Model`. It is the only part of dovata that talks to the network: reading a source, grouping a repo's files into models and choosing one by `Want` are pure functions that always build, and the download is behind the `hf-hub` cargo feature. It never quantizes; a repo that lacks the type asked for is a `NotOffered` error, and the caller decides whether to run `quantize::quantize`.

## Dependencies

- `hf-hub` 0.4.3, with its blocking `ureq` client and no tokio, behind the `hf-hub` feature: lists a repo and downloads into the shared Hugging Face cache.
- `load/`: `Model` opens the parts as one model, and `split_paths` names a local split model's other parts.
- `quantize/`: `Ftype` and the file name helpers read a quantization type from a file name, in `Ftype::ALL`'s precision order.
- `gguf/`: reads `split.count` from a later part's header.
- Environment: `HF_HUB_CACHE`, `HF_HOME`, `XDG_CACHE_HOME`, `HF_TOKEN`, `HUGGING_FACE_HUB_TOKEN` and `HF_TOKEN_PATH` pick the cache and the token, as the Python `huggingface_hub` does. `HF_ENDPOINT` is not read; the server always comes from the link.

## Files

- `mod.rs`: everything but the download. `ModelSource::parse`, `Want`, `levels` to group a repo's files into models, `select` and `select_file` to choose one, `FetchOptions`, `Fetched` and the error types, `fetch`, which handles a local path and hands a Hub source to `fetch.rs`, `offered`, which lists a repo's models without downloading, `fetch_file` for one other file of a repo such as `tokenizer.json`, and the pure readers `card_base_model` and `repo_from_url`.
- `fetch.rs`: the network edge, built only with `hf-hub`. It lists the repo at one commit, gets every part of the chosen model from the cache or the Hub at that commit, checks `general.file_type` against the type the name gave, and works out the cache directory and token.
- `testdata/`: real Hub file lists, one name per line with the repo and commit at the top, that the selection tests run against: unsloth, bartowski, Qwen and TheBloke GGUF repos, and a repo with safetensors only.

## Build and test

```sh
cargo test -p dovata --lib hf_hub                               # the pure tests, no network
cargo test -p dovata --lib -- --ignored fetches_a_small_public_gguf  # downloads about 28 MB
```

## Who uses it

- `host/client.rs`: `Process::add` fetches the model a `dovata add` names.
- `cli/plan.rs`: `dovata plan` calls `offered` and stops to ask for `--quant` when a repo has several models, then calls `fetch`.
- `tokenize/find.rs`: `fetch_file`, `repo_from_url` and `card_base_model` find a model's `tokenizer.json`.
