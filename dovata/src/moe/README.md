# `dovata/src/moe/`

## Purpose

moe loads and checks the `expert_order` asset of a mixture of experts model: for each layer, its expert ids ordered from most picked to least, which says where a program starts when it decides which experts to keep in VRAM. `placement` turns that asset, when given, and the share of each layer's experts to offload into the planner's `memplan::Experts`. It is behind the `moe` cargo feature, so a build without it shows that nothing else depends on the ranking.

## Dependencies

- `serde_json`: parses the asset, which `ExpertOrder::from_json` walks by hand to check the counts and that each layer is an exact permutation.
- `memplan/`: `placement` returns its `Experts`.

## Files

- `mod.rs`: `ExpertOrder`, with `from_json`, `load`, `flat` and `layer`, and `placement`; with tests.
- `assets/qwen3-coder-30b.expert-order.json`: an asset of 48 layers by 128 experts, made from Qwen3-30B-A3B's routing over 100 prompts; the tests load it.

## Build and test

```sh
cargo test -p dovata
cargo test -p dovata --lib --locked --no-default-features   # every capability compiled out
cargo clippy -p dovata -p dovata-chat-template -p refback --all-targets
```

## Who uses it

- `cli/plan.rs`: `dovata plan` with `--offload-experts` and `--expert-order`.
- `host/server.rs`: `experts_of` places the experts of each model the process adds with an offload share.
