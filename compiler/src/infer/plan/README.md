# `compiler/src/infer/plan/`

## Purpose

plan holds the tests of `infer/plan.rs`, the reader that turns a dovata plan and the dovata process's record of a model into the `InferPlan` a program is compiled against. The tests build a tiny plan and record by hand, so they need no model file, no GPU and no running dovata process.

## Dependencies

- `infer/plan.rs`: the module under test, which `plan.rs` declares as `mod tests` at its end.
- `dovata`: `dovata::host`'s record types and `dovata::target`'s region kinds, to write the record a test reads.
- `serde_json`: the plan's entries and ops, written as JSON.
- `frontend/`, `type_inferer/`, `infer/rewrite.rs`, `mir/` and `codegen/`: the tests that compile a short prompt program against a plan all the way to LLVM IR.

## Files

- `tests.rs`: checks that `read` turns ops into op records and tables, refuses a record that disagrees with its plan, names any op or input the kernels cannot run, places regions for Apple and for an NVIDIA GPU, keeps offloaded expert tensors in slots, fuses norms on NVIDIA, sizes repacked `q6_K_r` rows through `row_bytes`, and that `first_added` picks the model dovata added first; a few compile a piped prompt or a `dovata::kv` handler to LLVM IR and check the IR.

## Build and test

```sh
cargo test infer::   # these tests, and the model checks in infer/tests.rs when dovata and llama.cpp are there
```

## Who uses it

- `cargo test`, and so the Test steps of `.github/workflows/ci.yml`, which run these tests on Linux and macOS.
