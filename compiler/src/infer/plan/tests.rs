use super::*;
use dovata::host::{FORMAT, HeldFile, HeldRegion, Holds, ModelInfo, State};
use dovata::target::{RegionKind, Target};
use serde_json::json;
use std::path::PathBuf;

/// Purpose: This function fills in the fields of a plan entry a test leaves
/// out, so each test writes only the ones it is about.
fn full(mut e: serde_json::Value) -> serde_json::Value {
    let defaults = json!({"bytes": 0, "align": 1, "source": {"kind": "none"}, "live": null});
    for (k, v) in defaults.as_object().unwrap() {
        if e.get(k).is_none() {
            e[k] = v.clone();
        }
    }
    e
}

/// Purpose: This function builds a tiny plan: token embeddings, a norm and the
/// logits, with the inputs a step fills and a three-token tokenizer.
fn plan(ops: serde_json::Value, extra_entries: Vec<serde_json::Value>) -> Plan {
    let entry =
        |name: &str, kind: &str, ty: i64, dims: serde_json::Value, region: i64, offset: i64| {
            json!({"tensor": name, "role": {"kind": kind}, "ggml_type": ty, "dims": dims,
               "region": region, "offset": offset})
        };
    let mut entries = vec![
        entry("token_embd.weight", "weight", 0, json!([4, 3]), 0, 0),
        entry("inp_tokens", "input", 26, json!([8]), 1, 0),
        entry("inp_pos", "input", 26, json!([8]), 1, 64),
        entry("inp_k_idxs", "input", 27, json!([8]), 1, 128),
        entry("inp_v_idxs", "input", 27, json!([8]), 1, 256),
        entry("inp_out_ids", "input", 26, json!([1]), 1, 1024),
        entry("inpL", "scratch", 0, json!([4, 8]), 1, 2048),
        entry("result_output", "output", 0, json!([3]), 1, 4096),
    ];
    entries.extend(extra_entries);
    let entries: Vec<serde_json::Value> = entries.into_iter().map(full).collect();
    let definition = json!({
        "normalizer": {"type": "NFC"},
        "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
            {"type": "Split", "pattern": {"Regex": "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"}},
            {"type": "ByteLevel", "use_regex": false}]},
        "model": {"vocab": {"a": 0, "b": 1, "ab": 2}, "merges": ["a b"]},
        "added_tokens": [{"id": 3, "content": "<|endoftext|>"}],
    });
    let v = json!({
        "schema_version": 3,
        "target": {"kind": "apple", "unified_bytes": 1 << 30, "max_buffer_bytes": 1 << 29, "page_bytes": 16384},
        "site": "metal",
        "model": {"architecture": "llama", "parts": []},
        "regions": [
            {"id": 0, "kind": "mmap", "backing": {"kind": "file", "part": 0, "file_start": 16384}, "bytes": 64, "align": 32},
            {"id": 1, "kind": "unified", "backing": {"kind": "alloc"}, "bytes": 8192, "align": 16384},
        ],
        "entries": entries,
        "totals": {"mapped": 0, "allocated": {}},
        "notes": [],
        "step": {"arch": "llama", "n_layer": 1,
                 "options": {"n_tokens": 8, "n_ctx": 16, "n_outputs": 1, "kv_k": "f16", "kv_v": "f16"},
                 "outputs": ["result_output"], "ops": ops},
        "tokenizer": {"kind": "gpt2", "tokens": 4, "embedding_rows": 4, "bos": null, "eos": null,
                      "stop": [2], "sha256": "", "definition": definition.to_string()},
        "table_hash": "abc",
    });
    serde_json::from_value(v).expect("a plan the tests build reads as one")
}

/// Purpose: This function builds dovata's record of the tiny plan's model: a
/// window of its file, and the shared memory object the allocation is in.
fn held() -> HeldModel {
    HeldModel {
        format: FORMAT,
        name: "m".into(),
        added_unix: 0,
        state: State::Ready,
        model: ModelInfo { name: None, architecture: "llama".into(), file_type: None },
        target: Target::Apple {
            unified_bytes: 1 << 30,
            max_buffer_bytes: 1 << 29,
            page_bytes: 16384,
        },
        table_hash: "abc".into(),
        files: vec![HeldFile {
            path: PathBuf::from("/models/m.gguf"),
            bytes: 32768,
            modified_sec: 1_700_000_000,
            modified_nsec: 7,
        }],
        regions: vec![
            HeldRegion {
                id: 0,
                kind: RegionKind::Mmap,
                holds: vec![Holds::Weights],
                open: Open::File { part: 0 },
                offset: 16384,
                bytes: 64,
                align: 32,
                writable: false,
                reserved: false,
            },
            HeldRegion {
                id: 1,
                kind: RegionKind::Unified,
                holds: vec![Holds::Step],
                open: Open::Shared { name: "/dovata.0123456789abcdef.1".into() },
                offset: 0,
                bytes: 8192,
                align: 16384,
                writable: true,
                reserved: true,
            },
        ],
        tokenizer: None,
        record: None,
    }
}

/// Purpose: This function reads a test's plan with the tiny model's record.
fn read_test(p: &Plan) -> Result<InferPlan, String> {
    read(&held(), p, Path::new("/run/models/m/clients"))
}

#[test]
fn a_plan_becomes_op_records_and_tables() {
    let p = plan(
        json!([{"op": "get_rows", "inputs": ["token_embd.weight", "inp_tokens"], "outputs": ["inpL"], "params": {}},
               {"op": "reshape", "inputs": ["inpL"], "outputs": ["inpL"], "params": {}}]),
        Vec::new(),
    );
    let r = read_test(&p).unwrap();
    assert_eq!(r.ops.len(), 1, "a reshape moves nothing, so it launches nothing");
    let rec = &r.ops[0];
    assert_eq!(rec[0], 0);
    // The embeddings' second dimension is the vocabulary, not tokens.
    assert_eq!(rec[1 + 11], -1);
    // The destination's tokens are its outer dimension.
    assert_eq!(rec[1 + 4 * 12 + 11], 1);
    assert_eq!(r.tokens, Addr { region: 1, offset: 0 });
    assert_eq!(r.n_vocab, 3);
    assert_eq!(r.pieces, "a\nb\nab\n<|endoftext|>\n");
    assert_eq!(r.vocabulary.merged, vec![2], "`a b` makes token 2");
    assert_eq!(r.added, "3 <|endoftext|>\n");
    assert_eq!(r.split, 1);
    assert_eq!(r.stops, vec![2, 3], "<|endoftext|> ends a raw completion too");

    // Each region is opened by the name dovata's record gives.
    assert_eq!(r.clients, "/run/models/m/clients");
    let file = &r.regions[0];
    assert_eq!(
        (file.name.as_str(), file.shared, file.offset, file.bytes, file.writable),
        ("/models/m.gguf", false, 16384, 64, false)
    );
    assert_eq!((file.file_bytes, file.modified_sec, file.modified_nsec), (32768, 1_700_000_000, 7));
    let shared = &r.regions[1];
    assert_eq!(
        (shared.name.as_str(), shared.shared, shared.bytes, shared.writable),
        ("/dovata.0123456789abcdef.1", true, 8192, true)
    );
}

#[test]
fn an_nvidia_gpu_reads_weights_that_do_not_fit_from_host_memory() {
    let p = plan(json!([]), Vec::new());
    let vram = Open::Vram {
        device: "0000:01:00.0".into(),
        socket: "/run/pools/0123456789abcdef.vram".into(),
    };
    let mut spilled = held();
    spilled.regions[0].open = Open::Shared { name: "/dovata.0123456789abcdef.0".into() };
    spilled.regions[0].kind = RegionKind::Host;
    spilled.regions[1].open = vram.clone();
    spilled.regions[1].kind = RegionKind::Vram;
    let r = read(&spilled, &p, Path::new("/run/models/m/clients")).unwrap();
    assert_eq!(r.gpu, Gpu::Nvidia);
    let host = &r.regions[0];
    assert!(host.shared && host.vram_socket.is_none() && !host.writable, "{host:?}");
    assert_eq!(r.regions[1].device, "0000:01:00.0");
    assert_eq!(r.regions[1].vram_socket.as_deref(), Some("/run/pools/0123456789abcdef.vram"));

    let mut filed = held();
    filed.regions[1].open = vram;
    let e = read(&filed, &p, Path::new("/c")).unwrap_err();
    assert!(e.contains("model file"), "{e}");
}

#[test]
fn a_cache_an_older_dovata_left_untaken_in_ram_is_refused() {
    let mut p = plan(json!([]), Vec::new());
    p.target = dovata::target::Target::cuda(1 << 30, 1 << 30);
    let mut old = held();
    old.regions[0].open = Open::Vram {
        device: "0000:01:00.0".into(),
        socket: "/run/pools/0123456789abcdef.vram".into(),
    };
    old.regions[0].kind = RegionKind::Vram;
    old.regions[1].kind = RegionKind::Host;
    assert!(read(&old, &p, Path::new("/c")).is_ok());
    old.regions[1].reserved = false;
    let e = read(&old, &p, Path::new("/c")).unwrap_err();
    assert!(e.contains("dovata upgrade"), "{e}");
}

#[test]
fn vram_an_older_dovata_shares_by_ipc_handle_is_refused() {
    let mut p = plan(json!([]), Vec::new());
    p.target = dovata::target::Target::cuda(1 << 30, 1 << 30);
    let mut old = held();
    old.regions[0].open = Open::Vram { device: "0000:01:00.0".into(), socket: "".into() };
    old.regions[0].kind = RegionKind::Vram;
    let e = read(&old, &p, Path::new("/c")).unwrap_err();
    assert!(e.contains("dovata upgrade"), "{e}");
}

#[test]
fn a_record_that_disagrees_with_its_plan_is_refused() {
    let p = plan(json!([]), Vec::new());
    let mut other = held();
    other.table_hash = "another".into();
    let e = read(&other, &p, Path::new("/c")).unwrap_err();
    assert!(e.contains("disagree") && e.contains("add the model to dovata again"), "{e}");
    let mut short = held();
    short.regions.pop();
    assert!(read(&short, &p, Path::new("/c")).is_err());
}

#[test]
fn what_the_kernels_cannot_run_is_named() {
    let p = plan(
        json!([{"op": "ssm_conv", "inputs": ["inpL"], "outputs": ["inpL"], "params": {}}]),
        Vec::new(),
    );
    assert!(read_test(&p).unwrap_err().contains("ssm_conv"));

    let rot = json!({"tensor": "attn_inp_k_rot", "role": {"kind": "input"}, "ggml_type": 0,
                     "dims": [64, 64], "region": 1, "offset": 8192});
    let p = plan(json!([]), vec![rot]);
    assert!(read_test(&p).unwrap_err().contains("attn_inp_k_rot"));
}

#[test]
fn rope_parameters_ride_in_the_record() {
    let pos_rope = json!([{"op": "rope", "inputs": ["inpL", "inp_pos"], "outputs": ["inpL"],
        "params": {"freq_base": 10000.0, "freq_scale": 1.0, "attn_factor": 1.0, "ext_factor": 0.0,
                   "n_dims": 4, "mode": 2}}]);
    let r = read_test(&plan(pos_rope, Vec::new())).unwrap();
    let rec = &r.ops[0];
    assert_eq!(f32::from_bits((rec[61] & 0xffff_ffff) as u32), 10000.0);
    assert_eq!(rec[65], 4);
    assert_eq!(rec[66], 2);
}

#[test]
fn row_kernels_give_each_output_a_simd_group() {
    let p = plan(
        json!([{"op": "rms_norm", "inputs": ["inpL"], "outputs": ["inpL"], "params": {"eps": 1e-6}},
               {"op": "mul_mat", "inputs": ["token_embd.weight", "inpL"], "outputs": ["inpL"], "params": {}},
               {"op": "add", "inputs": ["inpL", "inpL"], "outputs": ["inpL"], "params": {}}]),
        Vec::new(),
    );
    let r = read_test(&p).unwrap();
    let widths: Vec<i64> = r.ops.iter().map(|rec| rec[74]).collect();
    assert_eq!(widths, vec![threads::GROUP, threads::GROUP, 1]);
    // A mul_mat over many tokens runs as tiles, through a kernel the step picks.
    assert_eq!(r.ops[1][73], threads::MAT);
    assert_eq!(KERNELS[MUL_MM as usize], "k_mul_mm");
}

#[test]
fn a_mul_mat_by_quantized_values_is_refused() {
    let q = json!({"tensor": "blk.0.q", "role": {"kind": "weight"}, "ggml_type": 8,
                   "dims": [32, 4], "region": 0, "offset": 64});
    let p = plan(
        json!([{"op": "mul_mat", "inputs": ["token_embd.weight", "blk.0.q"], "outputs": ["inpL"], "params": {}}]),
        vec![q],
    );
    let e = read_test(&p).unwrap_err();
    assert!(e.contains("mul_mat inpL") && e.contains("blk.0.q"), "{e}");
}

#[test]
fn attention_over_a_quantized_cache_is_refused() {
    let tensor = |name: &str, ty: i64, dims: serde_json::Value, offset: i64| {
        json!({"tensor": name, "role": {"kind": "kv"}, "ggml_type": ty, "dims": dims,
               "region": 1, "offset": offset})
    };
    let entries = vec![
        tensor("q", 0, json!([64, 8, 2]), 8192),
        tensor("k", 8, json!([64, 16, 2]), 16384),
        tensor("v", 1, json!([64, 16, 2]), 24576),
    ];
    let p = plan(
        json!([{"op": "flash_attn_ext", "inputs": ["q", "k", "v", "inp_pos"],
                "outputs": ["inpL"], "params": {"scale": 0.125, "chunk": 0}}]),
        entries,
    );
    let e = read_test(&p).unwrap_err();
    assert!(e.contains("KV cache of ggml type 8") && e.contains("f16 cache"), "{e}");
}

/// Attention that sees only part of the cells before a token, as llama4's
/// chunked layers do, is not what the kernels compute.
#[test]
fn attention_in_chunks_is_refused() {
    let tensor = |name: &str, ty: i64, dims: serde_json::Value, offset: i64| {
        json!({"tensor": name, "role": {"kind": "kv"}, "ggml_type": ty, "dims": dims,
               "region": 1, "offset": offset})
    };
    let entries = vec![
        tensor("q", 0, json!([64, 8, 2]), 8192),
        tensor("k", 1, json!([64, 16, 2]), 16384),
        tensor("v", 1, json!([64, 16, 2]), 24576),
    ];
    let p = plan(
        json!([{"op": "flash_attn_ext", "inputs": ["q", "k", "v", "inp_pos"],
                "outputs": ["inpL"], "params": {"scale": 0.125, "chunk": 8192}}]),
        entries,
    );
    let e = read_test(&p).unwrap_err();
    assert!(e.contains("does not see every cell"), "{e}");
}

/// A plan an earlier dovata made is refused before anything in it is read.
#[test]
fn a_plan_of_another_version_is_refused() {
    let mut p = plan(json!([]), Vec::new());
    p.schema_version = 2;
    let e = read_test(&p).unwrap_err();
    assert!(e.contains("plan version 2") && e.contains("add it again"), "{e}");
}

/// A prompt piped through stages compiles end to end against a plan: the
/// prelude's `reply_pieces` generator, the copy of it whose `yield` calls the
/// stages, and `__infer.next`, which gives one token per call, all checked by
/// LLVM's verifier. Nothing runs, so no model or dovata process is needed.
#[test]
fn a_piped_prompt_compiles_against_a_plan() {
    let p = plan(
        json!([{"op": "get_rows", "inputs": ["token_embd.weight", "inp_tokens"], "outputs": ["inpL"], "params": {}}]),
        Vec::new(),
    );
    let plan = read_test(&p).unwrap();
    let src = "prompt p = \"hi\"\npipe fn shout(src) { for s in src { yield s.upper() } }\n\
               ?p |> shout |> print\nprint(toInt(?p))\nprint(?p)\n";
    let tokens = crate::frontend::lexer::tokenize(src).unwrap();
    let program = crate::frontend::parser::parse(tokens).unwrap();
    let mut tree = crate::typechecker::resolve::resolve(program).unwrap();
    crate::typechecker::resolve::fill_struct_literal_defaults(&mut tree).unwrap();
    tree.stmts = crate::infer::rewrite::inject(tree.stmts).unwrap();
    let typed = crate::typechecker::infer::check_program(&tree).unwrap();
    let mut mir = crate::mir::lower_program(&tree, &typed).unwrap();
    mir.infer = Some(plan);
    let ir = crate::codegen::ir(&mir).unwrap();
    assert!(ir.contains("jade.infer.next.body"), "the token step is in the program");
    // The chain is fused into main: no copy of the generator is made for it.
    assert!(!ir.contains("piped in main"), "the pipe is one loop in main");
}

#[test]
fn the_expert_ops_become_records() {
    let t = |name: &str, kind: &str, ty: i64, dims: serde_json::Value, offset: i64| {
        json!({"tensor": name, "role": {"kind": kind}, "ggml_type": ty, "dims": dims,
               "region": 1, "offset": offset})
    };
    let entries = vec![
        t("exps", "scratch", 0, json!([4, 2, 3]), 0),
        t("probs", "scratch", 0, json!([3, 8]), 256),
        t("order", "scratch", 26, json!([3, 8]), 512),
        t("ids", "scratch", 26, json!([2, 8]), 768),
        t("moe_in", "scratch", 0, json!([4, 1, 8]), 1024),
        t("up", "scratch", 0, json!([2, 2, 8]), 2048),
    ];
    let p = plan(
        json!([{"op": "soft_max", "inputs": ["probs"], "outputs": ["probs"], "params": {"scale": 1.0, "max_bias": 0.0}},
               {"op": "argsort", "inputs": ["probs"], "outputs": ["order"], "params": {"order": 1}},
               {"op": "sum_rows", "inputs": ["probs"], "outputs": ["probs"], "params": {}},
               {"op": "clamp", "inputs": ["probs"], "outputs": ["probs"], "params": {"min": 0.5, "max": f64::MAX}},
               {"op": "div", "inputs": ["probs", "probs"], "outputs": ["probs"], "params": {}},
               {"op": "mul_mat_id", "inputs": ["exps", "moe_in", "ids"], "outputs": ["up"], "params": {}}]),
        entries,
    );
    let r = read_test(&p).unwrap();
    let names: Vec<&str> = r.ops.iter().map(|rec| KERNELS[rec[0] as usize]).collect();
    assert_eq!(
        names,
        ["k_soft_max", "k_argsort", "k_sum_rows", "k_clamp", "k_div", "k_mul_mat_id"]
    );
    assert_eq!(r.ops[1][65], 1, "argsort's order rides in int 0");
    assert_eq!(f32::from_bits((r.ops[3][61] & 0xffff_ffff) as u32), 0.5);
    let id = &r.ops[5];
    assert_eq!((id[73], id[74]), (threads::MAT_ID, threads::GROUP));
    // The ids and the destination count tokens in their outer dimension, so a
    // step of fewer tokens picks experts for fewer.
    assert_eq!(id[1 + 2 * 12 + 11], 1);
    assert_eq!(id[1 + 4 * 12 + 11], 2);
    assert_eq!(KERNELS[MUL_MM_ID as usize], "k_mul_mm_id");
}

#[test]
fn expert_ops_the_kernels_cannot_run_are_refused() {
    let t = |name: &str, ty: i64, dims: serde_json::Value, offset: i64| {
        json!({"tensor": name, "role": {"kind": "scratch"}, "ggml_type": ty, "dims": dims,
               "region": 1, "offset": offset})
    };
    let base = vec![
        t("exps", 0, json!([4, 2, 3]), 0),
        t("probs", 0, json!([3, 8]), 256),
        t("ids", 26, json!([2, 8]), 768),
        t("ids64", 27, json!([2, 8]), 768),
        t("moe_in", 0, json!([4, 1, 8]), 1024),
        t("up", 0, json!([2, 2, 8]), 2048),
    ];
    let e = read_test(&plan(
        json!([{"op": "soft_max", "inputs": ["probs", "inp_pos"], "outputs": ["probs"], "params": {}}]),
        base.clone(),
    ))
    .unwrap_err();
    assert!(e.contains("soft_max probs") && e.contains("mask"), "{e}");
    let e = read_test(&plan(
        json!([{"op": "mul_mat_id", "inputs": ["exps", "moe_in", "ids64"], "outputs": ["up"], "params": {}}]),
        base,
    ))
    .unwrap_err();
    assert!(e.contains("mul_mat_id up") && e.contains("i32"), "{e}");
}

/// A program that installs a `dovata::kv` handler and catches `ContextFull`
/// compiles against a plan: the library, the prelude's dispatch through its
/// private `_raise`, and the runtime's slide buffer, checked by LLVM's
/// verifier. Nothing runs.
#[test]
fn a_kv_handler_compiles_against_a_plan() {
    let p = plan(
        json!([{"op": "get_rows", "inputs": ["token_embd.weight", "inp_tokens"], "outputs": ["inpL"], "params": {}}]),
        Vec::new(),
    );
    let plan = read_test(&p).unwrap();
    let src = "use dovata::kv\n\
               fn on_full(sig) {\n    kv.slide(4, sig.held / 2)\n    return kv.RESUME\n}\n\
               kv.handle(kv.FULL, on_full)\n\
               prompt p = \"hi\"\n\
               try {\n    print(?p)\n} catch ContextFull e {\n    print(e.partial)\n}\n\
               print(kv.held() + kv.capacity())\nkv.clear()\n";
    let tokens = crate::frontend::lexer::tokenize(src).unwrap();
    let program = crate::frontend::parser::parse(tokens).unwrap();
    let mut tree = crate::typechecker::resolve::resolve(program).unwrap();
    crate::typechecker::resolve::fill_struct_literal_defaults(&mut tree).unwrap();
    tree.stmts = crate::mir::imports::namespace_program(tree.stmts).unwrap();
    tree.stmts = crate::stdlib::dedupe(crate::infer::rewrite::inject(tree.stmts).unwrap());
    let typed = crate::typechecker::infer::check_program(&tree).unwrap();
    let mut mir = crate::mir::lower_program(&tree, &typed).unwrap();
    mir.infer = Some(plan);
    let ir = crate::codegen::ir(&mir).unwrap();
    assert!(ir.contains("jade.infer.kv.locked"), "the cache's operations are in the program");
    assert!(ir.contains("jade.infer.slides"), "so is the slide buffer");
}

/// A program cannot reach `dovata::kv`'s private functions, which only the
/// prelude calls.
#[test]
fn a_program_cannot_raise_a_kv_signal_itself() {
    let src = "use dovata::kv\nprint(kv._raise(kv.FULL, 1, 1, \"\"))\n";
    let tokens = crate::frontend::lexer::tokenize(src).unwrap();
    let program = crate::frontend::parser::parse(tokens).unwrap();
    let mut tree = crate::typechecker::resolve::resolve(program).unwrap();
    // The import pass leaves the private name out of what `kv` reaches, so the
    // checker refuses it.
    tree.stmts = crate::mir::imports::namespace_program(tree.stmts).unwrap();
    assert!(crate::typechecker::infer::check_program(&tree).is_err());
}

/// A view of the KV cache has cells, not tokens, even when the cache is
/// exactly as long as a step: its record names no token axis, so the program
/// never shrinks it to the step's count. Attention read only that many cells
/// when it did, and the model wrote nonsense.
#[test]
fn a_view_of_the_cache_has_no_token_axis_when_the_cache_is_a_step_long() {
    let p = plan(
        json!([{"op": "get_rows", "inputs": ["k_view", "inp_tokens"], "outputs": ["inpL"], "params": {}}]),
        vec![
            json!({"tensor": "cache_k_l0", "role": {"kind": "kv"}, "ggml_type": 0, "dims": [4, 8], "region": 1, "offset": 0}),
            json!({"tensor": "k_view", "role": {"kind": "view", "of": "cache_k_l0", "byte_offset": 0, "nb": [4, 16, 128, 128]},
                   "ggml_type": 0, "dims": [4, 8], "region": 1, "offset": 0}),
        ],
    );
    let r = read_test(&p).unwrap();
    assert_eq!(r.n_tokens, 8, "the cache's 8 cells are a step's 8 tokens");
    assert_eq!(r.ops[0][1 + 11], -1, "the view of the cache names no token axis");
    assert_eq!(r.ops[0][1 + 4 * 12 + 11], 1, "the destination still does");
}

/// A llama cache of one row of roped keys per cell can slide in place: the
/// plan finds each layer's K and V, and K's rope, with its attention factor
/// taken out. Another architecture, or a quantized cache, reads the rest
/// again instead.
/// Purpose: This function builds the entries of a one-layer KV cache and the
/// key a rope turns, for the sliding tests.
///
/// Inputs:
/// - `ty`: the ggml type of the K cache.
///
/// Outputs: the entries.
fn slide_cache(ty: i64) -> Vec<serde_json::Value> {
    vec![
        json!({"tensor": "cache_k_l0", "role": {"kind": "kv"}, "ggml_type": ty, "dims": [8, 16], "region": 1, "offset": 0}),
        json!({"tensor": "cache_v_l0", "role": {"kind": "kv"}, "ggml_type": 1, "dims": [8, 16], "region": 1, "offset": 256}),
        json!({"tensor": "k_cur", "role": {"kind": "scratch"}, "ggml_type": 0, "dims": [4, 2, 8], "region": 1, "offset": 512}),
        json!({"tensor": "k_roped", "role": {"kind": "scratch"}, "ggml_type": 0, "dims": [4, 2, 8], "region": 1, "offset": 768}),
    ]
}

#[test]
fn a_plain_cache_can_slide_in_place() {
    let rope = json!({"op": "rope", "inputs": ["k_cur", "inp_pos"], "outputs": ["k_roped"],
        "params": {"freq_base": 1000000.0, "freq_scale": 1.0, "attn_factor": 2.0, "ext_factor": 0.0, "n_dims": 4, "mode": 2}});
    let r = read_test(&plan(json!([rope.clone()]), slide_cache(1))).unwrap();
    let s = r.shift.expect("a llama cache can slide");
    assert_eq!((s.head_dim, s.n_head_kv, s.n_dims, s.mode), (4, 2, 4, 2));
    assert_eq!(s.layers.len(), 1);
    assert_eq!((s.layers[0].k_row, s.layers[0].v_row, s.layers[0].k_type), (16, 16, 1));
    assert_eq!(s.layers[0].v, Addr { region: 1, offset: 256 });
    assert_eq!(
        (s.floats[1] & 0xffff_ffff) as u32,
        1.0f32.to_bits(),
        "the attention factor is not applied again"
    );

    let mut other = plan(json!([rope]), slide_cache(8));
    assert!(read_test(&other).unwrap().shift.is_none(), "a q8_0 cache does not slide in place");
    other = plan(json!([]), slide_cache(1));
    other.step.as_mut().unwrap().arch = "deepseek2".into();
    assert!(read_test(&other).unwrap().shift.is_none(), "nor does a compressed one");
}

/// On Apple's GPU a slide turns the kept keys back on the CPU, over unified
/// memory: a program that slides compiles the host rope and the cell copy a
/// slide inside a page takes, checked by LLVM's verifier.
#[test]
fn a_slide_on_apple_compiles_the_host_rope() {
    let rope = json!({"op": "rope", "inputs": ["k_cur", "inp_pos"], "outputs": ["k_roped"],
        "params": {"freq_base": 1000000.0, "freq_scale": 1.0, "attn_factor": 1.0, "ext_factor": 0.0, "n_dims": 4, "mode": 2}});
    let extra = vec![
        json!({"tensor": "cache_k_l0", "role": {"kind": "kv"}, "ggml_type": 1, "dims": [8, 16], "region": 1, "offset": 0}),
        json!({"tensor": "cache_v_l0", "role": {"kind": "kv"}, "ggml_type": 1, "dims": [8, 16], "region": 1, "offset": 256}),
        json!({"tensor": "k_cur", "role": {"kind": "scratch"}, "ggml_type": 0, "dims": [4, 2, 8], "region": 1, "offset": 512}),
        json!({"tensor": "k_roped", "role": {"kind": "scratch"}, "ggml_type": 0, "dims": [4, 2, 8], "region": 1, "offset": 768}),
    ];
    let plan = read_test(&plan(json!([rope]), extra)).unwrap();
    assert!(plan.shift.is_some());
    let src = "use dovata::kv\n\
               fn on_full(sig) {\n    kv.slide(4, sig.held / 2)\n    return kv.RESUME\n}\n\
               kv.handle(kv.FULL, on_full)\nprompt p = \"hi\"\nprint(?p)\n";
    let tokens = crate::frontend::lexer::tokenize(src).unwrap();
    let program = crate::frontend::parser::parse(tokens).unwrap();
    let mut tree = crate::typechecker::resolve::resolve(program).unwrap();
    crate::typechecker::resolve::fill_struct_literal_defaults(&mut tree).unwrap();
    tree.stmts = crate::mir::imports::namespace_program(tree.stmts).unwrap();
    tree.stmts = crate::stdlib::dedupe(crate::infer::rewrite::inject(tree.stmts).unwrap());
    let typed = crate::typechecker::infer::check_program(&tree).unwrap();
    let mut mir = crate::mir::lower_program(&tree, &typed).unwrap();
    mir.infer = Some(plan);
    let ir = crate::codegen::ir(&mir).unwrap();
    assert!(ir.contains("jade.infer.rope"), "the host rope is in the program");
    assert!(ir.contains("jade.infer.cells_copy"), "so is the cell copy");
    assert!(ir.contains("jade.infer.page_copy"), "and the swap file's page copy");
}

/// The layout a step of one token's matmul takes on NVIDIA, for Qwen3 0.6B's
/// and 14B's shapes, is the fastest `bench_mul_mat_layouts` measured on an
/// RTX 3090, or within a tenth of it.
#[test]
fn a_one_token_matmul_takes_the_layout_its_shape_wants() {
    use super::mv_layout;
    // (K, M) and the layout.
    let cases = [
        ((1024, 1024), (4, 1)),
        ((1024, 3072), (4, 1)),
        ((2048, 1024), (4, 2)),
        ((3072, 1024), (8, 4)),
        ((1024, 151936), (8, 1)),
        ((5120, 5120), (8, 2)),
        ((5120, 1024), (8, 4)),
        ((5120, 17408), (8, 1)),
        ((17408, 5120), (8, 2)),
        ((5120, 151936), (8, 1)),
    ];
    for ((k, m), want) in cases {
        assert_eq!(mv_layout(k, m), want, "K {k}, M {m}");
    }
}

/// Purpose: This function reads a test's plan as a model held on an NVIDIA
/// GPU: the weights in host memory, the step's tensors in VRAM.
fn read_nvidia(p: &Plan) -> Result<InferPlan, String> {
    let mut h = held();
    h.regions[0].open = Open::Shared { name: "/dovata.0123456789abcdef.0".into() };
    h.regions[0].kind = RegionKind::Host;
    h.regions[1].open = Open::Vram {
        device: "0000:01:00.0".into(),
        socket: "/run/pools/0123456789abcdef.vram".into(),
    };
    h.regions[1].kind = RegionKind::Vram;
    read(&h, p, Path::new("/c"))
}

#[test]
fn on_nvidia_a_norm_takes_in_the_add_before_it_and_the_weight_after_it() {
    let e = |name: &str, kind: &str, dims: serde_json::Value, region: i64, offset: i64| {
        json!({"tensor": name, "role": {"kind": kind}, "ggml_type": 0, "dims": dims,
               "region": region, "offset": offset})
    };
    let extra = vec![
        e("norm.weight", "weight", json!([4]), 0, 48),
        e("res", "scratch", json!([4, 8]), 1, 2304),
        e("sum", "scratch", json!([4, 8]), 1, 2560),
        e("normed", "scratch", json!([4, 8]), 1, 2816),
        e("out", "scratch", json!([4, 8]), 1, 3072),
        e("next", "scratch", json!([4, 8]), 1, 3328),
    ];
    let op = |op: &str, inputs: serde_json::Value, output: &str| json!({"op": op, "inputs": inputs, "outputs": [output], "params": {"eps": 1e-6}});
    // A block's norm, then a later residual add that reads the sum again.
    let ops = json!([
        op("add", json!(["inpL", "res"]), "sum"),
        op("rms_norm", json!(["sum"]), "normed"),
        op("mul", json!(["normed", "norm.weight"]), "out"),
        op("add", json!(["out", "sum"]), "next"),
    ]);
    let r = read_nvidia(&plan(ops.clone(), extra.clone())).unwrap();
    assert_eq!(r.ops.len(), 2, "add, norm and mul are one launch");
    let norm = &r.ops[0];
    assert_eq!(norm[0], NORM);
    let at = |slot: usize| (norm[1 + slot * 12], norm[1 + slot * 12 + 1]);
    assert_eq!(at(0), (1, 2048), "src0, the add's first source");
    assert_eq!(at(1), (0, 48), "src1, the weight");
    assert_eq!(at(2), (1, 2304), "src2, the add's second source");
    assert_eq!(at(3), (1, 2560), "src3, the sum, which the last add reads");
    assert_eq!(at(4), (1, 3072), "the mul's destination");
    assert_eq!(norm[74], 32, "a block of one warp for a row of four");
    assert_eq!(r.ops[1][0], 3);

    // Apple's kernels run each op as it is.
    let apple = read_test(&plan(ops, extra.clone())).unwrap();
    assert_eq!(apple.ops.len(), 4);

    // A norm whose output another op reads too keeps its mul.
    let ops = json!([
        op("rms_norm", json!(["inpL"]), "normed"),
        op("mul", json!(["normed", "norm.weight"]), "out"),
        op("add", json!(["out", "normed"]), "next"),
    ]);
    let r = read_nvidia(&plan(ops, extra)).unwrap();
    assert_eq!(r.ops.iter().map(|o| o[0]).collect::<Vec<_>>(), vec![NORM, 2, 3]);
    assert_eq!(r.ops[0][1 + 12], -1, "no weight");
}

/// The plan may reuse an op's source for the next op's result. A folded norm
/// reads both, every row at once, so a result a few rows into a source must
/// keep the ops apart.
#[test]
fn a_norm_is_not_folded_over_a_source_it_would_overwrite() {
    let e = |name: &str, kind: &str, dims: serde_json::Value, region: i64, offset: i64| {
        json!({"tensor": name, "role": {"kind": kind}, "ggml_type": 0, "dims": dims,
               "region": region, "offset": offset})
    };
    let op = |op: &str, inputs: serde_json::Value, output: &str| json!({"op": op, "inputs": inputs, "outputs": [output], "params": {"eps": 1e-6}});
    let ops = json!([
        op("add", json!(["inpL", "res"]), "sum"),
        op("rms_norm", json!(["sum"]), "normed"),
        op("mul", json!(["normed", "norm.weight"]), "out"),
        op("add", json!(["out", "sum"]), "next"),
    ]);
    let kernels = |out: i64| {
        let extra = vec![
            e("norm.weight", "weight", json!([4]), 0, 48),
            e("res", "scratch", json!([4, 8]), 1, 2304),
            e("sum", "scratch", json!([4, 8]), 1, 2560),
            e("normed", "scratch", json!([4, 8]), 1, 2816),
            e("out", "scratch", json!([4, 8]), 1, out),
            e("next", "scratch", json!([4, 8]), 1, 3328),
        ];
        let r = read_nvidia(&plan(ops.clone(), extra)).unwrap();
        r.ops.iter().map(|o| o[0]).collect::<Vec<_>>()
    };
    // `res` is the 128 bytes from 2304.
    assert_eq!(kernels(2304 + 128), vec![NORM, 3], "after the source");
    assert_eq!(kernels(2304), vec![NORM, 3], "each row over its own source");
    assert_eq!(kernels(2304 + 16), vec![3, NORM, 3], "a row over the next source");
    assert_eq!(kernels(2304 - 16), vec![3, NORM, 3], "a row over the last source");
    assert_eq!(kernels(2560 + 64), vec![NORM, 2, 3], "over the sum: only the mul stays apart");
}

/// Purpose: This function gives a Mamba-2 layer's entries and ops, over a step
/// of 8 tokens, with 6 rows of state.
fn mamba_layer() -> (serde_json::Value, Vec<serde_json::Value>) {
    let mut at = 4096;
    let mut e = |name: &str, kind: &str, ty: i64, dims: serde_json::Value| {
        at += 1 << 20;
        json!({"tensor": name, "role": {"kind": kind}, "ggml_type": ty, "dims": dims,
               "region": 1, "offset": at})
    };
    let extra = vec![
        e("inp_rs", "input", 26, json!([2, 8])),
        e("cache_r_l0", "state", 0, json!([3, 520, 6])),
        e("cache_s_l0", "state", 0, json!([128, 8, 6])),
        e("conv.weight", "weight", 0, json!([4, 520])),
        e("ssm_a", "weight", 0, json!([1, 4])),
        e("dt", "scratch", 0, json!([4, 8])),
        e("xBC", "scratch", 0, json!([520, 8])),
        e("conv", "scratch", 0, json!([520, 8])),
        e("act", "scratch", 0, json!([520, 8])),
        e("y", "scratch", 0, json!([8, 8])),
    ];
    let op = |op: &str, inputs: serde_json::Value, output: &str| json!({"op": op, "inputs": inputs, "outputs": [output], "params": {"n_group": 2}});
    let ops = json!([
        op("ssm_conv", json!(["cache_r_l0", "xBC", "conv.weight", "inp_rs"]), "conv"),
        op("silu", json!(["conv"]), "act"),
        op("ssm_scan", json!(["cache_s_l0", "act", "dt", "ssm_a", "inp_rs"]), "y"),
    ]);
    (ops, extra)
}

#[test]
fn a_mamba_layer_reads_on_nvidia_with_its_rows_of_state() {
    let (ops, extra) = mamba_layer();
    let r = read_nvidia(&plan(ops.clone(), extra.clone())).unwrap();
    let kernels: Vec<&str> = r.ops.iter().map(|o| KERNELS[o[0] as usize]).collect();
    assert_eq!(kernels, ["k_ssm_conv", "k_unary", "k_ssm_scan"]);
    assert_eq!(r.states.map(|s| s.rows), Some(6));
    let scan = &r.ops[2];
    assert_eq!(scan[65], 2, "int 0, the groups");
    assert_eq!((scan[73], scan[74]), (threads::CHANNELS, threads::GROUP), "a warp a channel");
    let axes: Vec<i64> = (0..5).map(|slot| scan[1 + slot * 12 + 11]).collect();
    assert_eq!(axes, [-1, 1, 1, -1, 1], "the state and A do not grow with the step");
    // Apple's kernels have none of these yet.
    let err = read_test(&plan(ops, extra)).unwrap_err();
    assert!(err.contains("`ssm_conv`, which only a program on an NVIDIA GPU runs"), "{err}");
}

#[test]
fn a_mamba_layer_of_another_shape_is_refused() {
    let (ops, extra) = mamba_layer();
    let with = |name: &str, dims: serde_json::Value| {
        let mut extra = extra.clone();
        let e = extra.iter_mut().find(|e| e["tensor"] == name).unwrap();
        e["dims"] = dims;
        read_nvidia(&plan(ops.clone(), extra)).unwrap_err()
    };
    let err = with("conv.weight", json!([5, 520]));
    assert!(err.contains("convolve 5 tokens"), "{err}");
    let err = with("cache_s_l0", json!([64, 8, 6]));
    assert!(err.contains("keep 64 values of state"), "{err}");
    let err = with("cache_r_l0", json!([3, 520, 5]));
    assert!(err.contains("rows"), "{err}");
}

#[test]
fn a_norm_block_has_about_four_values_a_thread() {
    use super::norm_threads;
    assert_eq!(norm_threads(4), 32);
    assert_eq!(norm_threads(128), 32);
    assert_eq!(norm_threads(1024), 256);
    assert_eq!(norm_threads(5120), 1024);
    assert_eq!(norm_threads(8192), 1024);
}

#[test]
fn on_nvidia_each_layers_first_expert_matmul_counts_its_picks() {
    let e = |name: &str, kind: &str, ty: i64, dims: serde_json::Value, region: i64, offset: i64| {
        json!({"tensor": name, "role": {"kind": kind}, "ggml_type": ty, "dims": dims,
               "region": region, "offset": offset})
    };
    // Two layers of 3 experts, 2 picked; each layer's gate, up and down
    // projections read the same picks.
    let mut extra = Vec::new();
    let mut ops = Vec::new();
    for l in 0..2i64 {
        extra.push(e(&format!("picks{l}"), "scratch", 26, json!([2, 8]), 1, 2304 + l * 64));
        for (j, m) in ["gate", "up", "down"].iter().enumerate() {
            let w = format!("{m}{l}.weight");
            extra.push(e(&w, "weight", 0, json!([4, 4, 3]), 0, 0));
            let out = format!("{m}{l}");
            extra.push(e(&out, "scratch", 0, json!([4, 2, 8]), 1, 2560 + (l * 3 + j as i64) * 256));
            ops.push(json!({"op": "mul_mat_id", "inputs": [w, "inpL", format!("picks{l}")],
                            "outputs": [out], "params": {}}));
        }
    }
    let p = plan(json!(ops), extra);
    let r = read_nvidia(&p).unwrap();
    let rows: Vec<i64> = r.ops.iter().map(|o| o[65]).collect();
    assert_eq!(rows, vec![1, 0, 0, 4, 0, 0], "each layer's gate counts, into its row");
    assert_eq!(r.expert_picks, (2, 3));
    assert_eq!(read_test(&p).unwrap().expert_picks, (0, 0), "Apple's kernels count nothing");
}

/// Purpose: This function marks an expert weight entry offloaded: three experts
/// of 64 bytes, most picked first 2, 0, 1, one kept in VRAM.
///
/// Inputs:
/// - `w`: the weight's entry.
///
/// Outputs: the entry, with its bytes and experts.
fn offloaded(mut w: serde_json::Value) -> serde_json::Value {
    w["bytes"] = json!(192);
    w["experts"] = json!({"order": [2, 0, 1], "resident": 1, "stride": 64, "row": 0, "page_at": 0});
    w
}

#[test]
fn on_nvidia_an_offloaded_expert_tensor_is_paged_by_its_layers_picks() {
    let e = |name: &str, kind: &str, ty: i64, dims: serde_json::Value, region: i64, offset: i64| {
        json!({"tensor": name, "role": {"kind": kind}, "ggml_type": ty, "dims": dims,
               "region": region, "offset": offset})
    };
    // Three experts of 64 bytes, whole in host memory, most picked first 2, 0, 1, one
    // kept in VRAM; the gate and up projections share the layer's picks.
    let split =
        |name: &str, offset: i64| offloaded(e(name, "weight", 0, json!([4, 4, 3]), 0, offset));
    let extra = vec![
        split("gate.weight", 0),
        split("up.weight", 192),
        e("down.weight", "weight", 0, json!([4, 4, 3]), 1, 4096),
        e("picks", "scratch", 26, json!([2, 8]), 1, 2304),
        e("g", "scratch", 0, json!([4, 2, 8]), 1, 2560),
        e("u", "scratch", 0, json!([4, 2, 8]), 1, 2816),
        e("d", "scratch", 0, json!([4, 2, 8]), 1, 3072),
    ];
    let op = |w: &str, x: &str, out: &str| json!({"op": "mul_mat_id", "inputs": [w, x, "picks"], "outputs": [out], "params": {}});
    let ops = json!([
        op("gate.weight", "inpL", "g"),
        op("up.weight", "inpL", "u"),
        op("down.weight", "g", "d")
    ]);
    let mut p = plan(ops, extra);
    let older = read_nvidia(&p).unwrap_err();
    assert!(older.to_string().contains("an older dovata"), "{older}");
    let layer = dovata::memplan::PoolLayer {
        layer: 0,
        experts: 3,
        pages: 1,
        at: 0,
        page_bytes: 512,
        tables: 768,
    };
    p.experts = Some(dovata::memplan::ExpertPool {
        region: 1,
        layers: vec![layer],
        pending: 512,
        stages: [65536, 131072],
    });
    let r = read_nvidia(&p).unwrap();
    assert_eq!(r.expert_pool, p.experts);
    let tables: Vec<i64> = r.ops.iter().map(|o| o[66]).collect();
    assert_eq!(
        tables,
        vec![1, 4, 0],
        "gate's table first, up's after its three experts; down is read where it is"
    );
    let t = &r.expert_tensors;
    assert_eq!(t.len(), 2);
    assert_eq!(
        (t[0].host, t[0].stride, t[0].n, t[0].pages),
        (Addr { region: 0, offset: 0 }, 64, 3, 1)
    );
    assert_eq!((t[1].host.offset, t[1].table), (192, 3));
    assert_eq!((t[0].row, t[1].row), (0, 0), "both move with the layer's picks");
    // A step of more tokens stages the layer before its first expert matmul and
    // frees the buffer after its last: ints 2 and 3, the row plus one.
    let marks: Vec<(i64, i64)> = r.ops.iter().map(|o| (o[67], o[68])).collect();
    assert_eq!(marks, vec![(1, 0), (0, 1), (0, 0)]);
}

#[test]
fn a_repacked_q6k_row_takes_its_padded_bytes() {
    assert_eq!(super::row_bytes(1014, 768), Some(640));
    assert_eq!(super::row_bytes(1014, 5120), Some(4208));
    assert_eq!(super::row_bytes(14, 768), None, "q6_K's rows are whole blocks");
    assert_eq!(super::block(1014), Some((256, 210)));
}

#[test]
fn a_plan_with_instances_names_each_ones_regions_and_the_lock_directory() {
    let mut p = plan(json!([]), Vec::new());
    p.regions.push(p.regions[1].clone());
    p.regions[2].id = 2;
    p.instances = vec![dovata::memplan::InstanceRegions { regions: vec![(1, 2)] }];
    let mut h = held();
    let mut copy = h.regions[1].clone();
    copy.id = 2;
    copy.open = Open::Shared { name: "/dovata.0123456789abcdef.2".into() };
    h.regions.push(copy);
    let r = read(&h, &p, Path::new("/run/models/m/clients")).unwrap();
    assert_eq!(r.instances, vec![vec![(1, 2)]], "the second instance uses region 2 for region 1");
    assert_eq!(r.lock_dir, "/run/models/m");
    let one = read_test(&plan(json!([]), Vec::new())).unwrap();
    assert!(one.instances.is_empty());
}

#[test]
fn a_plan_of_several_outputs_marks_the_rows_its_logits_come_from() {
    let entry = |name: &str, dims: serde_json::Value, offset: i64| {
        json!({"tensor": name, "role": {"kind": "scratch"}, "ggml_type": 0, "dims": dims,
               "region": 1, "offset": offset})
    };
    let mut p = plan(
        json!([{"op": "get_rows", "inputs": ["inpL", "inp_out_ids"], "outputs": ["out_rows"], "params": {}}]),
        vec![entry("out_rows", json!([4, 4]), 6144)],
    );
    p.step.as_mut().unwrap().options.n_outputs = 4;
    let r = read_test(&p).unwrap();
    assert_eq!(r.n_outputs, 4);
    let rec = &r.ops[0];
    assert_eq!(rec[1 + 11], 1, "the rows gathered from are the step's tokens");
    assert_eq!(
        rec[1 + 4 * 12 + 11],
        4 + 1,
        "the gathered rows are its outputs, 4 plus the dimension"
    );

    p.step.as_mut().unwrap().options.n_outputs = 8;
    let e = read_test(&p).unwrap_err();
    assert!(e.contains("fewer outputs"), "{e}");
}

#[test]
fn a_program_naming_no_model_runs_the_one_dovata_added_first() {
    let model = |name: &str, added_unix| HeldModel { name: name.into(), added_unix, ..held() };
    let models = vec![model("qwen3-14b", 20), model("qwen3-0.6b", 10), model("llama", 30)];
    assert_eq!(super::first_added(models).unwrap().name, "qwen3-0.6b");
    // Added the same second: the first by name.
    let models = vec![model("b", 10), model("a", 10)];
    assert_eq!(super::first_added(models).unwrap().name, "a");
    assert!(super::first_added(Vec::new()).is_none());
}

/// A plan whose cache is `n_ctx` cells, in pages of `asked` when it was added with
/// `--kv-page`, read.
fn read_window(n_ctx: u32, asked: Option<u64>) -> Result<InferPlan, String> {
    let mut p = plan(json!([]), Vec::new());
    p.step.as_mut().unwrap().options.n_ctx = n_ctx;
    p.kv.page = asked;
    read_test(&p)
}

#[test]
fn any_window_cuts_into_pages_a_program_can_run() {
    let cut = |n: u32| read_window(n, None).map(|r| (r.page, r.n_ctx)).unwrap();
    // A window whole pages tile is kept as it is, in smaller pages if it must be.
    assert_eq!(cut(40960), (256, 40960));
    assert_eq!(cut(1000), (8, 1000));
    assert_eq!(cut(1 << 20), (1024, 1 << 20));
    // One they do not loses the cells past its last whole page.
    assert_eq!(cut(300_000), (512, 299_520));
    assert_eq!(cut(100_001), (256, 99_840));
    for n in (16..600_000).step_by(977) {
        let (page, cells) = cut(n);
        assert!(
            cells / page <= dovata::memplan::record::MAX_PAGES as i64,
            "{n}: {cells} cells in pages of {page}"
        );
        assert_eq!(cells % page, 0, "{n}");
        assert!(i64::from(n) - cells < page, "{n} lost {} cells", i64::from(n) - cells);
    }
}

#[test]
fn a_kv_page_too_small_for_the_window_names_one_that_is_not() {
    let e = read_window(300_000, Some(16)).unwrap_err();
    assert!(e.contains("--kv-page of 512 or more"), "{e}");
    let r = read_window(300_000, Some(1024)).unwrap();
    assert_eq!((r.page, r.n_ctx), (1024, 299_008));
}
