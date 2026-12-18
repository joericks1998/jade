//! Author: Joe Ricks
//! File: src/memplan/graph.rs
//! Description: Plans a model from its layout: binds the layout, works out each tensor's
//! lifetime from op order, places every tensor, and puts the ops into the plan.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use super::address::{place_with, Experts, Placement, Plan, PlanError, PlanTensor, Role};
use super::grow::{KV_START, KV_VRAM, SPLIT_CELLS};
use crate::layout::{BindOptions, BoundGraph, Layout, Param, TensorKind};
use crate::load::Model;
use crate::target::Target;
use crate::tokenize::TokenizerPlan;

/// Purpose: This struct holds the forward step a plan's tensors belong to: its ops in
/// run order, by tensor name, so the Jade compiler can generate one kernel per op.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Step {
    /// `general.architecture`.
    pub arch: String,
    /// The step's sizes and KV cache types.
    pub options: BindOptions,
    /// How many times the layout's block ran.
    pub n_layer: u32,
    /// The tensors the program reads after the step, such as `result_output`.
    pub outputs: Vec<String>,
    /// Every op, in run order.
    pub ops: Vec<StepOp>,
    /// What the cache's length, `options.n_ctx`, comes from.
    #[serde(default)]
    pub context: ContextBound,
}

/// Purpose: This enum says what stops a conversation that fills the KV cache, so a program
/// can say which it was (design/dovata-context-limits.md).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ContextBound {
    /// The length the model was trained for.
    #[default]
    Trained,
    /// The user's `--ctx`, or [`DEFAULT_CTX_MOST`] without one, below the trained length.
    User,
    /// The machine's memory, on a target whose cache takes all of its memory when the
    /// model is added.
    Memory,
}

/// Purpose: This struct holds one ggml op of a planned step, with its tensors named as in
/// the plan's address table.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StepOp {
    /// The ggml op in lower case, such as `mul_mat`.
    pub op: String,
    /// Input tensor names, in ggml API argument order.
    pub inputs: Vec<String>,
    /// Output tensor names. Every ggml op has exactly one today.
    pub outputs: Vec<String>,
    /// The layer, for an op of the layout's block.
    pub layer: Option<u32>,
    /// Every parameter as a concrete value, as [`crate::layout::BoundOp`] holds it.
    pub params: BTreeMap<String, Param>,
}

/// Purpose: This function plans a model on one target from its layout.
///
/// Inputs:
/// - `model`: the opened GGUF model.
/// - `layout`: the model's layout, from [`crate::layout::for_model`].
/// - `opts`: the step's sizes and KV cache types.
/// - `target`: the machine to plan for.
/// - `tokenizer`: the model's tokenizer, from [`crate::tokenize::describe`], which the
///   plan carries and its table hash covers. `None` plans without one.
///
/// `opts.n_ctx` of 0 means the model's trained length; see [`plan_to_fit`] for a cache
/// that shrinks to fit.
///
/// Outputs: the [`Plan`] with its step and tokenizer, or a [`PlanError`] saying why the
/// model cannot be bound or placed.
pub fn plan(
    model: &Model,
    layout: &Layout,
    opts: &BindOptions,
    target: &Target,
    tokenizer: Option<&TokenizerPlan>,
) -> Result<Plan, PlanError>
{
    plan_with(model, layout, opts, target, tokenizer, &Placement::default())
}

/// Purpose: This function plans a model as [`plan`] does, with a MoE model's experts
/// placed as `experts` says (see [`super::address::place_with`]).
pub fn plan_with(
    model: &Model,
    layout: &Layout,
    opts: &BindOptions,
    target: &Target,
    tokenizer: Option<&TokenizerPlan>,
    placement: &Placement,
) -> Result<Plan, PlanError>
{
    let opts = BindOptions { n_ctx: context(model, opts.n_ctx)?, ..*opts };
    let graph = layout.bind(model, &opts).map_err(PlanError::Layout)?;
    plan_graph_with(model, &graph, target, tokenizer, placement)
}

/// Cache lengths [`plan_to_fit`] tries are multiples of this many cells.
const CTX_STEP: u32 = 256;

/// Purpose: This function gives the length a model was trained for.
///
/// Inputs:
/// - `model`: the model.
///
/// Outputs: `<arch>.context_length`, or `None` when the model does not give it.
pub fn trained_ctx(
    model: &Model,
) -> Option<u32>
{
    model
        .meta()
        .u64(&format!("{}.context_length", model.architecture()))
        .and_then(|n| u32::try_from(n).ok())
        .filter(|n| *n > 0)
}

/// The longest conversation a model is given room for when the user sets no limit. Most of
/// a longer one's cost is the KV cache's memory, reserved whether a conversation gets there
/// or not. Whole pages of 512 cells.
pub const DEFAULT_CTX_MOST: u32 = 299_520;

/// Purpose: This function gives the most tokens a conversation may hold: the user's limit,
/// or the model's trained length up to [`DEFAULT_CTX_MOST`].
///
/// Inputs:
/// - `model`: the model.
/// - `asked`: the user's limit, 0 for none.
///
/// Outputs: the length, or the error for a limit past the trained length, or for no limit
/// when the model does not give its trained length.
fn context(
    model: &Model,
    asked: u32,
) -> Result<u32, PlanError>
{
    match trained_ctx(model) {
        Some(trained) if asked > trained => Err(PlanError::PastTrainedLength { asked, trained }),
        Some(trained) if asked == 0 => Ok(trained.min(DEFAULT_CTX_MOST)),
        None if asked == 0 => Err(PlanError::NoTrainedLength),
        _ => Ok(asked),
    }
}

/// Purpose: This function plans a model with a KV cache as long as the user's limit,
/// `opts.n_ctx`, or the model's trained length up to [`DEFAULT_CTX_MOST`] when
/// that is 0. On CUDA with host memory a cache that does not fit is an error, for the user to
/// say what goes where. Elsewhere it is the longest multiple of 256 cells that does fit, the plan's notes say so, and [`ContextBound::Memory`] says filling it is running
/// out of memory.
///
/// Inputs:
/// - `model`: the opened GGUF model.
/// - `layout`: the model's layout.
/// - `opts`: the step's sizes and KV cache types; `n_ctx` is the user's limit, 0 for none.
/// - `target`: the machine to plan for.
/// - `tokenizer`: the model's tokenizer, or `None`.
///
/// Outputs: the [`Plan`], or a [`PlanError`] when not even a cache of one step's
/// `n_tokens` cells fits.
pub fn plan_to_fit(
    model: &Model,
    layout: &Layout,
    opts: &BindOptions,
    target: &Target,
    tokenizer: Option<&TokenizerPlan>,
) -> Result<Plan, PlanError>
{
    plan_to_fit_with(model, layout, opts, target, tokenizer, &Placement::default())
}

/// Purpose: This function plans a model as [`plan_to_fit`] does, with a MoE model's
/// experts and instances placed as `placement` says (see [`super::address::place_with`]).
pub fn plan_to_fit_with(
    model: &Model,
    layout: &Layout,
    opts: &BindOptions,
    target: &Target,
    tokenizer: Option<&TokenizerPlan>,
    placement: &Placement,
) -> Result<Plan, PlanError>
{
    let cap = context(model, opts.n_ctx)?;
    // A cache shorter than a step shortens the step: a step writes at most a cache's
    // worth of tokens.
    let n_tokens = opts.n_tokens.min(cap);
    let opts = &BindOptions { n_tokens, n_outputs: opts.n_outputs.min(n_tokens), ..*opts };
    let at = |n: u32| plan_with(model, layout, &BindOptions { n_ctx: n, ..*opts }, target, tokenizer, placement);
    let whole = at(cap);
    let has_ram = matches!(target, Target::Cuda { ram_bytes, .. } if *ram_bytes > 0);
    if let (true, Err(PlanError::DoesNotFitVram { need, have, ram, .. })) = (has_ram, &whole) {
        let step = BindOptions { n_ctx: cap, ..*opts };
        let offload = share_that_fits(model, layout, &step, target, placement);
        return Err(PlanError::DoesNotFitVram { need: *need, have: *have, ram: *ram, offload });
    }
    if has_ram || whole.is_ok() {
        return whole;
    }
    let floor = opts.n_tokens.max(1).min(cap);
    let shortest = at(floor)?;
    // The longest multiple of CTX_STEP in (floor, cap) that fits, or the floor.
    let (mut lo, mut hi) = (floor.div_ceil(CTX_STEP), cap.div_ceil(CTX_STEP));
    let mut best = shortest;
    while lo + 1 < hi {
        let mid = lo + (hi - lo) / 2;
        match at(mid * CTX_STEP) {
            Ok(p) => {
                best = p;
                lo = mid;
            }
            _ => hi = mid,
        }
    }
    let held = best.step.as_ref().map_or(floor, |s| s.options.n_ctx);
    best.notes.push(format!(
        "the KV cache holds {held} tokens, not {cap}, because a longer one does not fit in memory; a conversation \
         that fills it raises OutOfMemory"
    ));
    if let Some(step) = best.step.as_mut() {
        step.context = ContextBound::Memory;
    }
    best.seal(model)?;
    Ok(best)
}

/// Purpose: This function finds the smallest share of a MoE model's experts, in steps of
/// 0.05, that leaves VRAM room for what must be there and what the KV cache starts with,
/// or when none leaves that much, the largest share that fits.
///
/// Inputs: as [`plan_with`], whose plan did not fit.
///
/// Outputs: the share to offload, or `None` when no share fits, as for a dense model.
fn share_that_fits(
    model: &Model,
    layout: &Layout,
    opts: &BindOptions,
    target: &Target,
    placement: &Placement,
) -> Option<f64>
{
    let given = placement.experts.clone().unwrap_or_default();
    let start = placement.kv.start.unwrap_or(KV_START).min(placement.kv.vram.unwrap_or(KV_VRAM));
    let mut fits = None;
    for twentieths in 1..=20 {
        let offload = f64::from(twentieths) / 20.0;
        let experts = Some(Experts { offload, ..given.clone() });
        let tried = Placement { experts, ..placement.clone() };
        let Ok(p) = plan_with(model, layout, opts, target, None, &tried) else { continue };
        fits = Some(offload);
        let Some(split) = p.entries.iter().find_map(|e| e.spill) else { break };
        let kv = p.entries.iter().filter(|e| e.role == Role::Kv);
        let cell: u64 = kv.map(|e| e.bytes / split.cells.max(1)).sum();
        // VRAM's part of a split cache is whole multiples of SPLIT_CELLS.
        let wanted = start / cell.max(1) / SPLIT_CELLS * SPLIT_CELLS;
        if split.cells >= wanted {
            break;
        }
    }
    fits
}

/// Purpose: This function plans an already bound layout on one target.
///
/// Inputs:
/// - `model`: the model the graph was bound to.
/// - `graph`: the bound forward step.
/// - `target`: the machine to plan for.
/// - `tokenizer`: the model's tokenizer, or `None`.
///
/// Outputs: the [`Plan`] with its step and tokenizer, or a [`PlanError`].
pub fn plan_graph(
    model: &Model,
    graph: &BoundGraph,
    target: &Target,
    tokenizer: Option<&TokenizerPlan>,
) -> Result<Plan, PlanError>
{
    plan_graph_with(model, graph, target, tokenizer, &Placement::default())
}

/// Purpose: This function plans a bound layout as [`plan_graph`] does, with a MoE model's
/// experts and instances placed as `placement` says (see [`super::address::place_with`]).
pub fn plan_graph_with(
    model: &Model,
    graph: &BoundGraph,
    target: &Target,
    tokenizer: Option<&TokenizerPlan>,
    placement: &Placement,
) -> Result<Plan, PlanError>
{
    check_weights(model, graph)?;
    let others = tensors_to_place(graph)?;
    let mut plan = place_with(model, &others, target, placement)?;
    let name = |id: &crate::layout::TensorId| graph.tensor(*id).name.clone();
    plan.step = Some(Step {
        arch: graph.arch.clone(),
        options: graph.options,
        n_layer: graph.n_layer,
        outputs: graph.outputs.iter().map(name).collect(),
        ops: graph
            .ops
            .iter()
            .map(|op| StepOp {
                op: op.op.to_owned(),
                inputs: op.inputs.iter().map(name).collect(),
                outputs: op.outputs.iter().map(name).collect(),
                layer: op.layer,
                params: op.params.clone(),
            })
            .collect(),
        context: match trained_ctx(model) {
            Some(trained) if graph.options.n_ctx < trained => ContextBound::User,
            _ => ContextBound::Trained,
        },
    });
    plan.tokenizer = tokenizer.cloned();
    plan.record = super::record::layout(&plan).map_err(PlanError::KvPage)?;
    plan.seal(model)?;
    Ok(plan)
}

/// Purpose: This function checks that a bound graph's weights are the model's tensors, in
/// file order.
///
/// Inputs:
/// - `model`: the model.
/// - `graph`: the graph bound to it.
///
/// Outputs: `Ok(())`, or [`PlanError::Invariant`] when the graph was bound to another
/// model.
fn check_weights(
    model: &Model,
    graph: &BoundGraph,
) -> Result<(), PlanError>
{
    let mismatch = |detail: String| PlanError::Invariant(format!("the bound graph does not match the model: {detail}"));
    if graph.arch != model.architecture() {
        return Err(mismatch(format!("it is for {}, the model is {}", graph.arch, model.architecture())));
    }
    for (i, t) in model.tensors().enumerate() {
        match graph.tensors.get(i) {
            Some(g) if g.name == t.info.name && matches!(g.kind, TensorKind::Weight { .. }) => {}
            _ => return Err(mismatch(format!("tensor {i} should be the weight {}", t.info.name))),
        }
    }
    Ok(())
}

/// Purpose: This function lists a bound graph's non-weight tensors with the role and
/// lifetime the planner needs.
///
/// Inputs:
/// - `graph`: the bound forward step.
///
/// Outputs: one [`PlanTensor`] per input, activation, KV, state and view tensor, in graph
/// order, or [`PlanError::Invariant`] when the graph has more ops than fit in a `u32`.
fn tensors_to_place(
    graph: &BoundGraph,
) -> Result<Vec<PlanTensor>, PlanError>
{
    let n_ops = u32::try_from(graph.ops.len()).map_err(|_| PlanError::Invariant("more than 2^32 ops".into()))?;
    let end = n_ops.saturating_sub(1);

    // A tensor is alive from the first op that touches its memory to the last. A view
    // touches the memory of the tensor it views, so its uses count for that tensor.
    let mut first: Vec<Option<u32>> = vec![None; graph.tensors.len()];
    let mut last: Vec<Option<u32>> = vec![None; graph.tensors.len()];
    for (i, op) in (0u32..).zip(&graph.ops) {
        for id in op.inputs.iter().chain(&op.outputs) {
            let s = graph.storage(*id).index();
            first[s] = Some(first[s].map_or(i, |f| f.min(i)));
            last[s] = Some(last[s].map_or(i, |l| l.max(i)));
        }
    }
    // The program reads the outputs after the step, so their memory stays alive to the
    // end of it.
    let mut is_output = vec![false; graph.tensors.len()];
    for (i, t) in graph.tensors.iter().enumerate() {
        if t.output || graph.outputs.iter().any(|o| o.index() == i) {
            let s = graph.storage(crate::layout::TensorId(i as u32)).index();
            is_output[s] = true;
            last[s] = Some(end);
        }
    }

    let mut out = Vec::new();
    for (i, t) in graph.tensors.iter().enumerate() {
        let role = match &t.kind {
            TensorKind::Weight { .. } => continue,
            TensorKind::Input => Role::Input,
            TensorKind::Activation if is_output[i] => Role::Output,
            TensorKind::Activation => Role::Scratch,
            TensorKind::Kv => Role::Kv,
            TensorKind::State => Role::State,
            TensorKind::View { of, byte_offset, nb } => {
                Role::View { of: graph.tensor(*of).name.clone(), byte_offset: *byte_offset, nb: *nb }
            }
        };
        // Inputs are written before the step starts.
        let first = if role == Role::Input { 0 } else { first[i].unwrap_or(0) };
        out.push(PlanTensor {
            name: t.name.clone(),
            role,
            dims: t.dims.clone(),
            ggml_type: t.ggml_type,
            bytes: t.bytes,
            first,
            last: last[i].unwrap_or(first).max(first),
        });
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layout::testutil::{qwen3moe, Shape, SMALL};
    use crate::layout::{builtin, for_model};
    use crate::load::KvType;
    use crate::target::RegionKind;

    const F16: u32 = 1;

    /// Purpose: This function returns small bind options for the test models.
    ///
    /// Inputs:
    /// - `kv`: the K and V cache type.
    ///
    /// Outputs: the options.
    fn opts(
        kv: KvType,
    ) -> BindOptions
    {
        BindOptions { n_ctx: 256, n_tokens: 8, n_outputs: 1, kv_k: kv, kv_v: kv }
    }

    /// Purpose: This function plans the small synthetic qwen3moe model on one target.
    ///
    /// Inputs:
    /// - `target`: the machine to plan for.
    ///
    /// Outputs: the model, its bound graph and the plan.
    fn small(
        target: &Target,
    ) -> (Model, BoundGraph, Plan)
    {
        let model = qwen3moe(&SMALL, F16, false).model();
        let layout = builtin("qwen3moe").unwrap();
        let graph = layout.bind(&model, &opts(KvType::Q8_0)).unwrap();
        let plan = plan_graph(&model, &graph, target, None).unwrap();
        (model, graph, plan)
    }

    #[test]
    fn every_bound_tensor_gets_one_entry()
    {
        let (_, graph, plan) = small(&Target::apple(1 << 30, 1 << 30));
        assert_eq!(plan.entries.len(), graph.tensors.len());
        for t in &graph.tensors {
            assert!(plan.entry(&t.name).is_some(), "{} has no entry", t.name);
        }
    }

    #[test]
    fn the_step_names_only_planned_tensors()
    {
        let (_, graph, plan) = small(&Target::cpu(1 << 30));
        let step = plan.step.as_ref().unwrap();
        assert_eq!(step.ops.len(), graph.ops.len());
        assert_eq!(step.outputs, ["result_output"]);
        for op in &step.ops {
            for n in op.inputs.iter().chain(&op.outputs) {
                assert!(plan.entry(n).is_some(), "{} reads or writes {n}, which has no entry", op.op);
            }
        }
    }

    #[test]
    fn outputs_live_to_the_end_and_inputs_from_the_start()
    {
        let (_, graph, plan) = small(&Target::cuda(1 << 30, 0));
        let end = u32::try_from(graph.ops.len() - 1).unwrap();
        let out = plan.entry("result_output").unwrap();
        assert_eq!(out.role, Role::Output);
        assert_eq!(out.live.unwrap().1, end);
        let tokens = plan.entry("inp_tokens").unwrap();
        assert_eq!(tokens.live.unwrap().0, 0);
    }

    #[test]
    fn kv_is_persistent_and_scratch_reuses_memory()
    {
        let (_, graph, plan) = small(&Target::apple(1 << 30, 1 << 30));
        let kv = plan.entries.iter().filter(|e| e.role == Role::Kv).count();
        assert_eq!(kv, 2 * graph.n_layer as usize);
        assert!(plan.entries.iter().filter(|e| e.role == Role::Kv).all(|e| e.live.is_none()));
        let scratch: u64 = plan.entries.iter().filter(|e| matches!(e.role, Role::Scratch | Role::Input | Role::Output)).map(|e| e.bytes).sum();
        let arena = plan.regions.last().unwrap();
        assert_eq!(arena.kind, RegionKind::Unified);
        assert!(arena.bytes < scratch / 2, "arena {} for {} bytes of step tensors", arena.bytes, scratch);
    }

    #[test]
    fn the_record_of_the_cache_is_laid_out_part_after_part()
    {
        let model = qwen3moe(&SMALL, F16, false).model();
        let layout = builtin("qwen3moe").unwrap();
        let o = BindOptions { n_ctx: 4096, ..opts(KvType::F16) };
        let p = plan(&model, &layout, &o, &Target::cpu(1 << 40), None).unwrap();
        let r = p.record.expect("a model with a cache has a record");
        assert_eq!((r.page, r.n_ctx, r.vram_pages, r.pool_pages, r.rows), (256, 4096, 16, 16, 0));
        assert_eq!(r.disk_pages, 16, "a swap file as large as the cache by default");
        let row: u64 = p.entries.iter().filter(|e| e.role == Role::Kv).map(|e| e.bytes / 4096).sum();
        assert_eq!(r.page_bytes, row * 256);
        let parts = [r.refs, r.twins, r.ids, r.row_heads, r.row_ids, r.conversations];
        assert!(parts.windows(2).all(|w| w[0] <= w[1]), "{parts:?}");
        assert_eq!(r.ids - r.twins, r.pool_pages);
        assert_eq!(r.row_heads - r.ids, r.entries() * r.page);
        assert_eq!(r.conversation_words, super::super::record::CONVERSATION_HEAD + 16);
        assert_eq!(r.bytes_for(2) - r.bytes_for(1), r.conversation_words * 8);

        // --kv-page and --kv-disk change it, and a page too small for a program is refused.
        let with = |kv: crate::memplan::KvTiers| {
            let placement = Placement { kv, ..Placement::default() };
            plan_with(&model, &layout, &o, &Target::cpu(1 << 40), None, &placement)
        };
        let paged = with(crate::memplan::KvTiers { page: Some(64), disk: Some(0), ..Default::default() }).unwrap();
        let r = paged.record.unwrap();
        assert_eq!((r.page, r.pool_pages, r.disk_pages), (64, 64, 0));
        let tiny = with(crate::memplan::KvTiers { page: Some(2), ..Default::default() });
        assert!(matches!(tiny, Err(PlanError::KvPage(ref m)) if m.contains("--kv-page of 256")), "{tiny:?}");
    }

    #[test]
    fn a_moe_model_too_large_for_vram_is_refused_with_the_share_of_experts_that_fits()
    {
        // Experts of 1.5 MiB, so that moving a few makes more room than staging them takes.
        let model = qwen3moe(&Shape { n_layer: 8, n_ff_exp: 4096, n_expert: 8, ..SMALL }, F16, false).model();
        let layout = builtin("qwen3moe").unwrap();
        let o = opts(KvType::F16);
        let on = |vram: u64, placement: &Placement| plan_to_fit_with(&model, &layout, &o, &Target::cuda(vram, 1 << 30), None, placement);
        let offloaded = |offload: f64| Placement { experts: Some(Experts { offload, ..Experts::default() }), ..Placement::default() };
        let whole = on(1 << 30, &Placement::default()).unwrap().totals.allocated["vram"];
        let mut shares = Vec::new();
        for sixteenths in (1..16).rev() {
            let vram = whole * sixteenths / 16;
            let refused = on(vram, &Placement::default()).unwrap_err();
            let PlanError::DoesNotFitVram { offload, .. } = refused else { panic!("{refused:?}") };
            let Some(share) = offload else { continue };
            assert!(refused.to_string().contains(&format!("--offload-experts {share:.2}")), "{refused}");
            let p = on(vram, &offloaded(share)).unwrap();
            let in_ram = p.entries.iter().filter(|e| e.role == Role::Weight && p.regions[usize::from(e.region)].kind == RegionKind::Host);
            assert!(in_ram.clone().count() > 0 && in_ram.clone().all(|e| e.tensor.contains("_exps.")), "only experts are in RAM");
            p.check(&model).unwrap();
            shares.push(share);
        }
        assert!(shares.len() > 8 && shares.is_sorted(), "a smaller card needs more experts in RAM: {shares:?}");
        // Less VRAM than the rest needs, so no share is enough.
        let none = on(1024, &Placement::default()).unwrap_err();
        assert!(matches!(none, PlanError::DoesNotFitVram { offload: None, .. }), "{none:?}");
        assert!(none.to_string().contains("Every token needs these weights"), "{none}");
    }

    #[test]
    fn views_sit_inside_the_tensor_they_view()
    {
        let (_, graph, plan) = small(&Target::cuda(1 << 30, 0));
        for t in &graph.tensors {
            if let TensorKind::View { of, byte_offset, .. } = t.kind {
                let (v, base) = (plan.entry(&t.name).unwrap(), plan.entry(&graph.tensor(of).name).unwrap());
                assert_eq!((v.region, v.offset), (base.region, base.offset + byte_offset), "{}", t.name);
            }
        }
    }

    #[test]
    fn planning_is_deterministic()
    {
        let a = small(&Target::apple(1 << 30, 1 << 30)).2;
        let b = small(&Target::apple(1 << 30, 1 << 30)).2;
        assert_eq!(a.to_json(), b.to_json());
        assert_eq!(a.table_hash, b.table_hash);
    }

    #[test]
    fn a_layout_error_comes_back_as_a_plan_error()
    {
        let model = qwen3moe(&SMALL, F16, false).model();
        let layout = builtin("qwen3moe").unwrap();
        let err = plan(&model, &layout, &BindOptions { n_tokens: 0, ..opts(KvType::F16) }, &Target::cpu(1 << 30), None).unwrap_err();
        assert!(matches!(err, PlanError::Layout(_)), "{err:?}");
    }

    #[test]
    fn a_graph_bound_to_another_model_is_refused()
    {
        let model = qwen3moe(&SMALL, F16, false).model();
        let tied = qwen3moe(&SMALL, F16, true).model();
        let graph = builtin("qwen3moe").unwrap().bind(&tied, &opts(KvType::F16)).unwrap();
        assert!(matches!(plan_graph(&model, &graph, &Target::cpu(1 << 30), None), Err(PlanError::Invariant(_))));
    }

    #[test]
    fn the_cache_is_as_long_as_the_model_was_trained_for_unless_it_does_not_fit()
    {
        let model = qwen3moe(&SMALL, F16, false).model();
        let layout = builtin("qwen3moe").unwrap();
        let o = BindOptions { n_ctx: 0, ..opts(KvType::F16) };
        let n_ctx = |p: &Plan| p.step.as_ref().unwrap().options.n_ctx;
        let roomy = plan_to_fit(&model, &layout, &o, &Target::cpu(1 << 40), None).unwrap();
        assert_eq!(n_ctx(&roomy), 4096, "the model's context_length");
        assert!(roomy.notes.is_empty(), "{:?}", roomy.notes);
        let capped = plan_to_fit(&model, &layout, &BindOptions { n_ctx: 1000, ..o }, &Target::cpu(1 << 40), None).unwrap();
        assert_eq!(n_ctx(&capped), 1000, "--ctx is a cap, kept exactly when it fits");
        let short = plan_to_fit(&model, &layout, &BindOptions { n_ctx: 4, ..o }, &Target::cpu(1 << 40), None).unwrap();
        let step = short.step.as_ref().unwrap().options;
        assert_eq!((step.n_ctx, step.n_tokens), (4, 4), "a cache shorter than a step shortens the step");

        // A machine whose memory holds only part of the cache gets the longest that fits.
        let kv = |n: u32| {
            let p = plan(&model, &layout, &BindOptions { n_ctx: n, ..o }, &Target::cpu(1 << 40), None).unwrap();
            p.totals.allocated.values().sum::<u64>()
        };
        let tight = Target::cpu(kv(1024) + (kv(1280) - kv(1024)) / 2);
        let p = plan_to_fit(&model, &layout, &o, &tight, None).unwrap();
        assert_eq!(n_ctx(&p), 1024);
        assert!(p.notes.iter().any(|n| n.contains("holds 1024 tokens, not 4096")), "{:?}", p.notes);
        let bound = |p: &Plan| p.step.as_ref().unwrap().context;
        assert_eq!(bound(&p), ContextBound::Memory);
        assert_eq!((bound(&roomy), bound(&capped)), (ContextBound::Trained, ContextBound::User));
        let full = plan_to_fit(&model, &layout, &BindOptions { n_ctx: 4096, ..o }, &Target::cpu(1 << 40), None).unwrap();
        assert_eq!(bound(&full), ContextBound::Trained, "--ctx at the trained length limits nothing");
        p.check(&model).unwrap();

        // On CUDA the cache takes only the VRAM the weights leave.
        let weights = plan(&model, &layout, &BindOptions { n_ctx: 8, ..o }, &Target::cuda(1 << 40, 0), None).unwrap();
        let vram = weights.totals.allocated["vram"] + (kv(512) - kv(8));
        let c = plan_to_fit(&model, &layout, &o, &Target::cuda(vram, 1 << 40), None).unwrap();
        let host_weights = c.entries.iter().filter(|e| e.role == Role::Weight && c.regions[usize::from(e.region)].kind == crate::target::RegionKind::Host).count();
        assert_eq!(host_weights, 0, "no weight left VRAM for the cache: {:?}", c.totals);
        c.check(&model).unwrap();
        // Without host memory the cache shortens to what VRAM holds beside them.
        let vram_only = plan_to_fit(&model, &layout, &o, &Target::cuda(vram, 0), None).unwrap();
        assert!((256..=512).contains(&n_ctx(&vram_only)), "{}", n_ctx(&vram_only));
        assert!(!vram_only.totals.allocated.contains_key("host"));

        // With room for the scratch but not the whole cache, it keeps its length and
        // its cells past what VRAM holds go to host memory.
        let full_vram = plan(&model, &layout, &BindOptions { n_ctx: 4096, ..o }, &Target::cuda(1 << 40, 0), None).unwrap().totals.allocated["vram"];
        let half_cache = (kv(4096) - kv(8)) / 2;
        let spilled = plan_to_fit(&model, &layout, &o, &Target::cuda(full_vram - half_cache, 1 << 40), None).unwrap();
        assert_eq!(n_ctx(&spilled), 4096);
        let sp = spilled.entries.iter().find_map(|e| e.spill).expect("the cache spills");
        assert!(sp.cells > 0 && sp.cells < 4096, "{sp:?}");
        spilled.check(&model).unwrap();

        // Those cells are taken when the model is added, so a machine without the RAM for
        // them refuses it rather than give a shorter cache than the one asked for.
        let little = plan_to_fit(&model, &layout, &o, &Target::cuda(full_vram - half_cache, 4096), None);
        assert!(matches!(little, Err(PlanError::DoesNotFit { have: 4096, .. })), "{little:?}");

        let none = plan_to_fit(&model, &layout, &o, &Target::cpu(1024), None);
        assert!(none.is_err(), "too small for even one step's cache");
    }

    #[test]
    fn a_model_trained_for_a_very_long_context_gets_less_unless_asked()
    {
        let mut h = qwen3moe(&SMALL, F16, false);
        h.remove("context_length").u32("context_length", 1 << 20);
        let model = h.model();
        let layout = builtin("qwen3moe").unwrap();
        let o = BindOptions { n_ctx: 0, ..opts(KvType::F16) };
        let roomy = Target::cpu(1 << 44);
        let step = |n: u32| plan_to_fit(&model, &layout, &BindOptions { n_ctx: n, ..o }, &roomy, None).unwrap().step.unwrap();
        assert_eq!((step(0).options.n_ctx, step(0).context), (DEFAULT_CTX_MOST, ContextBound::User));
        assert_eq!((step(1 << 20).options.n_ctx, step(1 << 20).context), (1 << 20, ContextBound::Trained));
    }

    #[test]
    fn a_limit_past_the_trained_length_is_refused_and_a_model_without_one_needs_a_limit()
    {
        let layout = builtin("qwen3moe").unwrap();
        let o = BindOptions { n_ctx: 0, ..opts(KvType::F16) };
        let roomy = Target::cpu(1 << 40);
        let model = qwen3moe(&SMALL, F16, false).model();
        let past = plan_to_fit(&model, &layout, &BindOptions { n_ctx: 4097, ..o }, &roomy, None).unwrap_err();
        assert_eq!(past, PlanError::PastTrainedLength { asked: 4097, trained: 4096 });
        let mut h = qwen3moe(&SMALL, F16, false);
        h.remove("context_length").u32("context_length", 0);
        let unsaid = h.model();
        let e = plan_to_fit(&unsaid, &layout, &o, &roomy, None).unwrap_err();
        assert!(e.to_string().contains("--ctx"), "{e}");
        let p = plan_to_fit(&unsaid, &layout, &BindOptions { n_ctx: 512, ..o }, &roomy, None).unwrap();
        assert_eq!(p.step.unwrap().options.n_ctx, 512);
    }

    #[test]
    fn a_step_takes_no_more_scratch_for_a_longer_context()
    {
        let model = qwen3moe(&SMALL, F16, false).model();
        let layout = builtin("qwen3moe").unwrap();
        let scratch = |n_ctx: u32| {
            let o = BindOptions { n_ctx, ..opts(KvType::F16) };
            let p = plan(&model, &layout, &o, &Target::cpu(1 << 40), None).unwrap();
            let last = |e: &crate::memplan::AddressEntry| if e.live.is_some() { e.offset + e.bytes } else { 0 };
            p.entries.iter().map(last).max().unwrap()
        };
        assert_eq!(scratch(256), scratch(4096));
    }

    /// Plans a real model on all three targets when `DOVATA_TEST_HEADER` names a GGUF
    /// file or the first tens of megabytes of one.
    #[test]
    fn a_real_header_plans_on_every_target()
    {
        let Ok(path) = std::env::var("DOVATA_TEST_HEADER") else {
            eprintln!("skipped: set DOVATA_TEST_HEADER to a GGUF header to plan a real model");
            return;
        };
        let model = Model::open(std::path::Path::new(&path)).unwrap_or_else(|e| panic!("{path}: {e}"));
        let layout = for_model(&model, None).unwrap_or_else(|e| panic!("{e}"));
        let o = BindOptions { n_ctx: 32768, n_tokens: 512, n_outputs: 1, kv_k: KvType::Q8_0, kv_v: KvType::Q8_0 };
        for target in [Target::apple(1 << 40, 1 << 34), Target::cpu(1 << 40), Target::cuda(1 << 40, 1 << 40)] {
            let p = plan(&model, &layout, &o, &target, None).unwrap_or_else(|e| panic!("{path} on {target:?}: {e}"));
            eprintln!("{path} on {:?}: {} regions, {} entries, {:?}", target.site(), p.regions.len(), p.entries.len(), p.totals);
        }
    }
}
