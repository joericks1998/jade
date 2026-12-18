//! Author: Joe Ricks
//! File: src/memplan/address.rs
//! Description: Gives every tensor a memory region and byte offset, and checks the result.

use std::collections::BTreeMap;
use std::fmt;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use super::experts::{self, ExpertPool, LayerExperts, MOST_EXPERTS};
use super::graph::Step;
use super::grow::{self, Grown, KV_RAM, KV_START, KV_VRAM, PIECE, SPLIT_CELLS, STATES_START};
use super::record::KvRecord;
use crate::arena;
use crate::layout::LayoutError;
use crate::load::{Model, PartIdentity};
use crate::target::{ExecSite, RegionKind, Target};
use crate::tokenize::TokenizerPlan;
use crate::window;

/// The version of the plan's JSON form. Bumped on any change the compiler must notice.
/// Version 2 added the tokenizer.
pub const SCHEMA_VERSION: u32 = 3;

/// Purpose: This struct holds one non-weight tensor from the layout for the planner to
/// place.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlanTensor {
    /// Its name, unique across the model and the layout.
    pub name: String,
    /// What it is for, which decides where it goes.
    pub role: Role,
    /// Shape, fastest-varying first.
    pub dims: Vec<u64>,
    /// Its `ggml_type`.
    pub ggml_type: u32,
    /// Its size in bytes.
    pub bytes: u64,
    /// The first op that touches it. Inputs start at 0.
    pub first: u32,
    /// The last op that touches it, inclusive. Outputs end at the last op.
    pub last: u32,
}

/// Purpose: This enum lists what a tensor can be for, which decides where the planner
/// puts it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Role {
    /// Model weights, read from the GGUF.
    Weight,
    /// Filled by the program before each step: token ids, positions, masks.
    Input,
    /// An intermediate result of one step.
    Scratch,
    /// Read by the program after a step, such as the logits.
    Output,
    /// The KV cache. Lives for the whole program.
    Kv,
    /// Recurrent state of a hybrid model's non-attention layers. Lives for the whole
    /// program, like the KV cache.
    State,
    /// A view of another tensor. It owns no memory; its address is the other tensor's
    /// plus a byte offset.
    View {
        /// The tensor it views.
        of: String,
        /// Where the view starts, in bytes from the start of `of`.
        byte_offset: u64,
        /// Byte strides of its four dims, ggml's `nb`. A view may be non-contiguous,
        /// such as a permuted one.
        nb: [u64; 4],
    },
}

impl Role {
    /// Purpose: This function checks whether a tensor of this role lives for the whole
    /// program.
    ///
    /// Inputs: none.
    ///
    /// Outputs: `true` for the KV cache and recurrent state.
    fn persists(&self) -> bool
    {
        matches!(self, Role::Kv | Role::State)
    }

    /// Purpose: This function checks whether a tensor of this role lives for one forward
    /// step only.
    ///
    /// Inputs: none.
    ///
    /// Outputs: `true` for inputs, scratch tensors and outputs.
    fn per_step(&self) -> bool
    {
        matches!(self, Role::Input | Role::Scratch | Role::Output)
    }
}

/// Purpose: This enum lists how a memory region gets its memory when the program starts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Backing {
    /// A window of a mapped part file: base is the part's mapping plus `file_start`.
    File {
        /// Which part, from 0.
        part: u16,
        /// Where the window starts in that file. A multiple of the page size.
        file_start: u64,
    },
    /// An allocation of `bytes` aligned to `align`.
    Alloc,
}

/// Purpose: This struct holds one block of memory the program sets up once at startup.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Region {
    /// Dense from 0, assigned in a fixed order: weights, then persistent state, then
    /// scratch.
    pub id: u16,
    /// The kind of memory.
    pub kind: RegionKind,
    /// How the program gets it.
    pub backing: Backing,
    /// Its size in bytes.
    pub bytes: u64,
    /// The alignment its base must have. The program checks this at startup.
    pub align: u64,
    /// For a region that grows, what has memory when the model is added: `bytes` is then
    /// the addresses it spans. `None` for one whose memory is all there.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub start: Option<Grown>,
}

/// Purpose: This enum lists where a tensor's starting bytes come from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Source {
    /// Copied from, or found at, this offset in this part file.
    File {
        /// Which part, from 0.
        part: u16,
        /// The tensor's data offset in that file.
        file_offset: u64,
    },
    /// Not loaded from anywhere: the program writes it.
    None,
}

/// Purpose: This struct holds one tensor's address: its region, byte offset, size and
/// type.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AddressEntry {
    /// The tensor's name.
    pub tensor: String,
    /// What it is for.
    pub role: Role,
    /// The region it lives in.
    pub region: u16,
    /// Bytes from the region's base.
    pub offset: u64,
    /// Its size in bytes.
    pub bytes: u64,
    /// The alignment `offset` has.
    pub align: u64,
    /// Its `ggml_type`.
    pub ggml_type: u32,
    /// Shape, fastest-varying first.
    pub dims: Vec<u64>,
    /// Where its initial bytes come from.
    pub source: Source,
    /// For scratch, inputs and outputs, the first and last op that touch it. Scratch
    /// entries may share bytes only when these ranges do not overlap.
    pub live: Option<(u32, u32)>,
    /// For a KV cache tensor only part of which is in VRAM, where the rest is;
    /// its `bytes` are then the part in its own region.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spill: Option<Spill>,
    /// For a MoE expert tensor some of whose experts are offloaded: how the program keeps
    /// the rest in VRAM. The entry itself is the whole tensor, in host memory.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub experts: Option<ExpertSplit>,
}

/// Purpose: This struct holds where a KV cache tensor's cells past the first
/// `cells` are, when VRAM holds only those: on CUDA the cache takes the VRAM the
/// weights leave, and the rest of it goes to host memory, which the GPU reads
/// over PCIe. Cell `c` of the tensor is row `c` of its own region for `c <
/// cells`, and row `c - cells` here after.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Spill {
    /// The host region the later cells are in.
    pub region: u16,
    /// Where they start in it, in bytes: a multiple of the page size, so the
    /// program can register them with the GPU's driver a piece at a time.
    pub offset: u64,
    /// How many cells the tensor's own region holds.
    pub cells: u64,
    /// How many more are here, when not what is left of the tensor: the cache may have
    /// addresses for more cells than a conversation does, so that one the GPU has no VRAM
    /// for can go on in host memory.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub more: Option<u64>,
}

impl Spill {
    /// Purpose: This function gives how many cells of a tensor of `cells` are here.
    pub fn rows(
        &self,
        cells: u64,
    ) -> u64
    {
        self.more.unwrap_or(cells.saturating_sub(self.cells))
    }
}

/// Purpose: This struct holds the choices a plan is made with beyond the machine and the
/// step: how a MoE model's experts are placed, and how many instances of the model may
/// run at once.
#[derive(Debug, Clone, PartialEq)]
pub struct Placement {
    /// How a MoE model's experts are placed on CUDA, or `None` for all in VRAM.
    pub experts: Option<Experts>,
    /// How many programs may run the model at once, each with a KV cache, a spilled
    /// cache and a scratch arena of its own; the weights are shared. 1 by default.
    pub instances: u32,
    /// The KV cache's tiers: its VRAM budget, page size and swap file.
    pub kv: KvTiers,
}

impl Default for Placement {
    /// Purpose: This function gives one instance, every expert in VRAM.
    fn default() -> Placement
    {
        Placement { experts: None, instances: 1, kv: KvTiers::default() }
    }
}

/// Purpose: This struct holds how a program keeps the KV cache in tiers, VRAM, then RAM,
/// then a swap file on disk (design/dovata-paged-kv.md): `dovata add --kv-vram`,
/// `--kv-page` and `--kv-disk`. Each is `None` for the default.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct KvTiers {
    /// The most VRAM each instance's cache may take, in bytes, by default [`KV_VRAM`]; the
    /// rest of it goes to RAM. On CUDA only, and at least one page of the cache stays in
    /// VRAM.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vram: Option<u64>,
    /// The cells in one page of the cache, a power of two of at least 16. By default
    /// the compiler picks 256, or larger for a cache of more than 1024 pages.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub page: Option<u64>,
    /// The most bytes a program's swap file may take; 0 turns the disk tier off. By
    /// default it may hold as much as the cache.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub disk: Option<u64>,
    /// The KV cache a model on an NVIDIA GPU is added with, in bytes, which grows as
    /// programs ask: `--kv-start`. By default [`KV_START`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub start: Option<u64>,
    /// The most RAM each instance's cache may take past its VRAM, in bytes: `--kv-ram`. By
    /// default [`KV_RAM`]. It is taken as conversations need it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ram: Option<u64>,
}

impl KvTiers {
    /// Purpose: This function says whether every choice is the default, so a plan
    /// made without any writes no `kv` and keeps its hash.
    pub fn is_default(&self) -> bool
    {
        *self == KvTiers::default()
    }
}

/// Purpose: This struct holds the regions of one more instance of a model: for each
/// region an instance has its own of, the one this instance uses instead.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InstanceRegions {
    /// Pairs of (the region instance 0 uses, the one this instance uses instead).
    pub regions: Vec<(u16, u16)>,
}

/// The alignment of an offloaded MoE expert tensor in host memory, and of each expert in
/// the buffers a program stages them in: 64 KB, a GPU large page.
pub const EXPERT_ALIGN: u64 = 65536;

/// Purpose: This struct holds how a MoE expert tensor's experts are kept on CUDA when some
/// are offloaded: the tensor is whole in host memory, its entry's region, and `resident` of
/// its experts are in pages of the plan's [`ExpertPool`]. The first `resident` of `order`
/// are there when the model is added, and then the ones tokens pick.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExpertSplit {
    /// The layer's expert ids, most picked first, by the model's order or in id order
    /// when it gave none: the program's first choice of what to keep in VRAM.
    pub order: Vec<u16>,
    /// How many of the experts are in VRAM at a time.
    pub resident: u32,
    /// The bytes of one expert: the tensor's bytes over its experts.
    pub stride: u64,
    /// Its layer's place in [`ExpertPool::layers`].
    #[serde(default)]
    pub row: u16,
    /// Where its part of an expert starts in a page.
    #[serde(default)]
    pub page_at: u64,
}

/// Purpose: This struct holds how to place a MoE model's experts on CUDA: the share of each
/// layer's experts not kept in VRAM, and optionally each layer's expert ids most picked
/// first, which the program starts from. Expert use falls off roughly exponentially down
/// a layer's ranking, and the program keeps the experts tokens pick most in VRAM as it
/// runs, so the GPU reads an expert over PCIe only when a token picks one it uses less.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Experts {
    /// `order[layer]` is that layer's expert ids, most picked first; empty to start from
    /// id order.
    pub order: Vec<Vec<u16>>,
    /// The share of each layer's experts not in VRAM, from 0 to 1.
    pub offload: f64,
}

impl Experts {
    /// Purpose: This function gives how many of a layer's `n` experts stay in VRAM: the
    /// share not offloaded, rounded to the nearest expert.
    pub fn resident(
        &self,
        n: u32,
    ) -> u32
    {
        let off = (self.offload.clamp(0.0, 1.0) * f64::from(n)).round() as u32;
        n - off.min(n)
    }

    /// Purpose: This function finds where a weight's experts start, when it is an expert
    /// tensor: `blk.<layer>.ffn_{gate,up,down}_exps.weight`, its experts its third
    /// dimension.
    ///
    /// Outputs: the layer's order, by the model's when given and as many as the tensor's
    /// experts, else in id order; `None` for any other weight.
    fn order_of(
        &self,
        name: &str,
        dims: &[u64],
    ) -> Option<Vec<u16>>
    {
        let rest = name.strip_prefix("blk.")?;
        let (layer, tail) = rest.split_once('.')?;
        if !["ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"].contains(&tail) || dims.len() != 3 || dims[2] > u64::from(u16::MAX) {
            return None;
        }
        let given = self.order.get(layer.parse::<usize>().ok()?).filter(|o| o.len() as u64 == dims[2]);
        Some(given.cloned().unwrap_or_else(|| (0..dims[2] as u16).collect()))
    }
}

/// Purpose: This struct holds which model a plan was made for.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelIdentity {
    /// `general.architecture`.
    pub architecture: String,
    /// Each part's file name and identity, part 1 first.
    pub parts: Vec<PartFile>,
}

/// Purpose: This struct holds one part file of the model a plan was made for.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PartFile {
    /// The file name, without its directory, which differs between machines.
    pub file_name: String,
    /// What the program checks before trusting the offsets.
    #[serde(flatten)]
    pub identity: PartIdentity,
}

/// Purpose: This struct holds the bytes a plan uses, by kind of memory.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Totals {
    /// Mapped GGUF bytes, counted once per file even where windows overlap.
    pub mapped: u64,
    /// Allocated bytes by kind.
    pub allocated: BTreeMap<String, u64>,
}

/// Purpose: This struct holds the plan: every tensor's region and byte offset on one
/// target machine.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Plan {
    /// [`SCHEMA_VERSION`].
    pub schema_version: u32,
    /// The machine.
    pub target: Target,
    /// Where ops run.
    pub site: ExecSite,
    /// The model.
    pub model: ModelIdentity,
    /// Regions in id order.
    pub regions: Vec<Region>,
    /// One entry per tensor, sorted by name.
    pub entries: Vec<AddressEntry>,
    /// Bytes used.
    pub totals: Totals,
    /// Things the Jade compiler should know about the plan that are not errors.
    pub notes: Vec<String>,
    /// The forward step's ops, when the plan was made from a layout by
    /// [`super::plan`]. `None` from [`place`], which is given tensors without ops.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub step: Option<Step>,
    /// The model's tokenizer: what a program needs to turn text into the token ids the
    /// step's input takes, and the ids it produces back into text. `None` when the plan
    /// was made without one, as tests and [`place`] do; `dovata plan` and the dovata
    /// process always give one.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tokenizer: Option<TokenizerPlan>,
    /// The second instance of the model on, when it may run more than once: the regions
    /// each uses in place of instance 0's. Empty for one instance.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub instances: Vec<InstanceRegions>,
    /// How programs keep the KV cache in tiers: `dovata add --kv-vram`, `--kv-page` and
    /// `--kv-disk`, which the compiler reads.
    #[serde(default, skip_serializing_if = "KvTiers::is_default")]
    pub kv: KvTiers,
    /// The VRAM the offloaded experts of a MoE model are paged through on CUDA, when some
    /// are: `--offload-experts`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub experts: Option<ExpertPool>,
    /// The record of the KV cache and recurrent state every program shares, for a plan
    /// with a step and a cache (design/dovata-shared-kv.md).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub record: Option<KvRecord>,
    /// SHA-256 over everything above, in lowercase hex. Two plans with the same hash
    /// give the compiler the same constants.
    pub table_hash: String,
}

/// Purpose: This enum lists the errors the planner can return.
#[derive(Debug, Clone, PartialEq)]
pub enum PlanError {
    /// The layout could not be bound to the model.
    Layout(LayoutError),
    /// The model does not fit in the memory the target has.
    DoesNotFit { need: u64, have: u64, what: &'static str },
    /// On CUDA, what every token needs does not fit in VRAM: the weights other than
    /// offloaded experts, the start of the KV cache, and scratch. `offload` is the share of
    /// a MoE model's experts that would make it fit, when one does.
    DoesNotFitVram { need: u64, have: u64, ram: u64, offload: Option<f64> },
    /// The user's `--ctx` is longer than the model was trained for.
    PastTrainedLength { asked: u32, trained: u32 },
    /// The model does not say how long it was trained for, and the user gave no `--ctx`.
    NoTrainedLength,
    /// One tensor is larger than a GPU buffer can be.
    TooLargeForBuffer { tensor: String, bytes: u64, limit: u64 },
    /// A weight's size cannot be computed, because its `ggml_type` is unknown or its
    /// shape does not divide into blocks.
    UnsizedWeight { tensor: String, ggml_type: u32 },
    /// A view names a tensor that does not exist, or views form a cycle.
    BadView { tensor: String, of: String },
    /// A tensor name is used twice.
    DuplicateName(String),
    /// The user's `--kv-page` cuts the KV cache into more pages than a program runs.
    KvPage(String),
    /// The plan broke one of its own invariants. A bug in dovata.
    Invariant(String),
}

impl fmt::Display for PlanError {
    /// Purpose: This function formats planner errors.
    ///
    /// Inputs:
    /// - `f`: the formatter Rust writes the text into.
    ///
    /// Outputs: `Ok(())`, or an error if writing fails.
    fn fmt(
        &self,
        f: &mut fmt::Formatter<'_>,
    ) -> fmt::Result
    {
        match self {
            PlanError::Layout(e) => write!(f, "{e}"),
            PlanError::DoesNotFit { need, have, what } => {
                write!(f, "the model needs {} of {what} and the target has {}", gib(*need), gib(*have))
            }
            PlanError::DoesNotFitVram { need, have, offload: Some(share), .. } => write!(
                f,
                "the model needs {} of VRAM and the target has {}. Only experts may go in host \
                 memory, since every token needs the rest: --offload-experts {share:.2} puts enough of \
                 them there.",
                gib(*need),
                gib(*have)
            ),
            PlanError::DoesNotFitVram { need, have, ram: 0, .. } => write!(
                f,
                "the model needs {} of VRAM and the target has {}, and gives no host memory. Use a \
                 smaller quantization, a shorter context, or a GPU with more memory.",
                gib(*need),
                gib(*have)
            ),
            PlanError::DoesNotFitVram { need, have, .. } => write!(
                f,
                "the model needs {} of VRAM and the target has {}. Every token needs these weights, so \
                 they do not go in host memory. Use a smaller quantization, fewer tokens a step, or a \
                 GPU with more memory.",
                gib(*need),
                gib(*have)
            ),
            PlanError::PastTrainedLength { asked, trained } => write!(
                f,
                "--ctx {asked} is longer than the {trained} tokens the model was trained for; leave --ctx out \
                 to use all of them"
            ),
            PlanError::NoTrainedLength => write!(
                f,
                "the model file does not say how many tokens the model was trained for (its context_length); \
                 give the most a conversation may hold with --ctx"
            ),
            PlanError::TooLargeForBuffer { tensor, bytes, limit } => write!(
                f,
                "{tensor} needs {bytes} bytes in one GPU buffer, and the target's largest buffer is {limit} bytes"
            ),
            PlanError::UnsizedWeight { tensor, ggml_type } => write!(
                f,
                "{tensor} has ggml_type {ggml_type}, whose size dovata does not know; \
                 the type table in src/gguf/mod.rs needs extending"
            ),
            PlanError::BadView { tensor, of } => write!(f, "{tensor} is a view of {of}, which cannot be resolved"),
            PlanError::DuplicateName(n) => write!(f, "tensor name {n} is used twice"),
            PlanError::KvPage(msg) => write!(f, "{msg}"),
            PlanError::Invariant(msg) => write!(f, "dovata produced an invalid plan, which is a bug: {msg}"),
        }
    }
}

impl std::error::Error for PlanError {}

/// Purpose: This function formats a byte count in GiB with two decimals.
///
/// Inputs:
/// - `bytes`: the byte count.
///
/// Outputs: text such as `17.28 GiB`.
fn gib(
    bytes: u64,
) -> String
{
    format!("{:.2} GiB", bytes as f64 / (1u64 << 30) as f64)
}

/// Purpose: This function rounds a byte offset up to a multiple of an alignment.
///
/// Inputs:
/// - `x`: the offset.
/// - `align`: the alignment, a power of two.
///
/// Outputs: the rounded offset.
fn align_up(
    x: u64,
    align: u64,
) -> u64
{
    x.div_ceil(align) * align
}

/// Purpose: This function places every tensor of a model on one target machine and checks
/// the result.
///
/// Inputs:
/// - `model`: the opened GGUF model.
/// - `others`: the layout's non-weight tensors, with their sizes and lifetimes.
/// - `target`: the machine to plan for.
///
/// Outputs: the [`Plan`], or a [`PlanError`] saying why the model cannot be planned.
pub fn place(
    model: &Model,
    others: &[PlanTensor],
    target: &Target,
) -> Result<Plan, PlanError>
{
    place_with(model, others, target, &Placement::default())
}

/// Purpose: This function places a model as [`place`] does, and on CUDA with `experts`
/// given, places each MoE expert tensor the order covers by expert: the most picked in
/// VRAM, packed in order, and the share `experts.offload` from the end of the order in
/// host memory, where the GPU reads one over PCIe when a token picks it.
///
/// Inputs: as [`place`], and the experts' order and the share offloaded, or `None`.
///
/// Outputs: the [`Plan`], or a [`PlanError`].
pub fn place_with(
    model: &Model,
    others: &[PlanTensor],
    target: &Target,
    placement: &Placement,
) -> Result<Plan, PlanError>
{
    let experts = placement.experts.as_ref();
    let instances = u64::from(placement.instances.max(1));
    let mut regions: Vec<Region> = Vec::new();
    let mut entries: Vec<AddressEntry> = Vec::new();
    let mut notes: Vec<String> = Vec::new();
    let mut totals = Totals::default();

    // The VRAM a CUDA plan's offloaded experts are paged through.
    let mut pool: Option<ExpertPool> = None;
    // The KV cache and states a CUDA plan starts with, when they can grow past them.
    let start = start_of(others, target, &placement.kv);

    // ── Weights ──────────────────────────────────────────────────────────────────
    let mut weights = Vec::new();
    for t in model.tensors() {
        let bytes = t.info.bytes().ok_or_else(|| PlanError::UnsizedWeight { tensor: t.info.name.clone(), ggml_type: t.info.kind })?;
        weights.push((t, bytes));
    }
    let file_align = model.meta().alignment;

    let mapped = match *target {
        Target::Apple { max_buffer_bytes, page_bytes, .. } => Some((max_buffer_bytes, page_bytes)),
        Target::Cpu { page_bytes, .. } => Some((u64::MAX, page_bytes)),
        Target::Cuda { .. } => None,
    };
    if let Some((limit, page_bytes)) = mapped {
        for part in 0..model.part_count() {
            let part16 = u16::try_from(part).map_err(|_| PlanError::Invariant("more than 65535 parts".into()))?;
            let mine: Vec<_> = weights.iter().filter(|(t, _)| usize::from(t.part) == part).collect();
            let spans: Vec<window::Span> = mine.iter().map(|(t, b)| window::Span { file_offset: t.file_offset, bytes: *b }).collect();
            let (wins, which) = match window::windows(&spans, limit, page_bytes) {
                Ok(found) => found,
                Err(window::Error::TensorTooLarge { index, bytes, limit }) => {
                    return Err(PlanError::TooLargeForBuffer { tensor: mine[index].0.info.name.clone(), bytes, limit });
                }
            };
            let first_id = regions.len();
            for w in &wins {
                regions.push(Region {
                    id: next_id(&regions)?,
                    kind: RegionKind::Mmap,
                    backing: Backing::File { part: part16, file_start: w.file_start },
                    bytes: w.bytes,
                    align: page_bytes,
                    start: None,
                });
            }
            for ((t, b), w) in mine.iter().zip(&which) {
                let file_start = wins[*w].file_start;
                entries.push(weight_entry(t, *b, regions[first_id + w].id, t.file_offset - file_start, file_align));
            }
            totals.mapped += model.identity()[part].file_bytes;
        }
    } else {
        // CUDA: copy every weight into one VRAM region, in file order so the startup
        // copy reads each file front to back. Only offloaded experts go in host memory:
        // every token needs the other weights, so a plan without room for them is refused.
        let align = RegionKind::Vram.alloc_align();
        let ram_bytes = match *target {
            Target::Cuda { ram_bytes, .. } => ram_bytes,
            _ => unreachable!("only CUDA copies weights"),
        };
        // q6_K weights are repacked to q6_K_r as they are copied in, which NVIDIA's
        // kernels read in a quarter of the loads (`crate::repack`); a weight a view reads
        // keeps the file's layout, which the view's strides describe.
        let viewed: std::collections::HashSet<&str> =
            others.iter().filter_map(|t| if let Role::View { of, .. } = &t.role { Some(of.as_str()) } else { None }).collect();
        let repacks = |t: &crate::load::TensorRef<'_>| repacked_layout(t, &viewed);
        let weights: Vec<(crate::load::TensorRef<'_>, u64)> =
            weights.iter().map(|(t, b)| (*t, copied_weight_bytes(t, *b, &viewed))).collect();
        // A MoE expert tensor with experts offloaded is whole in host memory: the copy each
        // expert is brought into the pool's pages from.
        let mut splits: Vec<(&crate::load::TensorRef<'_>, u64, Vec<u16>, u32, u64)> = Vec::new();
        let mut ordered: Vec<&(crate::load::TensorRef<'_>, u64)> = Vec::new();
        for w in &weights {
            match expert_split(&w.0, w.1, experts, ram_bytes) {
                Some((order, resident, stride)) => splits.push((&w.0, w.1, order, resident, stride)),
                None => ordered.push(w),
            }
        }
        ordered.sort_by_key(|(t, _)| (t.part, t.file_offset));
        let split_weights: Vec<(crate::load::TensorRef<'_>, u64)> = splits.iter().map(|s| (*s.0, s.1)).collect();
        let mut host: Vec<&(crate::load::TensorRef<'_>, u64)> = split_weights.iter().collect();
        host.sort_by_key(|(t, _)| (t.part, t.file_offset));
        for (kind, list) in [(RegionKind::Vram, &ordered), (RegionKind::Host, &host)] {
            if kind == RegionKind::Host && list.is_empty() {
                continue;
            }
            let id = next_id(&regions)?;
            let mut at = 0u64;
            for (t, b) in list.iter() {
                // An offloaded expert tensor starts on 64 KB, so each expert, whose size
                // is a multiple of 4 KB, crosses PCIe in whole pages.
                let a = if splits.iter().any(|s| s.0.info.name == t.info.name) { EXPERT_ALIGN } else { align };
                at = align_up(at, a);
                entries.push(weight_entry(t, *b, id, at, a));
                at += b;
            }
            regions.push(Region { id, kind, backing: Backing::Alloc, bytes: at, align, start: None });
        }
        for e in entries.iter_mut().filter(|e| e.role == Role::Weight) {
            if let Some(layout) = weights.iter().find(|(t, _)| t.info.name == e.tensor).and_then(|(t, _)| repacks(t)) {
                e.ggml_type = layout;
            }
        }
        if !splits.is_empty() {
            let mut layers: BTreeMap<u32, LayerExperts> = BTreeMap::new();
            for (t, _, order, pages, stride) in &splits {
                let layer = layer_of(&t.info.name).expect("an expert tensor names its layer");
                let l = layers.entry(layer).or_insert_with(|| LayerExperts { layer, experts: order.len() as u32, pages: *pages, strides: Vec::new() });
                if l.experts as usize != order.len() {
                    return Err(PlanError::Invariant(format!("the expert tensors of layer {layer} have different numbers of experts")));
                }
                l.strides.push(*stride);
            }
            let layers: Vec<LayerExperts> = layers.into_values().collect();
            let id = next_id(&regions)?;
            let (laid, bytes, tensors_at) = experts::lay_out(id, &layers);
            let mut placed = vec![0; layers.len()];
            let mut offloaded = 0u64;
            for (t, _, order, resident, stride) in splits {
                let layer = layer_of(&t.info.name).expect("checked above");
                let row = layers.iter().position(|l| l.layer == layer).expect("every layer is laid out");
                offloaded += (order.len() as u64 - u64::from(resident)) * stride;
                let e = entries.iter_mut().find(|e| e.tensor == t.info.name).expect("every weight has an entry");
                e.experts = Some(ExpertSplit { order, resident, stride, row: row as u16, page_at: tensors_at[row][placed[row]] });
                placed[row] += 1;
            }
            regions.push(Region { id, kind: RegionKind::Vram, backing: Backing::Alloc, bytes, align: EXPERT_ALIGN, start: None });
            notes.push(format!(
                "every MoE expert is in host memory, and {} of VRAM holds {:.0}% of each layer's: half of those \
                 tokens pick most, half the ones picked last; the other {} cross PCIe when a token picks them",
                gib(bytes),
                (1.0 - placement.experts.as_ref().map_or(0.0, |x| x.offload)) * 100.0,
                gib(offloaded)
            ));
            pool = Some(laid);
        }
    }

    // ── Everything else ──────────────────────────────────────────────────────────
    let mut names: Vec<&str> = model.tensors().map(|t| t.info.name.as_str()).chain(others.iter().map(|t| t.name.as_str())).collect();
    names.sort_unstable();
    if let Some(w) = names.windows(2).find(|w| w[0] == w[1]) {
        return Err(PlanError::DuplicateName(w[0].to_owned()));
    }

    let alloc_kind = match target {
        Target::Apple { .. } => RegionKind::Unified,
        Target::Cpu { .. } => RegionKind::Host,
        Target::Cuda { .. } => RegionKind::Vram,
    };
    let align = alloc_kind.alloc_align();
    let buffer_limit = max_buffer_bytes_of(target).unwrap_or(u64::MAX);

    // On CUDA with host memory, the KV cache keeps the VRAM the weights leave: each
    // cache tensor's first `vram_cells` cells, and its later ones in one host region.
    let reserved = pool.as_ref().map_or(0, |p| (instances - 1) * regions[usize::from(p.region)].bytes);
    let kv_cells = kv_split(&regions, others, target, align, reserved, instances, &placement.kv, start);
    let mut spill_region: Option<u16> = None;
    let page = 4096u64;
    // Persistent tensors, packed in layout order, which is layer order. On Apple a
    // region is one Metal buffer, so a new one starts when the next tensor would not fit.
    let mut current: Option<(u16, u64)> = None;
    // One that grows has each tensor on a piece of VRAM of its own.
    let kept_align = if start.is_some() { PIECE } else { align };
    for t in others.iter().filter(|t| t.role.persists()) {
        if let (Some((vram_cells, ram_cells)), Role::Kv) = (kv_cells, &t.role) {
            let cells = *t.dims.last().unwrap_or(&1);
            let row = t.bytes / cells.max(1);
            let (id, at) = match current {
                Some((id, used)) => (id, align_up(used, kept_align)),
                None => {
                    let id = next_id(&regions)?;
                    regions.push(Region { id, kind: alloc_kind, backing: Backing::Alloc, bytes: 0, align: kept_align, start });
                    (id, 0)
                }
            };
            let sid = match spill_region {
                Some(sid) => sid,
                None => {
                    let sid = next_id(&regions)?;
                    // RAM's part is taken as conversations reach it, when the cache grows.
                    let start = start.map(|_| Grown::default());
                    regions.push(Region { id: sid, kind: RegionKind::Host, backing: Backing::Alloc, bytes: 0, align: page, start });
                    spill_region = Some(sid);
                    sid
                }
            };
            let sat = align_up(regions[usize::from(sid)].bytes, if start.is_some() { PIECE } else { page });
            regions[usize::from(sid)].bytes = sat + ram_cells * row;
            let more = (ram_cells != cells - vram_cells).then_some(ram_cells);
            entries.push(AddressEntry {
                tensor: t.name.clone(),
                role: t.role.clone(),
                region: id,
                offset: at,
                bytes: vram_cells * row,
                align: kept_align,
                ggml_type: t.ggml_type,
                dims: t.dims.clone(),
                source: Source::None,
                live: None,
                spill: Some(Spill { region: sid, offset: sat, cells: vram_cells, more }),
                experts: None,
            });
            regions[usize::from(id)].bytes = at + vram_cells * row;
            current = Some((id, at + vram_cells * row));
            continue;
        }
        if t.bytes > buffer_limit {
            return Err(PlanError::TooLargeForBuffer { tensor: t.name.clone(), bytes: t.bytes, limit: buffer_limit });
        }
        let (id, at) = match current {
            Some((id, used)) if align_up(used, kept_align) + t.bytes <= buffer_limit => (id, align_up(used, kept_align)),
            _ => {
                let id = next_id(&regions)?;
                regions.push(Region { id, kind: alloc_kind, backing: Backing::Alloc, bytes: 0, align: kept_align, start });
                (id, 0)
            }
        };
        entries.push(AddressEntry {
            tensor: t.name.clone(),
            role: t.role.clone(),
            region: id,
            offset: at,
            bytes: t.bytes,
            align: kept_align,
            ggml_type: t.ggml_type,
            dims: t.dims.clone(),
            source: Source::None,
            live: None,
            spill: None,
            experts: None,
        });
        regions[usize::from(id)].bytes = at + t.bytes;
        current = Some((id, at + t.bytes));
    }
    if let (Some(to), Some((id, _))) = (start, current) {
        let r = &mut regions[usize::from(id)];
        r.start = Some(grow::whole(&entries, id, to));
        r.bytes = align_up(r.bytes, PIECE);
        if let Some(sid) = spill_region {
            let r = &mut regions[usize::from(sid)];
            r.bytes = align_up(r.bytes, PIECE);
        }
    }

    // Per-step tensors share one arena.
    let step: Vec<&PlanTensor> = others.iter().filter(|t| t.role.per_step()).collect();
    if !step.is_empty() {
        let requests: Vec<arena::Request> = step
            .iter()
            .map(|t| arena::Request { name: t.name.clone(), bytes: t.bytes, align, first: t.first, last: t.last })
            .collect();
        let placed = arena::assign(&requests);
        arena::check(&requests, &placed).map_err(PlanError::Invariant)?;
        if placed.size > buffer_limit {
            return Err(PlanError::TooLargeForBuffer { tensor: "the scratch arena".into(), bytes: placed.size, limit: buffer_limit });
        }
        let id = next_id(&regions)?;
        regions.push(Region { id, kind: alloc_kind, backing: Backing::Alloc, bytes: placed.size, align, start: None });
        for (t, off) in step.iter().zip(&placed.offsets) {
            entries.push(AddressEntry {
                tensor: t.name.clone(),
                role: t.role.clone(),
                region: id,
                offset: *off,
                bytes: t.bytes,
                align,
                ggml_type: t.ggml_type,
                dims: t.dims.clone(),
                source: Source::None,
                live: Some((t.first, t.last)),
                spill: None,
                experts: None,
            });
        }
    }

    // Views take their target's region and offset. Resolved in passes so a view of a
    // view works whatever order the layout lists them in; a pass that resolves nothing
    // means a missing target or a cycle.
    let mut pending: Vec<&PlanTensor> = others.iter().filter(|t| matches!(t.role, Role::View { .. })).collect();
    while !pending.is_empty() {
        let before = pending.len();
        let mut still = Vec::new();
        for t in pending {
            let Role::View { of, byte_offset, .. } = &t.role else { unreachable!("filtered to views") };
            match entries.iter().find(|e| &e.tensor == of) {
                Some(base) => {
                    let e = AddressEntry {
                        tensor: t.name.clone(),
                        role: t.role.clone(),
                        region: base.region,
                        offset: base.offset + byte_offset,
                        bytes: t.bytes,
                        align: 1,
                        ggml_type: t.ggml_type,
                        dims: t.dims.clone(),
                        source: Source::None,
                        live: base.live,
                        spill: None,
                        experts: None,
                    };
                    entries.push(e);
                }
                None => still.push(t),
            }
        }
        if still.len() == before {
            let t = still[0];
            let Role::View { of, .. } = &t.role else { unreachable!("filtered to views") };
            return Err(PlanError::BadView { tensor: t.name.clone(), of: of.clone() });
        }
        pending = still;
    }

    // ── Instances ────────────────────────────────────────────────────────────────
    // Every allocated region with no weights in it, the KV cache, its spilled cells and
    // the scratch arena, once more for each instance after the first.
    let mut copies: Vec<InstanceRegions> = Vec::new();
    if instances > 1 && !matches!(target, Target::Cuda { .. }) {
        notes.push("more than one instance of a model is for an NVIDIA GPU; here every program shares one".into());
    }
    if instances > 1 && matches!(target, Target::Cuda { .. }) {
        let mut local: Vec<Region> = Vec::new();
        for r in &regions {
            if r.backing != Backing::Alloc {
                continue;
            }
            if entries.iter().any(|e| e.role == Role::Weight && e.region == r.id) {
                continue;
            }
            local.push(r.clone());
        }
        for _ in 1..instances {
            let mut pairs = Vec::new();
            for r in &local {
                let id = next_id(&regions)?;
                regions.push(Region { id, ..r.clone() });
                pairs.push((r.id, id));
            }
            copies.push(InstanceRegions { regions: pairs });
        }
        notes.push(format!(
            "{instances} programs may run the model at once, each with a KV cache and scratch of its own; the weights are shared"
        ));
    }

    // ── Totals and fit ───────────────────────────────────────────────────────────
    for r in regions.iter().filter(|r| r.backing == Backing::Alloc) {
        *totals.allocated.entry(kind_name(r.kind).to_owned()).or_insert(0) += taken_at_add(&entries, &first_of(r, &copies));
    }
    let allocated: u64 = totals.allocated.values().sum();
    match *target {
        Target::Apple { unified_bytes, .. } => {
            let need = totals.mapped + allocated;
            if need > unified_bytes {
                return Err(PlanError::DoesNotFit { need, have: unified_bytes, what: "unified memory" });
            }
        }
        Target::Cpu { ram_bytes, .. } => {
            if allocated > ram_bytes {
                return Err(PlanError::DoesNotFit { need: allocated, have: ram_bytes, what: "host memory" });
            }
            if totals.mapped + allocated > ram_bytes {
                notes.push(format!(
                    "the mapped weights ({}) and allocations ({}) exceed the {} of RAM given; weights \
                     will be read from disk as they are used, which is slow",
                    gib(totals.mapped),
                    gib(allocated),
                    gib(ram_bytes)
                ));
            }
        }
        Target::Cuda { vram_bytes, ram_bytes } => {
            let vram = totals.allocated.get(kind_name(RegionKind::Vram)).copied().unwrap_or(0);
            let host = totals.allocated.get(kind_name(RegionKind::Host)).copied().unwrap_or(0);
            if vram > vram_bytes {
                return Err(PlanError::DoesNotFitVram { need: vram, have: vram_bytes, ram: ram_bytes, offload: None });
            }
            if host > ram_bytes {
                return Err(PlanError::DoesNotFit { need: host, have: ram_bytes, what: "host memory for what does not fit in VRAM" });
            }
            if let Some(sp) = entries.iter().find_map(|e| e.spill) {
                let cells = entries.iter().find(|e| e.role == Role::Kv).and_then(|e| e.dims.last().copied()).unwrap_or(0);
                let all = sp.cells + sp.rows(cells);
                if sp.cells < cells {
                    notes.push(format!(
                        "the KV cache holds {} tokens in VRAM and the rest in host memory; past {} tokens \
                         the GPU reads cache cells over PCIe, which is slower; --kv-vram sets how much VRAM it may take",
                        sp.cells, sp.cells
                    ));
                }
                if all < cells {
                    notes.push(format!(
                        "the KV cache holds {all} tokens in all, so a conversation of the {cells} its window allows runs out \
                         of memory first; --kv-ram lets it take more RAM"
                    ));
                }
            }
        }
    }

    entries.sort_by(|a, b| a.tensor.cmp(&b.tensor));
    let model_id = ModelIdentity {
        architecture: model.architecture().to_owned(),
        parts: model
            .paths
            .iter()
            .zip(model.identity())
            .map(|(p, id)| part_file(p, id))
            .collect(),
    };
    let mut plan = Plan {
        schema_version: SCHEMA_VERSION,
        target: *target,
        site: target.site(),
        model: model_id,
        regions,
        entries,
        totals,
        notes,
        step: None,
        tokenizer: None,
        instances: copies,
        kv: placement.kv,
        experts: pool,
        record: None,
        table_hash: String::new(),
    };
    plan.seal(model)?;
    Ok(plan)
}

/// Purpose: This function gives the layout a weight is copied into VRAM in, when it is
/// repacked as it is copied.
///
/// Inputs:
/// - `t`: the weight.
/// - `viewed`: the names of the weights a view reads, which keep the file's layout.
///
/// Outputs: the repacked layout, or `None` when the weight keeps the file's.
fn repacked_layout(
    t: &crate::load::TensorRef<'_>,
    viewed: &std::collections::HashSet<&str>,
) -> Option<u32>
{
    let layout = crate::repack::repacked(t.info.kind)?;
    (!viewed.contains(t.info.name.as_str()) && t.info.dims.first().is_some_and(|k| k % 256 == 0)).then_some(layout)
}

/// Purpose: This function gives the bytes a weight takes in VRAM once it is copied in.
///
/// Inputs:
/// - `t`: the weight.
/// - `b`: its bytes in the file.
/// - `viewed`: the names of the weights a view reads, which keep the file's layout.
///
/// Outputs: the bytes, which differ from `b` when the weight is repacked.
fn copied_weight_bytes(
    t: &crate::load::TensorRef<'_>,
    b: u64,
    viewed: &std::collections::HashSet<&str>,
) -> u64
{
    match repacked_layout(t, viewed).and_then(|l| crate::repack::rows_of(l, t.info.dims[0])) {
        Some((_, row)) => t.info.dims.iter().skip(1).product::<u64>() * row,
        None => b,
    }
}

/// Purpose: This function tells how a MoE expert tensor is split when experts are
/// offloaded to host memory.
///
/// Inputs:
/// - `t`: the weight.
/// - `b`: its bytes.
/// - `experts`: how experts are offloaded, if they are.
/// - `ram_bytes`: the host memory the GPU may read.
///
/// Outputs: the experts' order, how many stay in VRAM and each expert's bytes, or `None`
/// when the tensor is not split.
fn expert_split(
    t: &crate::load::TensorRef<'_>,
    b: u64,
    experts: Option<&Experts>,
    ram_bytes: u64,
) -> Option<(Vec<u16>, u32, u64)>
{
    let x = experts.filter(|x| x.offload > 0.0 && ram_bytes > 0)?;
    let order = x.order_of(&t.info.name, &t.info.dims)?;
    let n = order.len() as u64;
    let resident = x.resident(n as u32);
    // The kernel that copies an expert into a page moves 16 bytes at a time.
    let pages = b.is_multiple_of(16 * n) && n <= MOST_EXPERTS && u64::from(resident) < n;
    pages.then(|| (order, resident, b / n))
}

/// Purpose: This function gives the layer a tensor's name says it is in: `blk.<layer>.`.
fn layer_of(name: &str) -> Option<u32>
{
    name.strip_prefix("blk.")?.split_once('.')?.0.parse().ok()
}

/// Purpose: This function names one part file of the model a plan is made for.
///
/// Inputs:
/// - `p`: the part's path.
/// - `id`: what the program checks before trusting the offsets.
///
/// Outputs: the part file.
fn part_file(
    p: &std::path::Path,
    id: &PartIdentity,
) -> PartFile
{
    PartFile {
        file_name: p.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default(),
        identity: id.clone(),
    }
}

/// Purpose: This function gives the region whose entries say what is in `r`: itself, or for
/// one a later instance uses, the first instance's it stands for.
fn first_of(
    r: &Region,
    copies: &[InstanceRegions],
) -> Region
{
    let of = copies.iter().flat_map(|c| &c.regions).find(|(_, copy)| *copy == r.id).map_or(r.id, |(of, _)| *of);
    Region { id: of, ..r.clone() }
}

/// Purpose: This function gives the bytes a region has when the model is added: all of it,
/// or the pieces one that grows starts with.
fn taken_at_add(
    entries: &[AddressEntry],
    r: &Region,
) -> u64
{
    match r.start {
        Some(start) => grow::extents(entries, r.id, Grown::default(), start).iter().map(|e| e.bytes).sum(),
        None => r.bytes,
    }
}

/// Purpose: This function says what a CUDA plan's KV cache and recurrent state start with
/// when they are larger than that, so programs grow them as they need.
///
/// Inputs:
/// - `others`: the layout's non-weight tensors.
/// - `target`: the machine.
/// - `tiers`: `--kv-start`.
///
/// Outputs: the cells and states, or `None` when all of both is taken at once: not on CUDA,
/// the whole is no larger, or the tensors do not all have the same rows.
fn start_of(
    others: &[PlanTensor],
    target: &Target,
    tiers: &KvTiers,
) -> Option<Grown>
{
    if !matches!(target, Target::Cuda { .. }) {
        return None;
    }
    let rows = |role: Role| {
        let of: Vec<&PlanTensor> = others.iter().filter(|t| t.role == role).collect();
        let most = of.first().and_then(|t| t.dims.last().copied()).unwrap_or(0);
        let even = of.iter().all(|t| t.dims.last() == Some(&most) && most > 0 && t.bytes % most == 0);
        even.then(|| (most, of.iter().map(|t| t.bytes / most.max(1)).sum::<u64>()))
    };
    let (cells, cell) = rows(Role::Kv)?;
    let (states, _) = rows(Role::State)?;
    let fit = tiers.start.unwrap_or(KV_START) / cell.max(1);
    let start = Grown { cells: fit.max(tiers.page.unwrap_or(256)).min(cells), states: STATES_START.min(states) };
    (start != Grown { cells, states }).then_some(start)
}

/// Purpose: This function gives the VRAM a CUDA plan's tensors other than weights and the
/// KV cache take: the persistent ones packed in one region, and the scratch arena, as [`place`] lays them
/// out.
///
/// Inputs:
/// - `others`: the layout's non-weight tensors.
/// - `align`: the alignment of each tensor's offset.
/// - `start`: what the persistent ones start with, when they grow.
///
/// Outputs: the bytes.
fn cuda_state_bytes(
    others: &[PlanTensor],
    align: u64,
    start: Option<Grown>,
) -> u64
{
    let persistent = others.iter().filter(|t| t.role.persists() && t.role != Role::Kv).fold(0u64, |at, t| match start {
        Some(start) => {
            at + grow::piece_bytes(start.states, t.bytes / t.dims.last().copied().unwrap_or(1).max(1))
        }
        None => align_up(at, align) + t.bytes,
    });
    let requests: Vec<arena::Request> = others
        .iter()
        .filter(|t| t.role.per_step())
        .map(|t| arena::Request { name: t.name.clone(), bytes: t.bytes, align, first: t.first, last: t.last })
        .collect();
    let scratch = if requests.is_empty() { 0 } else { arena::assign(&requests).size };
    persistent + scratch
}

/// Purpose: This function gives the bytes KV cache tensors take packed one after another.
///
/// Inputs:
/// - `kv`: the KV cache tensors.
/// - `align`: the alignment of each tensor's offset.
/// - `cells`: the cells each tensor has in full.
/// - `n`: the cells each tensor keeps.
///
/// Outputs: the bytes.
fn packed_kv_bytes(
    kv: &[&PlanTensor],
    align: u64,
    cells: u64,
    n: u64,
) -> u64
{
    kv.iter().fold(0u64, |at, t| align_up(at, align) + n * (t.bytes / cells))
}

/// Purpose: This function works out how many cells of each KV cache tensor VRAM holds
/// on CUDA, when the cache does not fit beside the weights there and host memory can
/// take the rest: the VRAM the weights, the other persistent tensors and the scratch
/// leave, shared out a row of every cache tensor at a time.
///
/// Inputs:
/// - `regions`: the regions so far, the weights' and the expert pool's.
/// - `others`: the layout's non-weight tensors.
/// - `target`: the machine.
/// - `align`: the alignment of each tensor's offset in VRAM.
/// - `reserved`: the VRAM the expert pools of the instances after the first take.
/// - `instances`: the instances of the model, each with a cache of its own.
/// - `tiers`: `--kv-vram` caps the VRAM each cache takes, and `--kv-page` is the page
///   that always stays there, since a split of 0 cells means no split.
/// - `start`: what the cache and states start with, when they grow. VRAM holds the cells
///   there is room for now, though it does not take them yet.
///
/// Outputs: the cells VRAM holds of every cache tensor and the cells host memory does, or
/// `None` when the whole cache goes in VRAM: it fits, the target is not CUDA or gives no host memory, or the cache
/// tensors do not all have the same cells.
#[allow(clippy::too_many_arguments)]
fn kv_split(
    regions: &[Region],
    others: &[PlanTensor],
    target: &Target,
    align: u64,
    reserved: u64,
    instances: u64,
    tiers: &KvTiers,
    start: Option<Grown>,
) -> Option<(u64, u64)>
{
    let Target::Cuda { vram_bytes, ram_bytes } = *target else { return None };
    if ram_bytes == 0 {
        return None;
    }
    let kv: Vec<&PlanTensor> = others.iter().filter(|t| t.role == Role::Kv).collect();
    let cells = *kv.first()?.dims.last()?;
    if cells == 0 || kv.iter().any(|t| t.dims.last() != Some(&cells) || t.bytes % cells != 0) {
        return None;
    }
    let weights: u64 = regions.iter().filter(|r| r.kind == RegionKind::Vram).map(|r| r.bytes).sum::<u64>() + reserved;
    // Each instance has the other state and a cache of its own, so each cache gets its
    // share of what the weights and the others' state leave.
    let room = vram_bytes.saturating_sub(weights + instances * cuda_state_bytes(others, align, start)) / instances.max(1);
    if let Some(start) = start {
        return grown_split(&kv, cells, room, tiers, start);
    }
    let room = tiers.vram.map_or(room, |cap| room.min(cap));
    let packed = |n: u64| packed_kv_bytes(&kv, align, cells, n);
    if packed(cells) <= room {
        return None;
    }
    let per_cell: u64 = kv.iter().map(|t| t.bytes / cells).sum();
    let mut n = (room / per_cell.max(1)).min(cells);
    while n > 0 && packed(n) > room {
        n -= 1;
    }
    // Under --kv-vram a page stays in VRAM, since the kernels read a split of 0
    // as none.
    let n = match tiers.vram {
        Some(_) => n.max(tiers.page.unwrap_or(256).min(cells)),
        None => n,
    };
    Some((n, cells - n))
}

/// Purpose: This function shares a cache that grows between VRAM and host memory: how far
/// it may grow in each. VRAM's part stops at `--kv-vram` or what there is room for now, and
/// host memory's at `--kv-ram`, and at what the cache has past its start, so that a
/// conversation can go on there when the GPU turns out to have no more to give.
///
/// Inputs:
/// - `kv`: the cache tensors.
/// - `cells`: the cells each has for the longest conversation.
/// - `room`: the VRAM there is for them.
/// - `tiers`: `--kv-vram` and `--kv-ram`.
/// - `start`: what the cache starts with.
///
/// Outputs: the cells of each part, or `None` when the cache starts with all its cells.
fn grown_split(
    kv: &[&PlanTensor],
    cells: u64,
    room: u64,
    tiers: &KvTiers,
    start: Grown,
) -> Option<(u64, u64)>
{
    let per_cell: u64 = kv.iter().map(|t| t.bytes / cells).sum();
    let packed = |n: u64| kv.iter().map(|t| grow::piece_bytes(n, t.bytes / cells)).sum::<u64>();
    let room = room.min(tiers.vram.unwrap_or(KV_VRAM));
    if start.cells >= cells && packed(cells) <= room {
        return None;
    }
    let whole_pages = |n: u64| (n / SPLIT_CELLS * SPLIT_CELLS).max(SPLIT_CELLS).min(cells);
    let mut vram = (room / per_cell.max(1)).min(cells);
    while vram > SPLIT_CELLS && packed(vram) > room {
        vram -= 1;
    }
    let vram = whole_pages(vram);
    let past_start = cells - start.cells.min(vram).min(cells);
    let ram = whole_pages(tiers.ram.unwrap_or(KV_RAM) / per_cell.max(1)).min(past_start);
    (ram > 0).then_some((vram, ram))
}

/// Purpose: This function returns the largest single GPU buffer a target allows.
///
/// Inputs:
/// - `target`: the machine.
///
/// Outputs: the limit in bytes on Apple, or `None` on CPU and CUDA.
fn max_buffer_bytes_of(
    target: &Target,
) -> Option<u64>
{
    match target {
        Target::Apple { max_buffer_bytes, .. } => Some(*max_buffer_bytes),
        Target::Cpu { .. } | Target::Cuda { .. } => None,
    }
}

/// Purpose: This function returns the lowercase name of a kind of memory.
///
/// Inputs:
/// - `k`: the kind of memory.
///
/// Outputs: a name such as `vram` or `host`.
fn kind_name(
    k: RegionKind,
) -> &'static str
{
    match k {
        RegionKind::Mmap => "mmap",
        RegionKind::Host => "host",
        RegionKind::Vram => "vram",
        RegionKind::Unified => "unified",
    }
}

/// Purpose: This function returns the id the next memory region will get.
///
/// Inputs:
/// - `regions`: the regions made so far.
///
/// Outputs: the next id, or an error past 65535 regions.
fn next_id(
    regions: &[Region],
) -> Result<u16, PlanError>
{
    u16::try_from(regions.len()).map_err(|_| PlanError::Invariant("more than 65535 regions".into()))
}

/// Purpose: This function builds the address table entry for one model weight.
///
/// Inputs:
/// - `t`: the weight, with its part file and file offset.
/// - `bytes`: its size in bytes.
/// - `region`: the region it is placed in.
/// - `offset`: its offset from the region's base.
/// - `align`: the alignment `offset` has.
///
/// Outputs: the [`AddressEntry`].
fn weight_entry(
    t: &crate::load::TensorRef<'_>,
    bytes: u64,
    region: u16,
    offset: u64,
    align: u64,
) -> AddressEntry
{
    AddressEntry {
        tensor: t.info.name.clone(),
        role: Role::Weight,
        region,
        offset,
        bytes,
        align,
        ggml_type: t.info.kind,
        dims: t.info.dims.clone(),
        source: Source::File { part: t.part, file_offset: t.file_offset },
        live: None,
        spill: None,
        experts: None,
    }
}

/// Purpose: This struct holds one piece of a weight a plan copies from its file: a run of
/// file bytes and where they go.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Piece<'a> {
    /// The weight's name.
    pub tensor: &'a str,
    /// The region the bytes go in, and where in it.
    pub region: u16,
    pub offset: u64,
    /// How many bytes.
    pub bytes: u64,
    /// The part file they come from, and where in it.
    pub part: u16,
    pub file_offset: u64,
    /// When the file's bytes go in repacked: the layout, one of `crate::repack`'s, and
    /// the values in a row. The load repacks them, a row at a time.
    pub repack: Option<(u32, u64)>,
}

impl Plan {
    /// Purpose: This function gives every piece of weight the plan copies from its files,
    /// with where each goes: today one piece a weight read from a file.
    ///
    /// Inputs: none.
    ///
    /// Outputs: the pieces, in entry order.
    pub fn weight_pieces(&self) -> Vec<Piece<'_>>
    {
        let mut out = Vec::new();
        for e in self.entries.iter().filter(|e| e.role == Role::Weight) {
            let Source::File { part, file_offset } = e.source else { continue };
            let k = e.dims.first().copied().unwrap_or(0);
            let repack = crate::repack::rows_of(e.ggml_type, k).map(|_| (e.ggml_type, k));
            out.push(Piece { tensor: &e.tensor, region: e.region, offset: e.offset, bytes: e.bytes, part, file_offset, repack });
        }
        out
    }

    /// Purpose: This function writes the plan as pretty-printed JSON.
    ///
    /// Inputs: none.
    ///
    /// Outputs: the JSON text.
    pub fn to_json(&self) -> String
    {
        serde_json::to_string_pretty(self).expect("a plan always serializes")
    }

    /// Purpose: This function sets the plan's `table_hash` and checks its invariants.
    ///
    /// Inputs:
    /// - `model`: the model the plan was made from.
    ///
    /// Outputs: `Ok(())`, or [`PlanError::Invariant`] naming the first broken invariant.
    pub(super) fn seal(
        &mut self,
        model: &Model,
    ) -> Result<(), PlanError>
    {
        self.table_hash = self.compute_hash();
        self.check(model).map_err(PlanError::Invariant)
    }

    /// Purpose: This function computes the SHA-256 of the plan with its `table_hash`
    /// field empty.
    ///
    /// Inputs: none.
    ///
    /// Outputs: the hash in lowercase hex.
    fn compute_hash(&self) -> String
    {
        let mut copy = self.clone();
        copy.table_hash = String::new();
        let bytes = serde_json::to_vec(&copy).expect("a plan always serializes");
        Sha256::digest(&bytes).iter().map(|b| format!("{b:02x}")).collect()
    }

    /// Purpose: This function gives the entries' region that says what is in region `id`: the
    /// region itself, or the first instance's when `id` is a later instance's.
    pub(crate) fn laid_out_by(
        &self,
        id: u16,
    ) -> u16
    {
        self.instances.iter().flat_map(|i| &i.regions).find(|(_, copy)| *copy == id).map_or(id, |(of, _)| *of)
    }

    /// Purpose: This function gives the bytes a region has when the model is added: all of
    /// it, or the pieces one that grows starts with.
    pub fn taken_at_add(
        &self,
        r: &Region,
    ) -> u64
    {
        taken_at_add(&self.entries, &Region { id: self.laid_out_by(r.id), ..r.clone() })
    }

    /// Purpose: This function gives the addresses of a growing region that get memory when
    /// it grows from `from` to `to` (see [`grow::extents`]).
    pub fn extents(
        &self,
        id: u16,
        from: Grown,
        to: Grown,
    ) -> Vec<grow::Extent>
    {
        grow::extents(&self.entries, self.laid_out_by(id), from, to)
    }

    /// Purpose: This function gives what a growing region holds with the memory `to` takes
    /// (see [`grow::whole`]).
    pub fn whole(
        &self,
        id: u16,
        to: Grown,
    ) -> Grown
    {
        grow::whole(&self.entries, self.laid_out_by(id), to)
    }

    /// Purpose: This function finds one tensor's entry in the plan by name.
    ///
    /// Inputs:
    /// - `tensor`: the tensor's name.
    ///
    /// Outputs: the entry, or `None` when there is no such tensor.
    pub fn entry(
        &self,
        tensor: &str,
    ) -> Option<&AddressEntry>
    {
        self.entries.binary_search_by(|e| e.tensor.as_str().cmp(tensor)).ok().map(|i| &self.entries[i])
    }

    /// Purpose: This function checks that the plan keeps its invariants for the model it
    /// was made from.
    ///
    /// Inputs:
    /// - `model`: the model the plan was made from.
    ///
    /// Outputs: `Ok(())`, or an error naming the first broken invariant.
    pub fn check(
        &self,
        model: &Model,
    ) -> Result<(), String>
    {
        for (i, r) in self.regions.iter().enumerate() {
            if usize::from(r.id) != i {
                return Err(format!("region {} is at index {i}", r.id));
            }
        }
        for e in &self.entries {
            let r = self.regions.get(usize::from(e.region)).ok_or_else(|| format!("{} names region {}", e.tensor, e.region))?;
            if e.offset % e.align != 0 {
                return Err(format!("{} at {} is not aligned to {}", e.tensor, e.offset, e.align));
            }
            // A view of a cache tensor that spills spans both of its parts.
            let mut root = e;
            for _ in 0..self.entries.len() {
                match &root.role {
                    Role::View { of, .. } => match self.entry(of) {
                        Some(b) => root = b,
                        None => break,
                    },
                    _ => break,
                }
            }
            if e.offset + e.bytes > r.bytes && root.spill.is_none() {
                return Err(format!("{} ends at {} past region {} of {} bytes", e.tensor, e.offset + e.bytes, r.id, r.bytes));
            }
            if let Some(sp) = e.spill {
                let cells = e.dims.last().copied().unwrap_or(1);
                let row = e.bytes / sp.cells.max(1);
                let sr = self.regions.get(usize::from(sp.region)).ok_or_else(|| format!("{} spills to region {}", e.tensor, sp.region))?;
                let is_all = sp.cells + sp.rows(cells) >= cells || sp.more.is_some();
                if e.role != Role::Kv || !is_all || sp.offset + sp.rows(cells) * row > sr.bytes || sr.kind != RegionKind::Host {
                    return Err(format!("{} spills past host region {}", e.tensor, sp.region));
                }
            }
            let in_ram = r.kind == RegionKind::Host && matches!(self.target, Target::Cuda { .. });
            if e.role == Role::Weight && in_ram && e.experts.is_none() {
                return Err(format!("{} is in host memory, and every token needs it", e.tensor));
            }
            if let Some(x) = &e.experts {
                // Every expert once, the whole tensor in host memory.
                let n = e.dims.get(2).copied().unwrap_or(0);
                let mut seen = vec![false; n as usize];
                let whole = x.order.len() as u64 == n && x.order.iter().all(|id| (u64::from(*id) < n) && !std::mem::replace(&mut seen[usize::from(*id)], true));
                let paged = self.experts.as_ref().and_then(|p| p.layers.get(usize::from(x.row)));
                let fits = paged.is_some_and(|l| u64::from(l.experts) == n && l.pages == x.resident && x.page_at + x.stride <= l.page_bytes);
                if !fits || e.role != Role::Weight || !whole || u64::from(x.resident) >= n || r.kind != RegionKind::Host || x.stride * n != e.bytes {
                    return Err(format!("{} keeps its experts badly", e.tensor));
                }
            }
            if let (Backing::File { part, file_start }, Source::File { part: sp, file_offset }) = (r.backing, e.source) {
                if part != sp || file_start + e.offset != file_offset {
                    return Err(format!("{} is not at its file offset in its window", e.tensor));
                }
            }
        }
        let weights = self.entries.iter().filter(|e| e.role == Role::Weight).count();
        if weights != model.tensors().count() {
            return Err(format!("{weights} weight entries for {} tensors in the model", model.tensors().count()));
        }
        // Overlap: within one allocated region, two entries may share bytes only if both
        // are per-step and never alive together, or one is a view.
        let mut by_region: BTreeMap<u16, Vec<&AddressEntry>> = BTreeMap::new();
        for e in self.entries.iter().filter(|e| !matches!(e.role, Role::View { .. })) {
            by_region.entry(e.region).or_default().push(e);
        }
        for (id, mut es) in by_region {
            if matches!(self.regions[usize::from(id)].backing, Backing::File { .. }) {
                continue; // file bytes are disjoint by construction of the GGUF
            }
            es.sort_by_key(|e| e.offset);
            for (i, a) in es.iter().enumerate() {
                for b in es[i + 1..].iter().take_while(|b| b.offset < a.offset + a.bytes) {
                    let disjoint_in_time = match (a.live, b.live) {
                        (Some((af, al)), Some((bf, bl))) => al < bf || bl < af,
                        _ => false,
                    };
                    if !disjoint_in_time && a.bytes > 0 && b.bytes > 0 {
                        return Err(format!("{} and {} overlap in region {id}", a.tensor, b.tensor));
                    }
                }
            }
        }
        if let Some(step) = &self.step {
            for op in &step.ops {
                if let Some(n) = op.inputs.iter().chain(&op.outputs).find(|n| self.entry(n).is_none()) {
                    return Err(format!("a {} op names {n}, which has no entry", op.op));
                }
            }
        }
        if let Some(t) = &self.tokenizer {
            // Every id the tokenizer can give must index a row of the embedding table.
            if let Some(rows) = self.entry("token_embd.weight").and_then(|e| e.dims.get(1)) {
                if u64::from(t.tokens) > *rows || u64::from(t.embedding_rows) != *rows {
                    return Err(format!("the tokenizer defines {} tokens for {} rows, and token_embd.weight has {rows}", t.tokens, t.embedding_rows));
                }
            }
            if crate::tokenize::sha256_hex(&t.definition) != t.sha256 {
                return Err("the tokenizer's sha256 does not match its definition".into());
            }
        }
        if self.table_hash != self.compute_hash() {
            return Err("table_hash does not match the table".into());
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::load::preflight::tests::header_with;

    /// Purpose: This function builds a one-file test model of F32 weights.
    ///
    /// Inputs:
    /// - `n`: how many weights.
    /// - `elems`: the elements in each weight.
    ///
    /// Outputs: the [`Model`].
    fn model(
        n: usize,
        elems: u64,
    ) -> Model
    {
        Model::from_headers(&[("m.gguf".into(), header_bytes(n, elems, &[]))]).unwrap()
    }

    /// Purpose: This function builds the GGUF header of a test model of F32 weights.
    ///
    /// Inputs:
    /// - `n`: how many weights.
    /// - `elems`: the elements in each weight.
    /// - `extra`: more metadata entries, as `(key, type tag, encoded value)`.
    ///
    /// Outputs: the header bytes.
    fn header_bytes(
        n: usize,
        elems: u64,
        extra: &[(&str, u32, Vec<u8>)],
    ) -> Vec<u8>
    {
        let mut b = header_with("llama", None, extra);
        b[8..16].copy_from_slice(&(n as u64).to_le_bytes());
        let size = align_up(elems * 4, 32);
        for i in 0..n {
            let name = format!("w{i:03}");
            b.extend_from_slice(&(name.len() as u64).to_le_bytes());
            b.extend_from_slice(name.as_bytes());
            b.extend_from_slice(&1u32.to_le_bytes());
            b.extend_from_slice(&elems.to_le_bytes());
            b.extend_from_slice(&0u32.to_le_bytes());
            b.extend_from_slice(&(i as u64 * size).to_le_bytes());
        }
        b
    }

    /// Purpose: This function builds one non-weight test tensor.
    ///
    /// Inputs:
    /// - `name`: the tensor's name.
    /// - `role`: what it is for.
    /// - `bytes`: its size in bytes.
    /// - `first`: the first op that uses it.
    /// - `last`: the last op that uses it.
    ///
    /// Outputs: the [`PlanTensor`].
    fn t(
        name: &str,
        role: Role,
        bytes: u64,
        first: u32,
        last: u32,
    ) -> PlanTensor
    {
        PlanTensor { name: name.into(), role, dims: vec![bytes / 4], ggml_type: 0, bytes, first, last }
    }

    /// Purpose: This function lists a small test layout with one tensor of every
    /// non-weight role.
    ///
    /// Inputs: none.
    ///
    /// Outputs: the tensors.
    fn others() -> Vec<PlanTensor>
    {
        vec![
            t("inp_tokens", Role::Input, 64, 0, 1),
            // Sixteen cells of 64 f32 values each, as a cache is laid out.
            PlanTensor { dims: vec![64, 16], ..t("cache_k_l0", Role::Kv, 4096, 0, 0) },
            PlanTensor { dims: vec![64, 16], ..t("cache_v_l0", Role::Kv, 4096, 0, 0) },
            t("x0", Role::Scratch, 1024, 1, 2),
            t("x1", Role::Scratch, 1024, 3, 4),
            t("logits", Role::Output, 512, 4, 5),
            PlanTensor { name: "x0_view".into(), role: Role::View { of: "x0".into(), byte_offset: 256, nb: [4, 256, 256, 256] }, dims: vec![64], ggml_type: 0, bytes: 256, first: 2, last: 2 },
        ]
    }

    #[test]
    fn apple_maps_weights_and_allocates_the_rest_unified()
    {
        let m = model(4, 1024);
        let p = place(&m, &others(), &Target::apple(1 << 30, 1 << 30)).unwrap();
        assert!(p.entries.iter().filter(|e| e.role == Role::Weight).all(|e| p.regions[usize::from(e.region)].kind == RegionKind::Mmap));
        assert!(p.entries.iter().filter(|e| e.role != Role::Weight).all(|e| p.regions[usize::from(e.region)].kind == RegionKind::Unified));
        assert_eq!(p.site, ExecSite::Metal);
    }

    #[test]
    fn apple_over_budget_does_not_fit()
    {
        let m = model(4, 1024);
        let err = place(&m, &others(), &Target::apple(10_000, 1 << 30)).unwrap_err();
        assert!(matches!(err, PlanError::DoesNotFit { .. }), "{err:?}");
    }

    #[test]
    fn apple_windows_split_at_the_buffer_limit()
    {
        // 8 weights of 64 KiB against a 160 KiB buffer limit and 16 KiB pages.
        let m = model(8, 16384);
        let p = place(&m, &[], &Target::Apple { unified_bytes: 1 << 30, max_buffer_bytes: 160 * 1024, page_bytes: 16384 }).unwrap();
        let mapped = p.regions.iter().filter(|r| r.kind == RegionKind::Mmap).count();
        assert!(mapped > 1, "{mapped} windows");
        assert!(p.regions.iter().all(|r| r.bytes <= 160 * 1024));
    }

    #[test]
    fn cpu_mmap_offsets_equal_file_offsets()
    {
        let m = model(4, 1024);
        let p = place(&m, &others(), &Target::cpu(1 << 30)).unwrap();
        for e in p.entries.iter().filter(|e| e.role == Role::Weight) {
            let Source::File { file_offset, .. } = e.source else { panic!("weights come from the file") };
            assert_eq!(e.offset, file_offset, "{}", e.tensor);
        }
        assert!(p.entries.iter().filter(|e| e.role != Role::Weight).all(|e| p.regions[usize::from(e.region)].kind == RegionKind::Host));
    }

    #[test]
    fn cuda_fit_all_vram()
    {
        let m = model(4, 1024);
        let p = place(&m, &others(), &Target::cuda(1 << 30, 0)).unwrap();
        assert!(p.regions.iter().all(|r| r.kind == RegionKind::Vram));
        assert!(p.entries.iter().all(|e| e.offset % 256 == 0 || matches!(e.role, Role::View { .. })));
    }

    #[test]
    fn kv_vram_caps_the_cache_in_vram_and_keeps_a_page_there()
    {
        // The cache, two tensors of 16 cells of 256 bytes, fits in VRAM until
        // --kv-vram caps it; a page of 4 cells stays there even at 0.
        let m = model(4, 1024);
        let target = Target::cuda(1 << 30, 1 << 30);
        let kv = |vram: u64| KvTiers { vram: Some(vram), page: Some(4), disk: None, start: None, ram: None };
        let capped = place_with(&m, &others(), &target, &Placement { kv: kv(2 * 8 * 256), ..Placement::default() }).unwrap();
        let sp = capped.entry("cache_k_l0").unwrap().spill.expect("the cache spills under the cap");
        assert_eq!(sp.cells, 8, "half of each tensor's cells in VRAM: {sp:?}");
        assert_eq!(capped.kv, kv(2 * 8 * 256), "the plan carries the tiers for the compiler");
        let none = place_with(&m, &others(), &target, &Placement { kv: kv(0), ..Placement::default() }).unwrap();
        assert_eq!(none.entry("cache_k_l0").unwrap().spill.unwrap().cells, 4);
        let free = place_with(&m, &others(), &target, &Placement::default()).unwrap();
        assert!(free.entry("cache_k_l0").unwrap().spill.is_none() && free.kv.is_default());
    }

    #[test]
    fn cuda_over_vram_without_host_memory_does_not_fit()
    {
        let m = model(4, 1024);
        let err = place(&m, &others(), &Target::cuda(4096, 0)).unwrap_err();
        assert!(matches!(err, PlanError::DoesNotFitVram { ram: 0, .. }), "{err:?}");
        assert!(err.to_string().contains("no host memory"), "{err}");
    }

    #[test]
    fn cuda_puts_the_cache_that_does_not_fit_in_host_memory_and_never_the_weights()
    {
        // Four weights of 4 KiB; the KV cache, two tensors of 16 cells of 256 bytes,
        // and scratch take 8 KiB + 2 KiB of VRAM.
        let m = model(4, 1024);
        let all = place(&m, &others(), &Target::cuda(1 << 30, 1 << 30)).unwrap();
        assert!(all.regions.iter().all(|r| r.kind == RegionKind::Vram), "a model that fits stays in VRAM");
        assert!(all.notes.is_empty());
        let bare = place(&m, &others(), &Target::cuda(1 << 30, 0)).unwrap();
        assert_eq!((&all.regions, &all.entries), (&bare.regions, &bare.entries), "host memory changes nothing when unused");

        // Weights keep VRAM first; what is too little for the cache takes part of it.
        let vram = 4 * 4096 + 2048 + 2 * 6 * 256;
        let p = place(&m, &others(), &Target::cuda(vram, 1 << 30)).unwrap();
        let kind = |e: &AddressEntry| p.regions[usize::from(e.region)].kind;
        assert!(p.entries.iter().filter(|e| e.role == Role::Weight).all(|e| kind(e) == RegionKind::Vram), "every weight is in VRAM");
        let k = p.entry("cache_k_l0").unwrap();
        let sp = k.spill.expect("the cache spills");
        assert!((1..16).contains(&sp.cells) && k.bytes == sp.cells * 256, "part of its sixteen cells in VRAM: {sp:?}");
        let used = p.totals.allocated["vram"];
        assert!(used <= vram && vram - used < 2 * 256, "as many cells as fit: {used} of {vram}");
        assert_eq!(p.regions[usize::from(sp.region)].kind, RegionKind::Host);
        assert_eq!(sp.offset % 4096, 0, "each spill starts on a page");
        let v = p.entry("cache_v_l0").unwrap().spill.unwrap();
        assert_eq!(v.region, sp.region);
        assert!(v.offset >= sp.offset + (16 - sp.cells) * 256 && v.offset % 4096 == 0);
        assert!(p.totals.allocated["vram"] <= vram);
        assert!(p.notes.iter().any(|n| n.contains(&format!("holds {} tokens in VRAM", sp.cells))), "{:?}", p.notes);
        assert!(p.entries.iter().filter(|e| matches!(e.role, Role::Input | Role::Scratch | Role::Output)).all(|e| kind(e) == RegionKind::Vram), "scratch stays in VRAM");
        p.check(&m).unwrap();

        // Every token needs the weights, so a target without VRAM for them is refused, with
        // room in host memory or not.
        let tight = 2 * 4096 + 2048;
        let refused = place(&m, &others(), &Target::cuda(tight, 1 << 30)).unwrap_err();
        assert!(matches!(refused, PlanError::DoesNotFitVram { have, .. } if have == tight), "{refused:?}");
        assert!(refused.to_string().contains("Every token needs these weights"), "{refused}");

        // A plan with a weight there is not one to run.
        let mut moved = p.clone();
        let host = moved.regions.iter().find(|r| r.kind == RegionKind::Host).unwrap().id;
        moved.entries.iter_mut().find(|e| e.role == Role::Weight).unwrap().region = host;
        assert!(moved.check(&m).unwrap_err().contains("is in host memory"));

        // The host memory must hold the cache's cells past VRAM, which are taken when the
        // model is added.
        let no_room = place(&m, &others(), &Target::cuda(vram, 1)).unwrap_err();
        assert!(matches!(no_room, PlanError::DoesNotFit { have: 1, .. }), "{no_room:?}");
    }

    #[test]
    fn a_cache_larger_than_it_starts_with_is_laid_out_whole_and_taken_in_part()
    {
        let m = model(2, 1024);
        let gib = 1u64 << 30;
        // Two cache tensors of 4 GiB, a million cells of 4 KiB, and 36 states of 2 MiB.
        let grown = |name: &str, role: Role, row: u64, rows: u64| PlanTensor { dims: vec![row / 2, rows], ..t(name, role, row * rows, 0, 0) };
        let mut ts: Vec<PlanTensor> = others().into_iter().filter(|t| !t.role.persists()).collect();
        ts.push(grown("cache_k_l0", Role::Kv, 4096, 1 << 20));
        ts.push(grown("cache_v_l0", Role::Kv, 4096, 1 << 20));
        ts.push(grown("cache_s_l1", Role::State, PIECE, 36));
        let big = Target::cuda(24 * gib, 64 * gib);
        let p = place(&m, &ts, &big).unwrap();
        p.check(&m).unwrap();
        let r = p.regions.iter().find(|r| r.start.is_some()).expect("a region that grows");
        assert_eq!(r.start, Some(Grown { cells: 1 << 18, states: 8 }), "2 GiB of cache and 8 states");
        assert_eq!(r.bytes, 4 * gib + 36 * PIECE, "addresses for all it may take in VRAM");
        let ram = p.regions.iter().find(|r| r.kind == RegionKind::Host).expect("a part in RAM");
        assert_eq!((ram.bytes, p.taken_at_add(ram)), (2 * gib, 0), "up to 2 GiB of RAM, none of it yet");
        let sp = p.entry("cache_k_l0").unwrap().spill.unwrap();
        assert_eq!((sp.cells, sp.rows(1 << 20)), (1 << 19, 1 << 18));
        assert!(p.notes.iter().any(|n| n.contains("--kv-ram")), "it holds less than the window: {:?}", p.notes);
        // A window past the start but under the cap still has somewhere to go when VRAM runs out.
        let mid: Vec<PlanTensor> = ts.iter().map(|t| if t.role == Role::Kv { PlanTensor { dims: vec![2048, 3 << 17], bytes: 4096 * (3 << 17), ..t.clone() } } else { t.clone() }).collect();
        let q = place(&m, &mid, &big).unwrap();
        q.check(&m).unwrap();
        let sp = q.entry("cache_k_l0").unwrap().spill.unwrap();
        assert_eq!((sp.cells, sp.rows(3 << 17)), (3 << 17, 1 << 17));
        assert_eq!(p.taken_at_add(r), 2 * gib + 8 * PIECE);
        assert!(p.entries.iter().filter(|e| e.region == r.id).all(|e| e.offset % PIECE == 0), "each tensor on a piece of its own");
        // It fits where the whole would not, and only what it starts with counts.
        let small = Target::cuda(9 * gib, 0);
        assert!(place(&m, &ts, &small).unwrap().totals.allocated["vram"] < 3 * gib);
        // --kv-start sets another size; as much as the whole, with few states, leaves nothing to grow.
        let with = |start: u64, ts: &[PlanTensor]| place_with(&m, ts, &big, &Placement { kv: KvTiers { start: Some(start), ..KvTiers::default() }, ..Placement::default() }).unwrap();
        assert_eq!(with(gib, &ts).regions.iter().find_map(|r| r.start).unwrap().cells, 1 << 17);
        ts.pop();
        assert!(with(8 * gib, &ts).regions.iter().all(|r| r.start.is_none()));
        assert!(place(&m, &ts, &Target::cpu(64 * gib)).unwrap().regions.iter().all(|r| r.start.is_none()), "only on CUDA");
    }

    #[test]
    fn scratch_reuses_bytes_and_views_follow_their_base()
    {
        let m = model(1, 64);
        let p = place(&m, &others(), &Target::cpu(1 << 30)).unwrap();
        let (x0, x1) = (p.entry("x0").unwrap(), p.entry("x1").unwrap());
        assert_eq!(x0.offset, x1.offset, "never alive together, so they share bytes");
        let v = p.entry("x0_view").unwrap();
        assert_eq!((v.region, v.offset), (x0.region, x0.offset + 256));
    }

    #[test]
    fn region_ids_dense_ordered_and_one_entry_per_weight()
    {
        let m = model(3, 1024);
        let p = place(&m, &others(), &Target::cuda(1 << 30, 0)).unwrap();
        for (i, r) in p.regions.iter().enumerate() {
            assert_eq!(usize::from(r.id), i);
        }
        assert_eq!(p.entries.iter().filter(|e| e.role == Role::Weight).count(), 3);
        p.check(&m).unwrap();
    }

    #[test]
    fn plan_is_deterministic_and_round_trips_json()
    {
        let m = model(4, 1024);
        let a = place(&m, &others(), &Target::apple(1 << 30, 1 << 30)).unwrap();
        let b = place(&m, &others(), &Target::apple(1 << 30, 1 << 30)).unwrap();
        assert_eq!(a.to_json(), b.to_json());
        // Scratch placement ignores input order; persistent tensors keep layout order,
        // which is layer order, on purpose.
        let mut scratch_reversed = others();
        scratch_reversed[3..6].reverse();
        let c = place(&m, &scratch_reversed, &Target::apple(1 << 30, 1 << 30)).unwrap();
        assert_eq!(a.entries, c.entries);
        let v: serde_json::Value = serde_json::from_str(&a.to_json()).unwrap();
        assert_eq!(v["schema_version"], SCHEMA_VERSION);
        assert_eq!(v["entries"].as_array().unwrap().len(), a.entries.len());
        assert!(v.get("tokenizer").is_none(), "a plan made without a tokenizer leaves the key out");
    }

    #[test]
    fn the_table_hash_covers_the_tokenizer()
    {
        let m = model(2, 1024);
        let bare = place(&m, &[], &Target::cpu(1 << 30)).unwrap();
        let definition = r#"{"model":{"type":"WordLevel"}}"#.to_owned();
        let t = TokenizerPlan {
            kind: "gpt2".into(),
            tokens: 8,
            embedding_rows: 8,
            bos: None,
            eos: Some(2),
            stop: vec![2],
            sha256: crate::tokenize::sha256_hex(&definition),
            turns: Default::default(),
            definition,
        };
        let mut with = bare.clone();
        with.tokenizer = Some(t.clone());
        with.seal(&m).unwrap();
        assert_ne!(with.table_hash, bare.table_hash, "a different tokenizer is a different plan");
        let v: serde_json::Value = serde_json::from_str(&with.to_json()).unwrap();
        assert_eq!(v["tokenizer"]["stop"], serde_json::json!([2]));

        let mut tampered = with.clone();
        tampered.tokenizer = Some(TokenizerPlan { definition: "{}".into(), ..t });
        assert!(tampered.check(&m).is_err(), "a definition that does not match its sha256 is refused");
    }

    #[test]
    fn fingerprint_changes_with_header()
    {
        let a = model(2, 1024);
        let b = model(2, 2048);
        let pa = place(&a, &[], &Target::cpu(1 << 30)).unwrap();
        let pb = place(&b, &[], &Target::cpu(1 << 30)).unwrap();
        assert_ne!(pa.model.parts[0].identity.header_sha256, pb.model.parts[0].identity.header_sha256);
        assert_ne!(pa.table_hash, pb.table_hash);
    }

    #[test]
    fn a_tampered_plan_fails_its_check()
    {
        let m = model(2, 1024);
        let mut p = place(&m, &others(), &Target::cuda(1 << 30, 0)).unwrap();
        p.entries[0].offset += 1;
        assert!(p.check(&m).is_err());
    }

    #[test]
    fn a_view_of_nothing_is_refused()
    {
        let m = model(1, 64);
        let bad = [PlanTensor { name: "v".into(), role: Role::View { of: "missing".into(), byte_offset: 0, nb: [4, 4, 4, 4] }, dims: vec![1], ggml_type: 0, bytes: 4, first: 0, last: 0 }];
        assert!(matches!(place(&m, &bad, &Target::cpu(1 << 30)).unwrap_err(), PlanError::BadView { .. }));
    }

    /// Purpose: This function builds a test MoE model of F32 weights: two layers of gate,
    /// up and down expert tensors, each 8 by 2 values for each of 4 experts, and one
    /// ordinary weight.
    fn moe_model() -> Model
    {
        let mut tensors: Vec<(String, Vec<u64>)> = Vec::new();
        for l in 0..2 {
            for m in ["gate", "up", "down"] {
                tensors.push((format!("blk.{l}.ffn_{m}_exps.weight"), vec![8, 2, 4]));
            }
        }
        tensors.push(("output_norm.weight".into(), vec![8]));
        let mut b = header_with("llama", None, &[]);
        b[8..16].copy_from_slice(&(tensors.len() as u64).to_le_bytes());
        let mut at = 0u64;
        for (name, dims) in &tensors {
            b.extend_from_slice(&(name.len() as u64).to_le_bytes());
            b.extend_from_slice(name.as_bytes());
            b.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for d in dims {
                b.extend_from_slice(&d.to_le_bytes());
            }
            b.extend_from_slice(&0u32.to_le_bytes());
            b.extend_from_slice(&at.to_le_bytes());
            at += align_up(dims.iter().product::<u64>() * 4, 32);
        }
        Model::from_headers(&[("m.gguf".into(), b)]).unwrap()
    }

    #[test]
    fn offloaded_experts_stay_whole_in_host_memory_and_are_paged_through_a_region()
    {
        let m = moe_model();
        let experts = Experts { order: vec![vec![2, 0, 3, 1], vec![1, 2, 3, 0]], offload: 0.5 };
        let p = place_with(&m, &others(), &Target::cuda(1 << 30, 1 << 30), &Placement { experts: Some(experts.clone()), instances: 1, ..Placement::default() }).unwrap();
        let gate = p.entry("blk.0.ffn_gate_exps.weight").unwrap();
        let x = gate.experts.as_ref().expect("its experts are offloaded");
        assert_eq!((x.order.clone(), x.resident, x.stride, gate.bytes), (vec![2, 0, 3, 1], 2, 64, 256));
        assert_eq!(p.regions[usize::from(gate.region)].kind, RegionKind::Host, "the whole tensor, in host memory");
        assert!(p.entry("output_norm.weight").unwrap().experts.is_none(), "an ordinary weight is as it was");
        assert!(p.notes.iter().any(|n| n.contains("MoE expert")), "{:?}", p.notes);
        // The VRAM they are paged through is a region of the plan, a layer's pages after
        // another's, a page for an expert's 64 bytes of each of three tensors.
        let pool = p.experts.as_ref().expect("the plan has a pool");
        assert_eq!(pool.layers.iter().map(|l| (l.layer, l.experts, l.pages)).collect::<Vec<_>>(), [(0, 4, 2), (1, 4, 2)]);
        let up = p.entry("blk.1.ffn_up_exps.weight").unwrap().experts.as_ref().unwrap();
        assert_eq!((up.row, pool.layers[1].page_bytes), (1, 3 * 256));
        let parts: std::collections::BTreeSet<u64> =
            p.entries.iter().filter_map(|e| e.experts.as_ref()).filter(|x| x.row == 1).map(|x| x.page_at).collect();
        assert_eq!(parts.into_iter().collect::<Vec<_>>(), [0, 256, 512], "each tensor has its place in a page");
        let region = &p.regions[usize::from(pool.region)];
        assert_eq!((region.kind, region.bytes), (RegionKind::Vram, pool.stages[1] + 6 * EXPERT_ALIGN));
        assert_eq!(p.totals.allocated["vram"], p.regions.iter().filter(|r| r.kind == RegionKind::Vram).map(|r| r.bytes).sum::<u64>());
        let vram = p.totals.allocated["vram"];
        let tight = place_with(&m, &others(), &Target::cuda(vram - 1, 1 << 30), &Placement { experts: Some(experts.clone()), instances: 1, ..Placement::default() });
        assert!(!matches!(tight, Ok(ref t) if t.entries.iter().all(|e| e.spill.is_none())), "the pool counts against VRAM");
        // Each instance has a pool of its own.
        let two = place_with(&m, &others(), &Target::cuda(1 << 30, 1 << 30), &Placement { experts: Some(experts.clone()), instances: 2, ..Placement::default() }).unwrap();
        let copy = two.instances[0].regions.iter().find(|(of, _)| *of == pool.region).expect("a second pool").1;
        assert_eq!(two.laid_out_by(copy), pool.region);

        // No order: the program starts from id order.
        let p = place_with(&m, &others(), &Target::cuda(1 << 30, 1 << 30), &Placement { experts: Some(Experts { order: Vec::new(), offload: 0.25 }.clone()), instances: 1, ..Placement::default() }).unwrap();
        let x = p.entry("blk.1.ffn_down_exps.weight").unwrap().experts.clone().unwrap();
        assert_eq!((x.order, x.resident), (vec![0, 1, 2, 3], 3));

        // Nothing offloaded, or no host memory: every tensor is as it was.
        let none = Experts { offload: 0.0, ..experts.clone() };
        let p = place_with(&m, &others(), &Target::cuda(1 << 30, 1 << 30), &Placement { experts: Some(none.clone()), instances: 1, ..Placement::default() }).unwrap();
        assert!(p.entries.iter().all(|e| e.experts.is_none()));
        let p = place_with(&m, &others(), &Target::cuda(1 << 30, 0), &Placement { experts: Some(experts.clone()), instances: 1, ..Placement::default() }).unwrap();
        assert!(p.entries.iter().all(|e| e.experts.is_none()));
    }

    #[test]
    fn on_cuda_q4k_and_q6k_weights_are_repacked_and_elsewhere_kept()
    {
        // One q6_K weight of 512 values a row by 3 rows, and one f32.
        let tensors: [(&str, u32, Vec<u64>); 3] = [("w.q6", 14, vec![512, 3]), ("w.f32", 0, vec![8]), ("w.q4", 12, vec![256, 2])];
        let mut b = header_with("llama", None, &[]);
        b[8..16].copy_from_slice(&(tensors.len() as u64).to_le_bytes());
        let mut at = 0u64;
        for (name, kind, dims) in &tensors {
            b.extend_from_slice(&(name.len() as u64).to_le_bytes());
            b.extend_from_slice(name.as_bytes());
            b.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for d in dims {
                b.extend_from_slice(&d.to_le_bytes());
            }
            b.extend_from_slice(&kind.to_le_bytes());
            b.extend_from_slice(&at.to_le_bytes());
            at += 4096;
        }
        let m = Model::from_headers(&[("m.gguf".into(), b)]).unwrap();
        let p = place(&m, &others(), &Target::cuda(1 << 30, 1 << 30)).unwrap();
        let e = p.entry("w.q6").unwrap();
        assert_eq!(e.ggml_type, crate::repack::Q6_K_R);
        assert_eq!(e.bytes, 3 * crate::repack::q6k_r_row_bytes(512), "three padded rows");
        let piece = p.weight_pieces().into_iter().find(|q| q.tensor == "w.q6").unwrap();
        assert_eq!(piece.repack, Some((crate::repack::Q6_K_R, 512)));
        assert_eq!(p.entry("w.f32").unwrap().ggml_type, 0);
        let q4 = p.entry("w.q4").unwrap();
        assert_eq!((q4.ggml_type, q4.bytes), (crate::repack::Q4_K_R, 2 * 144), "q4_K_r rows are q4_K's size");
        let apple = place(&m, &others(), &Target::apple(1 << 30, 1 << 30)).unwrap();
        assert_eq!(apple.entry("w.q6").unwrap().ggml_type, 14, "a mapped file keeps its layout");
    }

    #[test]
    fn each_instance_has_its_own_cache_and_scratch_and_shares_the_weights()
    {
        let m = model(4, 64);
        let one = place(&m, &others(), &Target::cuda(1 << 30, 1 << 30)).unwrap();
        let three = place_with(&m, &others(), &Target::cuda(1 << 30, 1 << 30), &Placement { experts: None, instances: 3, ..Placement::default() }).unwrap();
        assert_eq!(three.instances.len(), 2, "two more instances");
        let weights: Vec<u16> = three.entries.iter().filter(|e| e.role == Role::Weight).map(|e| e.region).collect();
        for inst in &three.instances {
            for (of, copy) in &inst.regions {
                assert!(!weights.contains(of), "weights are shared");
                let (a, b) = (&three.regions[usize::from(*of)], &three.regions[usize::from(*copy)]);
                assert_eq!((a.kind, a.bytes, a.align), (b.kind, b.bytes, b.align));
                assert!(three.entries.iter().all(|e| e.region != *copy), "a copy is named by no entry");
            }
        }
        let kv = three.entries.iter().find(|e| e.role == Role::Kv).unwrap().region;
        for i in &three.instances {
            assert!(i.regions.iter().any(|(of, _)| *of == kv), "every instance has a cache");
        }
        let vram = |p: &Plan| p.totals.allocated.get("vram").copied().unwrap_or(0);
        assert!(vram(&three) > vram(&one), "the copies are counted");
        let apple = place_with(&m, &others(), &Target::apple(1 << 30, 1 << 30), &Placement { experts: None, instances: 3, ..Placement::default() }).unwrap();
        assert!(apple.instances.is_empty(), "an NVIDIA GPU's only, for now");
    }

    #[test]
    fn the_share_offloaded_rounds_to_whole_experts()
    {
        let x = |offload| Experts { order: Vec::new(), offload };
        assert_eq!(x(0.0).resident(128), 128);
        assert_eq!(x(0.25).resident(128), 96);
        assert_eq!(x(0.3).resident(128), 90);
        assert_eq!(x(1.0).resident(128), 0);
        assert_eq!(x(2.0).resident(128), 0);
    }

}
