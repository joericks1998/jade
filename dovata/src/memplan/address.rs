//! Author: Joe Ricks
//! File: src/memplan/address.rs
//! Description: Gives every tensor a memory region and byte offset, and checks the result.

use std::collections::BTreeMap;
use std::fmt;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use super::graph::Step;
use crate::arena;
use crate::layout::LayoutError;
use crate::load::{Model, PartIdentity};
use crate::target::{ExecSite, RegionKind, Target};
use crate::tokenize::TokenizerPlan;
use crate::window;

/// The version of the plan's JSON form. Bumped on any change the compiler must notice.
/// Version 2 added the tokenizer.
pub const SCHEMA_VERSION: u32 = 2;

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
    /// On CUDA, what must be in VRAM does not fit there: the KV cache, scratch and,
    /// when the target gives no host memory (`ram` 0), every weight.
    DoesNotFitVram { need: u64, have: u64, ram: u64 },
    /// One tensor is larger than a GPU buffer can be.
    TooLargeForBuffer { tensor: String, bytes: u64, limit: u64 },
    /// A weight's size cannot be computed, because its `ggml_type` is unknown or its
    /// shape does not divide into blocks.
    UnsizedWeight { tensor: String, ggml_type: u32 },
    /// A view names a tensor that does not exist, or views form a cycle.
    BadView { tensor: String, of: String },
    /// A tensor name is used twice.
    DuplicateName(String),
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
            PlanError::DoesNotFitVram { need, have, ram: 0 } => write!(
                f,
                "the model needs {} of VRAM and the target has {}, and gives no host memory to put \
                 the weights that do not fit in. Give the target host memory, or use a smaller \
                 quantization or a GPU with more memory.",
                gib(*need),
                gib(*have)
            ),
            PlanError::DoesNotFitVram { need, have, .. } => write!(
                f,
                "the KV cache and scratch need {} of VRAM and the target has {}. Weights that do not \
                 fit go in host memory, but these must be in VRAM: use a shorter context, fewer \
                 tokens a step, or a GPU with more memory.",
                gib(*need),
                gib(*have)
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
    let mut regions: Vec<Region> = Vec::new();
    let mut entries: Vec<AddressEntry> = Vec::new();
    let mut notes: Vec<String> = Vec::new();
    let mut totals = Totals::default();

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
            let (wins, which) = window::windows(&spans, limit, page_bytes).map_err(|e| match e {
                window::Error::TensorTooLarge { index, bytes, limit } => {
                    PlanError::TooLargeForBuffer { tensor: mine[index].0.info.name.clone(), bytes, limit }
                }
            })?;
            let first_id = regions.len();
            for w in &wins {
                regions.push(Region {
                    id: next_id(&regions)?,
                    kind: RegionKind::Mmap,
                    backing: Backing::File { part: part16, file_start: w.file_start },
                    bytes: w.bytes,
                    align: page_bytes,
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
        // copy reads each file front to back. When they do not all fit beside the KV
        // cache and scratch, the ones that do not go in one host region the GPU reads
        // over PCIe.
        let align = RegionKind::Vram.alloc_align();
        let mut ordered: Vec<_> = weights.iter().collect();
        ordered.sort_by_key(|(t, _)| (t.part, t.file_offset));
        let packed = |list: &[&(crate::load::TensorRef<'_>, u64)]| list.iter().fold(0u64, |at, (_, b)| align_up(at, align) + b);
        let (vram_bytes, ram_bytes) = match *target {
            Target::Cuda { vram_bytes, ram_bytes } => (vram_bytes, ram_bytes),
            _ => unreachable!("only CUDA copies weights"),
        };
        // With host memory, weights keep VRAM first and the KV cache takes what they
        // leave; without, the cache must fit in VRAM beside them.
        let rest = cuda_state_bytes(others, align, ram_bytes == 0);
        let mut host = Vec::new();
        if ram_bytes > 0 && packed(&ordered) + rest > vram_bytes {
            // The token embedding goes first when the output has its own weight: a step
            // reads only its tokens' rows of it. The rest keep file order, and VRAM takes
            // them until the next does not fit.
            let has_output = ordered.iter().any(|(t, _)| t.info.name == "output.weight");
            let (embd, mut keep): (Vec<_>, Vec<_>) = ordered.into_iter().partition(|(t, _)| has_output && t.info.name == "token_embd.weight");
            keep.extend(embd);
            let room = vram_bytes.saturating_sub(rest);
            let mut fit = 0;
            while fit < keep.len() && packed(&keep[..=fit]) <= room {
                fit += 1;
            }
            host = keep.split_off(fit);
            host.sort_by_key(|(t, _)| (t.part, t.file_offset));
            ordered = keep;
        }
        for (kind, list) in [(RegionKind::Vram, &ordered), (RegionKind::Host, &host)] {
            if kind == RegionKind::Host && list.is_empty() {
                continue;
            }
            let id = next_id(&regions)?;
            let mut at = 0u64;
            for (t, b) in list.iter() {
                at = align_up(at, align);
                entries.push(weight_entry(t, *b, id, at, align));
                at += b;
            }
            regions.push(Region { id, kind, backing: Backing::Alloc, bytes: at, align });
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
    let kv_cells = kv_split(&regions, others, target, align);
    let mut spill_region: Option<u16> = None;
    let page = 4096u64;
    // Persistent tensors, packed in layout order, which is layer order. On Apple a
    // region is one Metal buffer, so a new one starts when the next tensor would not fit.
    let mut current: Option<(u16, u64)> = None;
    for t in others.iter().filter(|t| t.role.persists()) {
        if let (Some(vram_cells), Role::Kv) = (kv_cells, &t.role) {
            let cells = *t.dims.last().unwrap_or(&1);
            let row = t.bytes / cells.max(1);
            let (id, at) = match current {
                Some((id, used)) => (id, align_up(used, align)),
                None => {
                    let id = next_id(&regions)?;
                    regions.push(Region { id, kind: alloc_kind, backing: Backing::Alloc, bytes: 0, align });
                    (id, 0)
                }
            };
            let sid = match spill_region {
                Some(sid) => sid,
                None => {
                    let sid = next_id(&regions)?;
                    regions.push(Region { id: sid, kind: RegionKind::Host, backing: Backing::Alloc, bytes: 0, align: page });
                    spill_region = Some(sid);
                    sid
                }
            };
            let sat = align_up(regions[usize::from(sid)].bytes, page);
            regions[usize::from(sid)].bytes = sat + (cells - vram_cells) * row;
            entries.push(AddressEntry {
                tensor: t.name.clone(),
                role: t.role.clone(),
                region: id,
                offset: at,
                bytes: vram_cells * row,
                align,
                ggml_type: t.ggml_type,
                dims: t.dims.clone(),
                source: Source::None,
                live: None,
                spill: Some(Spill { region: sid, offset: sat, cells: vram_cells }),
            });
            regions[usize::from(id)].bytes = at + vram_cells * row;
            current = Some((id, at + vram_cells * row));
            continue;
        }
        if t.bytes > buffer_limit {
            return Err(PlanError::TooLargeForBuffer { tensor: t.name.clone(), bytes: t.bytes, limit: buffer_limit });
        }
        let (id, at) = match current {
            Some((id, used)) if align_up(used, align) + t.bytes <= buffer_limit => (id, align_up(used, align)),
            _ => {
                let id = next_id(&regions)?;
                regions.push(Region { id, kind: alloc_kind, backing: Backing::Alloc, bytes: 0, align });
                (id, 0)
            }
        };
        entries.push(AddressEntry {
            tensor: t.name.clone(),
            role: t.role.clone(),
            region: id,
            offset: at,
            bytes: t.bytes,
            align,
            ggml_type: t.ggml_type,
            dims: t.dims.clone(),
            source: Source::None,
            live: None,
            spill: None,
        });
        regions[usize::from(id)].bytes = at + t.bytes;
        current = Some((id, at + t.bytes));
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
        regions.push(Region { id, kind: alloc_kind, backing: Backing::Alloc, bytes: placed.size, align });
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

    // ── Totals and fit ───────────────────────────────────────────────────────────
    for r in regions.iter().filter(|r| r.backing == Backing::Alloc) {
        *totals.allocated.entry(kind_name(r.kind).to_owned()).or_insert(0) += r.bytes;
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
                return Err(PlanError::DoesNotFitVram { need: vram, have: vram_bytes, ram: ram_bytes });
            }
            if host > ram_bytes {
                return Err(PlanError::DoesNotFit { need: host, have: ram_bytes, what: "host memory for the weights that do not fit in VRAM" });
            }
            let spilled: u64 = entries.iter().filter(|e| e.role == Role::Weight && regions[usize::from(e.region)].kind == RegionKind::Host).map(|e| e.bytes).sum();
            if spilled > 0 {
                notes.push(format!(
                    "{} of weights do not fit in the {} of VRAM given and are in host memory; the GPU \
                     reads them over PCIe every step, which is slower than VRAM",
                    gib(spilled),
                    gib(vram_bytes)
                ));
            }
            if let Some(sp) = entries.iter().find_map(|e| e.spill) {
                notes.push(format!(
                    "the KV cache holds {} tokens in VRAM and the rest in host memory, which takes \
                     memory as a conversation reaches it; past {} tokens the GPU reads cache cells \
                     over PCIe, which is slower",
                    sp.cells, sp.cells
                ));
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
            .map(|(p, id)| PartFile {
                file_name: p.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default(),
                identity: id.clone(),
            })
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
        table_hash: String::new(),
    };
    plan.seal(model)?;
    Ok(plan)
}

/// Purpose: This function gives the VRAM a CUDA plan's tensors other than weights take:
/// the persistent ones packed in one region, and the scratch arena, as [`place`] lays them
/// out.
///
/// Inputs:
/// - `others`: the layout's non-weight tensors.
/// - `align`: the alignment of each tensor's offset.
/// - `kv`: count the KV cache; leave it out to give what the rest takes.
///
/// Outputs: the bytes.
fn cuda_state_bytes(
    others: &[PlanTensor],
    align: u64,
    kv: bool,
) -> u64
{
    let persistent = others
        .iter()
        .filter(|t| t.role.persists() && (kv || t.role != Role::Kv))
        .fold(0u64, |at, t| align_up(at, align) + t.bytes);
    let requests: Vec<arena::Request> = others
        .iter()
        .filter(|t| t.role.per_step())
        .map(|t| arena::Request { name: t.name.clone(), bytes: t.bytes, align, first: t.first, last: t.last })
        .collect();
    let scratch = if requests.is_empty() { 0 } else { arena::assign(&requests).size };
    persistent + scratch
}

/// Purpose: This function works out how many cells of each KV cache tensor VRAM holds
/// on CUDA, when the cache does not fit beside the weights there and host memory can
/// take the rest: the VRAM the weights, the other persistent tensors and the scratch
/// leave, shared out a row of every cache tensor at a time.
///
/// Inputs:
/// - `regions`: the regions so far, the weights'.
/// - `others`: the layout's non-weight tensors.
/// - `target`: the machine.
/// - `align`: the alignment of each tensor's offset in VRAM.
///
/// Outputs: the cells VRAM holds of every cache tensor, or `None` when the whole cache
/// goes in VRAM: it fits, the target is not CUDA or gives no host memory, or the cache
/// tensors do not all have the same cells.
fn kv_split(
    regions: &[Region],
    others: &[PlanTensor],
    target: &Target,
    align: u64,
) -> Option<u64>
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
    let weights: u64 = regions.iter().filter(|r| r.kind == RegionKind::Vram).map(|r| r.bytes).sum();
    let room = vram_bytes.saturating_sub(weights + cuda_state_bytes(others, align, false));
    let packed = |n: u64| kv.iter().fold(0u64, |at, t| align_up(at, align) + n * (t.bytes / cells));
    if packed(cells) <= room {
        return None;
    }
    let per_cell: u64 = kv.iter().map(|t| t.bytes / cells).sum();
    let mut n = (room / per_cell.max(1)).min(cells);
    while n > 0 && packed(n) > room {
        n -= 1;
    }
    Some(n)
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
    }
}

impl Plan {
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
                if e.role != Role::Kv || sp.cells >= cells || sp.offset + (cells - sp.cells) * row > sr.bytes || sr.kind != RegionKind::Host {
                    return Err(format!("{} spills past host region {}", e.tensor, sp.region));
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
    fn cuda_over_vram_without_host_memory_does_not_fit()
    {
        let m = model(4, 1024);
        let err = place(&m, &others(), &Target::cuda(4096, 0)).unwrap_err();
        assert!(matches!(err, PlanError::DoesNotFitVram { ram: 0, .. }), "{err:?}");
        assert!(err.to_string().contains("no host memory"), "{err}");
    }

    #[test]
    fn cuda_puts_the_weights_that_do_not_fit_in_host_memory()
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

        // Weights that do not fit go to host memory too, and the cache gets only what
        // VRAM has left past them and the scratch.
        let tight = 2 * 4096 + 2048;
        let p = place(&m, &others(), &Target::cuda(tight, 1 << 30)).unwrap();
        let host_weights = p.entries.iter().filter(|e| e.role == Role::Weight && p.regions[usize::from(e.region)].kind == RegionKind::Host).count();
        assert_eq!(host_weights, 2);
        assert!(p.entry("cache_k_l0").unwrap().spill.unwrap().cells <= 1);
        p.check(&m).unwrap();

        let short = place(&m, &others(), &Target::cuda(vram, 4096)).unwrap_err();
        assert!(matches!(short, PlanError::DoesNotFit { .. }), "{short:?}");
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
}
