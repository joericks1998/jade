//! Author: Joe Ricks
//! File: src/host/mod.rs
//! Description: Runs dovata as the one process that holds models in memory, and lets
//! other programs start it, add and remove models, read what it holds, map their memory,
//! read its status and stop it.

use std::fmt;
use std::path::{Path, PathBuf};
#[cfg(all(feature = "host", unix))]
use std::ptr::NonNull;
#[cfg(all(feature = "host", unix))]
use std::sync::atomic::{AtomicU8, Ordering};

use serde::{Deserialize, Serialize};

use crate::hf_hub::{FetchOptions, Want};
use crate::layout::BindOptions;
use crate::load::{KvType, Model};
use crate::memplan::{Backing, Plan, Role};
use crate::target::{RegionKind, Target};

#[cfg(all(feature = "host", unix))]
mod client;
#[cfg(all(feature = "host", unix))]
mod cuda;
pub mod huge;
#[cfg(all(feature = "host", unix))]
mod memory;
#[cfg(all(feature = "host", unix))]
mod pool;
#[cfg(all(feature = "host", unix))]
mod record;
#[cfg(all(feature = "host", unix))]
mod server;
#[cfg(all(feature = "host", unix))]
mod signal;
mod state;
#[cfg(all(test, feature = "host", unix))]
mod tests;

#[cfg(all(feature = "host", unix))]
pub use client::start;
#[cfg(all(feature = "host", unix))]
pub use server::serve;
pub use state::{connect, FORMAT};

/// The longest name a model can have.
pub const MAX_NAME: usize = 48;

/// Purpose: This struct holds the running dovata process, as a program finds it. There
/// is one per user: every model is added to it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Process {
    /// The run directory, which holds the process's lock, its log and a record of every
    /// model it holds.
    dir: PathBuf,
    /// The process id.
    pid: u32,
}

/// Purpose: This struct holds what the dovata process needs to add a model: the
/// model's files, its layout, the step to plan for, and the model's name.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Spec {
    /// The model's name in the process. [`spec`] derives one from the model when none is
    /// given.
    pub name: String,
    /// Every part file of the model, part 1 first, as absolute paths.
    pub parts: Vec<PathBuf>,
    /// A layout file to use instead of dovata's built-in one.
    pub layout: Option<PathBuf>,
    /// The model's `tokenizer.json`, which the plan carries.
    pub tokenizer: PathBuf,
    /// The step to plan for.
    pub step: BindOptions,
    /// Plan for the CPU even when the machine has a GPU.
    pub cpu: bool,
    /// On an NVIDIA GPU, put nothing in host memory: no experts, and no KV cache.
    #[serde(default)]
    pub vram_only: bool,
    /// On an NVIDIA GPU, the most VRAM the model may use; `None` for all that is free.
    #[serde(default)]
    pub vram: Option<u64>,
    /// On an NVIDIA GPU, the share of each MoE layer's experts not kept in VRAM: the
    /// program keeps the ones its tokens pick most there; 0 keeps them all in VRAM.
    #[serde(default)]
    pub offload_experts: f64,
    /// The model's `expert_order` asset: each layer's experts, most picked first.
    #[serde(default)]
    pub expert_order: Option<PathBuf>,
    /// How many programs may run the model at once, each with a KV cache of its own.
    #[serde(default = "one")]
    pub instances: u32,
    /// How programs keep the KV cache in tiers: `--kv-vram`, `--kv-page`, `--kv-disk`.
    #[serde(default, skip_serializing_if = "crate::memplan::KvTiers::is_default")]
    pub kv: crate::memplan::KvTiers,
}

/// Purpose: This function gives 1, a spec's instances when it names none.
fn one() -> u32
{
    1
}

/// Purpose: This struct holds the options for starting the dovata process from code.
#[derive(Debug, Clone, Default)]
pub struct StartOptions {
    /// The `dovata` program to run. `None` uses `DOVATA_PROGRAM`, else `dovata` on
    /// `PATH`.
    pub program: Option<PathBuf>,
}

/// Purpose: This struct holds the options for adding a model to the dovata process.
#[derive(Debug, Clone)]
pub struct AddOptions {
    /// The model's name in the process. `None` derives one from the model, such as
    /// `qwen3-8b`.
    pub name: Option<String>,
    /// Which model of a Hugging Face repo to download. The default is the unquantized
    /// one; quantizing is a separate call, [`crate::quantize::quantize`].
    pub want: Want,
    /// The Hugging Face cache directory and access token.
    pub fetch: FetchOptions,
    /// A layout file to use instead of dovata's built-in one.
    pub layout: Option<PathBuf>,
    /// The model's `tokenizer.json`. `None` finds it the way
    /// [`crate::tokenize::find`] does: beside the model file, rebuilt from the GGUF's own
    /// tokenizer, in its Hub repo, or in its base model's repo.
    pub tokenizer: Option<PathBuf>,
    /// The step to plan for. The default is `dovata plan`'s: a KV cache as long as the
    /// model was trained for (`n_ctx` 0), in f16, 512 tokens per step, and
    /// logits for one of them.
    pub step: BindOptions,
    /// Plan for the CPU even when the machine has a GPU.
    pub cpu: bool,
    /// On an NVIDIA GPU, put nothing in host memory: no experts, and no KV cache.
    pub vram_only: bool,
    /// On an NVIDIA GPU, the most VRAM the model may use; `None` for all that is free.
    pub vram: Option<u64>,
    /// On an NVIDIA GPU, the share of each MoE layer's experts not kept in VRAM: the
    /// program keeps the ones its tokens pick most there; 0 keeps them all in VRAM.
    pub offload_experts: f64,
    /// The model's `expert_order` asset, each layer's experts most picked first, which
    /// the program starts from; `None` starts from id order.
    pub expert_order: Option<PathBuf>,
    /// How many programs may run the model at once, each with a KV cache, a spilled
    /// cache and a scratch arena of its own; the weights are shared. 1 by default.
    pub instances: u32,
    /// How programs keep the KV cache in tiers: its VRAM budget, page and swap file.
    pub kv: crate::memplan::KvTiers,
}

impl Default for AddOptions {
    /// Purpose: This function gives the default options for adding a model.
    ///
    /// Inputs: none.
    ///
    /// Outputs: options with no name, the unquantized model, the built-in layout,
    /// `dovata plan`'s step, and this machine's GPU when it has one.
    fn default() -> AddOptions
    {
        AddOptions {
            name: None,
            want: Want::Unquantized,
            fetch: FetchOptions::default(),
            layout: None,
            tokenizer: None,
            step: BindOptions { n_ctx: 0, n_tokens: 512, n_outputs: 32, kv_k: KvType::F16, kv_v: KvType::F16 },
            cpu: false,
            vram_only: false,
            vram: None,
            offload_experts: 0.0,
            expert_order: None,
            instances: 1,
            kv: crate::memplan::KvTiers::default(),
        }
    }
}

/// Purpose: This struct holds what the dovata process reports once it takes requests.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Ready {
    /// Its process id.
    pub pid: u32,
    /// Its run directory.
    pub dir: PathBuf,
    /// [`FORMAT`] in the process: the version of the files it writes there.
    pub format: u32,
    /// The dovata version the process runs, such as `3.2.2`.
    pub version: String,
}

/// Purpose: This enum holds the one line the dovata process started by [`start`] writes
/// to its standard output: that it is ready, or why it stopped.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StartLine {
    /// The process takes requests.
    Ready(Ready),
    /// The process could not start, and has exited.
    Error(String),
}

/// Purpose: This struct holds the dovata process's status: every model it holds, with
/// each one's memory region by region.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Status {
    /// The process id.
    pub pid: u32,
    /// The dovata version it runs.
    pub version: String,
    /// When the process started, in seconds since 1970.
    pub started_unix: u64,
    /// Every model it holds, sorted by name.
    pub models: Vec<ModelStatus>,
}

/// Purpose: This struct holds one model's status: its plan, its memory region by region
/// with how much of each is in physical memory, and the programs that mapped it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelStatus {
    /// The model's name in the process, such as `qwen3-8b`.
    pub name: String,
    /// When it was added, in seconds since 1970.
    pub added_unix: u64,
    /// Whether it is still loading.
    pub state: State,
    /// Which model it is.
    pub model: ModelInfo,
    /// The machine its plan is for.
    pub target: Target,
    /// The plan's table hash. A program's compiled offsets are right for this model
    /// only when they came from a plan with the same hash.
    pub table_hash: String,
    /// Every part file of the model, part 1 first, mapped whole.
    pub files: Vec<FileUse>,
    /// Every region of the plan, in id order. Windows of the same file can overlap, so
    /// the weights' memory is counted in `files`, not here.
    pub regions: Vec<RegionUse>,
    /// Every program that has mapped the model's memory, once each, in the order they
    /// first mapped it.
    pub clients: Vec<Client>,
    /// The tokenizer the model's plan carries.
    pub tokenizer: Option<TokenizerUse>,
}

/// Purpose: This struct holds a short description of a model's tokenizer, for status.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TokenizerUse {
    /// The GGUF's tokenizer kind, such as `gpt2`.
    pub kind: String,
    /// The tokens it defines.
    pub tokens: u32,
    /// The ids that end the model's turn.
    pub stop: Vec<u32>,
    /// The SHA-256 of its `tokenizer.json`.
    pub sha256: String,
}

/// Purpose: This enum lists the states a model in the dovata process can be in.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "state", rename_all = "snake_case")]
pub enum State {
    /// The process is reading the model into memory.
    Loading {
        /// Bytes read so far.
        loaded_bytes: u64,
        /// Bytes to read in all.
        total_bytes: u64,
    },
    /// The model is in memory, and programs may map it.
    Ready,
}

/// Purpose: This struct holds which model a name in the process stands for.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelInfo {
    /// `general.name`, when the model has one.
    pub name: Option<String>,
    /// `general.architecture`.
    pub architecture: String,
    /// The quantization type, such as `Q4_K_M`, when dovata knows it.
    pub file_type: Option<String>,
}

/// Purpose: This struct holds one part file of a model and how much of it is in physical
/// memory.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FileUse {
    /// The file's path.
    pub path: PathBuf,
    /// Its size in bytes.
    pub bytes: u64,
    /// The bytes of it in physical memory right now, in whole pages, as `mincore`
    /// reports them. The system can drop pages of a mapped file under memory pressure
    /// and read them back later, so this can fall below `bytes`.
    pub resident_bytes: u64,
}

/// Purpose: This struct holds one region of a model and how much of it is in physical
/// memory.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RegionUse {
    /// The region's id in the plan.
    pub id: u16,
    /// The kind of memory.
    pub kind: RegionKind,
    /// What the region holds.
    pub holds: Vec<Holds>,
    /// Its size in bytes.
    pub bytes: u64,
    /// The bytes of it in physical memory right now, in whole pages, as `mincore`
    /// reports them. The system can drop pages of mapped weights under memory pressure
    /// and read them back later, so this can fall below `bytes`.
    pub resident_bytes: u64,
}

/// Purpose: This enum lists what a region can hold.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Holds {
    /// Weights, mapped from the model file.
    Weights,
    /// The KV cache.
    KvCache,
    /// Recurrent state.
    State,
    /// One step's inputs, scratch and outputs.
    Step,
    /// The experts of a MoE model that are in VRAM now, and the buffers prompts stage the
    /// others in.
    Experts,
}

/// Purpose: This struct holds one program that mapped a model's memory.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Client {
    /// The program's process id.
    pub pid: u32,
    /// When it first mapped the memory, in seconds since 1970.
    pub mapped_unix: u64,
    /// Whether the program is still running.
    pub alive: bool,
}

/// Purpose: This struct holds one model the dovata process holds, as the process records
/// it in its run directory: enough for a program to open and map every region of the
/// model's memory by itself, with no message to the process.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HeldModel {
    /// [`FORMAT`] in the process that wrote the record.
    pub format: u32,
    /// The model's name in the process, such as `qwen3-8b`.
    pub name: String,
    /// When it was added, in seconds since 1970.
    pub added_unix: u64,
    /// Whether it is still loading.
    pub state: State,
    /// Which model it is.
    pub model: ModelInfo,
    /// The machine its plan is for.
    pub target: Target,
    /// The plan's table hash. A program's compiled offsets are right for this model
    /// only when they came from a plan with the same hash.
    pub table_hash: String,
    /// Every part file of the model, part 1 first.
    pub files: Vec<HeldFile>,
    /// Every region of the plan, in id order, and where its memory is.
    pub regions: Vec<HeldRegion>,
    /// The tokenizer the model's plan carries.
    pub tokenizer: Option<TokenizerUse>,
    /// The record of the KV cache every program shares, for a model with a cache, laid
    /// out as the plan's `record` says (design/dovata-shared-kv.md).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub record: Option<HeldRecord>,
}

/// Purpose: This struct holds where a model's shared record of its KV cache is.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HeldRecord {
    /// The shared memory object, which a program maps read-write, whole.
    pub object: String,
    /// The Unix socket a program asks for more conversations through: it sends how many it
    /// needs as one `i64`, and hears how many have memory.
    pub socket: PathBuf,
    /// The swap file every program moves pages of the cache to and from, for a cache that has
    /// one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub swap: Option<PathBuf>,
}

/// Purpose: This struct holds one part file of a held model, as it was when the process
/// loaded it. A program compares the file with it before mapping, since a file changed
/// in place changes the bytes under every mapping.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HeldFile {
    /// The file's path.
    pub path: PathBuf,
    /// Its size in bytes.
    pub bytes: u64,
    /// When it was last changed: whole seconds since 1970.
    pub modified_sec: i64,
    /// When it was last changed: the nanoseconds past `modified_sec`.
    pub modified_nsec: i64,
}

/// Purpose: This struct holds one region of a held model and where its memory is.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HeldRegion {
    /// The region's id in the plan.
    pub id: u16,
    /// The kind of memory.
    pub kind: RegionKind,
    /// What the region holds.
    pub holds: Vec<Holds>,
    /// The file or shared memory object that holds the region.
    pub open: Open,
    /// Where the region starts in it, in bytes.
    pub offset: u64,
    /// The region's size in bytes.
    pub bytes: u64,
    /// The alignment the region's base must have.
    pub align: u64,
    /// Whether a program may write it: allocated regions yes, weights never.
    pub writable: bool,
    /// Whether every page of it was taken when the model was added, and stays in place
    /// until it is removed. A dovata before 3.9 left the KV cache in host memory for
    /// programs to take, and its records do not say.
    #[serde(default)]
    pub reserved: bool,
}

/// Purpose: This enum lists where a region's memory can be.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Open {
    /// A window of one of the model's part files.
    File {
        /// Which part, from 0: an index into [`HeldModel::files`].
        part: usize,
    },
    /// A POSIX shared memory object the process made, opened with `shm_open`.
    Shared {
        /// The object's name, such as `/dovata.1f2e3d4c5b6a7980.2`.
        name: String,
    },
    /// VRAM the process allocated with `cuMemCreate`, which a program is handed as a file
    /// descriptor and maps on the same GPU, read-only unless the region is writable.
    Vram {
        /// The GPU's PCI bus id, such as `0000:01:00.0`, which names the same GPU in
        /// every process; `cuDeviceGetByPCIBusId` finds it.
        device: String,
        /// The Unix socket the process hands it over through. Empty in the record of an
        /// older dovata, which shared VRAM by IPC handle.
        #[serde(default)]
        socket: PathBuf,
    },
    /// Memory that grows, in VRAM or RAM: the region's `bytes` are the addresses a program reserves for it, and
    /// the process hands the memory behind them over a socket, a piece at a time
    /// (design/dovata-shared-pool.md).
    Pieces {
        /// The GPU's PCI bus id, as for [`Open::Vram`].
        device: String,
        /// The Unix socket.
        socket: PathBuf,
        /// The bytes that have memory now.
        taken: u64,
        /// For a region in RAM, the shared memory object it is in, which a program maps whole.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        object: Option<String>,
    },
}

impl HeldModel {
    /// Purpose: This function finds the part file a region is a window of.
    ///
    /// Inputs:
    /// - `region`: the region.
    ///
    /// Outputs: the file, or `None` for a region in shared memory or VRAM.
    pub fn file_of(
        &self,
        region: &HeldRegion,
    ) -> Option<&HeldFile>
    {
        match region.open {
            Open::File { part } => self.files.get(part),
            Open::Shared { .. } | Open::Vram { .. } | Open::Pieces { .. } => None,
        }
    }
}

impl Status {
    /// Purpose: This function adds up the memory every model in the process holds.
    ///
    /// Inputs: none.
    ///
    /// Outputs: the total in bytes.
    pub fn bytes(&self) -> u64
    {
        self.models.iter().map(ModelStatus::bytes).sum()
    }

    /// Purpose: This function adds up the memory every model holds that is in physical
    /// memory right now.
    ///
    /// Inputs: none.
    ///
    /// Outputs: the total in bytes.
    pub fn resident_bytes(&self) -> u64
    {
        self.models.iter().map(ModelStatus::resident_bytes).sum()
    }

    /// Purpose: This function finds one model by its name.
    ///
    /// Inputs:
    /// - `name`: the model's name in the process.
    ///
    /// Outputs: the model's status, or `None` when the process holds no such model.
    pub fn model(
        &self,
        name: &str,
    ) -> Option<&ModelStatus>
    {
        self.models.iter().find(|m| m.name == name)
    }
}

impl ModelStatus {
    /// Purpose: This function adds up the memory the model holds: every part file it
    /// maps once, and every allocated region.
    ///
    /// Inputs: none.
    ///
    /// Outputs: the total in bytes.
    pub fn bytes(&self) -> u64
    {
        self.mapped_files().map(|f| f.bytes).sum::<u64>() + self.allocated().map(|r| r.bytes).sum::<u64>()
    }

    /// Purpose: This function adds up the memory the model holds that is in physical
    /// memory right now.
    ///
    /// Inputs: none.
    ///
    /// Outputs: the total in bytes.
    pub fn resident_bytes(&self) -> u64
    {
        self.mapped_files().map(|f| f.resident_bytes).sum::<u64>() + self.allocated().map(|r| r.resident_bytes).sum::<u64>()
    }

    /// Purpose: This function lists the part files the model's memory maps. A model held
    /// in VRAM maps none: its weights were copied out of them.
    ///
    /// Inputs: none.
    ///
    /// Outputs: the files, or none when no region is a window of a file.
    pub fn mapped_files(&self) -> impl Iterator<Item = &FileUse>
    {
        let mapped = self.regions.iter().any(|r| r.kind == RegionKind::Mmap);
        self.files.iter().filter(move |_| mapped)
    }

    /// Purpose: This function lists the regions the process allocated for the model,
    /// leaving out windows of the part files.
    ///
    /// Inputs: none.
    ///
    /// Outputs: the allocated regions, in id order.
    pub fn allocated(&self) -> impl Iterator<Item = &RegionUse>
    {
        self.regions.iter().filter(|r| r.kind != RegionKind::Mmap)
    }
}

/// Purpose: This struct holds a hosted model's memory, mapped into this program. Each
/// region is mapped where the plan's offsets expect it, and stays mapped until the
/// [`Mapping`] is dropped. Shared memory and files stay mapped even if the dovata process
/// stops; VRAM stays only while the process runs.
#[cfg(all(feature = "host", unix))]
#[derive(Debug)]
pub struct Mapping {
    /// The plan's table hash, checked against the one the program asked for.
    table_hash: String,
    /// One per region, in id order. Declared before `_lease` so every region is closed
    /// before the lease that tells dovata this program holds them goes.
    regions: Vec<MappedRegion>,
    /// This mapping's lease on the model, in its clients directory, removed when the
    /// mapping is dropped.
    _lease: Option<client::Lease>,
}

/// Purpose: This struct holds one region of a hosted model, mapped into this program.
#[cfg(all(feature = "host", unix))]
#[derive(Debug)]
pub struct MappedRegion {
    /// The region's id in the plan.
    id: u16,
    /// The kind of memory.
    kind: RegionKind,
    /// Its size in bytes, as the plan gives it.
    len: usize,
    /// Whether this program may write it: allocated regions yes, weights never.
    writable: bool,
    /// The memory, closed when this is dropped.
    memory: Memory,
}

/// Purpose: This enum lists the ways a region can be open in this program.
#[cfg(all(feature = "host", unix))]
#[derive(Debug)]
enum Memory {
    /// A file or shared memory object, mapped into this program.
    Host {
        /// The region's base: where offset 0 of the plan's entries for it is.
        base: NonNull<u8>,
        /// The mapping the base points into, unmapped when this is dropped.
        _map: memory::Map,
    },
    /// VRAM the dovata process handed over as a file descriptor, and this program mapped.
    Device(cuda::Imported),
    /// VRAM that grows, which a compiled program asks for itself and this library does not
    /// open.
    Pieces,
}

// SAFETY: a `MappedRegion` owns its mapping and hands out only raw pointers into it, so
// moving it to another thread, or reading its fields from several, cannot by itself
// cause a data race. What a program does through the pointers is its own to order. VRAM
// is reached only through driver calls, which any thread may make.
#[cfg(all(feature = "host", unix))]
unsafe impl Send for MappedRegion {}
// SAFETY: as for `Send` above.
#[cfg(all(feature = "host", unix))]
unsafe impl Sync for MappedRegion {}

#[cfg(all(feature = "host", unix))]
impl Mapping {
    /// Purpose: This function gives the plan's table hash.
    ///
    /// Inputs: none.
    ///
    /// Outputs: the hash, in lowercase hex.
    pub fn table_hash(&self) -> &str
    {
        &self.table_hash
    }

    /// Purpose: This function gives every mapped region, in id order.
    ///
    /// Inputs: none.
    ///
    /// Outputs: the regions.
    pub fn regions(&self) -> &[MappedRegion]
    {
        &self.regions
    }

    /// Purpose: This function finds one mapped region by its id.
    ///
    /// Inputs:
    /// - `id`: the region's id in the plan.
    ///
    /// Outputs: the region, or `None` when the plan has no such region.
    pub fn region(
        &self,
        id: u16,
    ) -> Option<&MappedRegion>
    {
        self.regions.get(usize::from(id)).filter(|r| r.id == id)
    }
}

#[cfg(all(feature = "host", unix))]
impl MappedRegion {
    /// Purpose: This function gives the region's id in the plan.
    ///
    /// Inputs: none.
    ///
    /// Outputs: the id.
    pub fn id(&self) -> u16
    {
        self.id
    }

    /// Purpose: This function gives the region's kind of memory.
    ///
    /// Inputs: none.
    ///
    /// Outputs: the kind.
    pub fn kind(&self) -> RegionKind
    {
        self.kind
    }

    /// Purpose: This function gives the region's size.
    ///
    /// Inputs: none.
    ///
    /// Outputs: its size in bytes.
    pub fn len(&self) -> usize
    {
        self.len
    }

    /// Purpose: This function says whether the region is empty.
    ///
    /// Inputs: none.
    ///
    /// Outputs: `true` for a region of no bytes.
    pub fn is_empty(&self) -> bool
    {
        self.len == 0
    }

    /// Purpose: This function says whether this program may write the region.
    ///
    /// Inputs: none.
    ///
    /// Outputs: `true` for an allocated region, `false` for mapped weights.
    pub fn writable(&self) -> bool
    {
        self.writable
    }

    /// Purpose: This function gives the region's base address in this program's memory,
    /// for reading.
    ///
    /// Inputs: none.
    ///
    /// Outputs: the base, or `None` for VRAM, whose address is [`MappedRegion::device_ptr`].
    /// An entry's bytes start at the base plus its offset.
    pub fn as_ptr(&self) -> Option<*const u8>
    {
        match &self.memory {
            Memory::Host { base, .. } => Some(base.as_ptr().cast_const()),
            Memory::Device(_) | Memory::Pieces => None,
        }
    }

    /// Purpose: This function gives the region's base address in this program's memory,
    /// for writing.
    ///
    /// Inputs: none.
    ///
    /// Outputs: the base, or `None` for weights, which are mapped read-only, and for VRAM.
    pub fn as_mut_ptr(&self) -> Option<*mut u8>
    {
        match &self.memory {
            Memory::Host { base, .. } if self.writable => Some(base.as_ptr()),
            _ => None,
        }
    }

    /// Purpose: This function gives the region's base as a CUDA device address in this
    /// program, which a kernel binds.
    ///
    /// Inputs: none.
    ///
    /// Outputs: the address, or `None` for a region in this program's own memory.
    pub fn device_ptr(&self) -> Option<u64>
    {
        match &self.memory {
            Memory::Device(d) => Some(d.device_ptr()),
            Memory::Host { .. } | Memory::Pieces => None,
        }
    }

    /// Purpose: This function copies bytes out of the region.
    ///
    /// Inputs:
    /// - `offset`: where to start, in bytes from the base.
    /// - `len`: how many bytes.
    ///
    /// Outputs: the bytes, or `None` when the range runs past the region's end or the
    /// GPU's driver refuses the copy.
    pub fn read(
        &self,
        offset: usize,
        len: usize,
    ) -> Option<Vec<u8>>
    {
        let end = offset.checked_add(len).filter(|e| *e <= self.len)?;
        match &self.memory {
            Memory::Host { base, .. } => {
                // Byte by byte, as relaxed atomics: another thread or process may write an
                // allocated region at the same time, and a plain copy racing a write is
                // undefined behavior. A relaxed byte load also works on read-only memory
                // such as weights.
                let out = (offset..end)
                    .map(|i| {
                        // SAFETY: `i` lies inside the region, checked above, and the region
                        // stays mapped while `self` lives. Every access these methods make
                        // is atomic.
                        unsafe { AtomicU8::from_ptr(base.as_ptr().add(i)) }.load(Ordering::Relaxed)
                    })
                    .collect();
                Some(out)
            }
            Memory::Device(d) => {
                let mut out = vec![0u8; len];
                d.read(offset as u64, &mut out).ok()?;
                Some(out)
            }
            Memory::Pieces => None,
        }
    }

    /// Purpose: This function copies bytes into the region.
    ///
    /// Inputs:
    /// - `offset`: where to start, in bytes from the base.
    /// - `bytes`: the bytes to write.
    ///
    /// Outputs: `true` when written; `false` for a read-only region, a range that runs
    /// past the region's end, or a copy the GPU's driver refuses.
    pub fn write(
        &self,
        offset: usize,
        bytes: &[u8],
    ) -> bool
    {
        let fits = offset.checked_add(bytes.len()).is_some_and(|e| e <= self.len);
        if !self.writable || !fits {
            return false;
        }
        match &self.memory {
            Memory::Host { base, .. } => {
                for (i, b) in bytes.iter().enumerate() {
                    // SAFETY: the byte lies inside the region, checked above, and the
                    // region is a shared read-write mapping that stays mapped while `self`
                    // lives. As in `read`, every access is a relaxed atomic.
                    unsafe { AtomicU8::from_ptr(base.as_ptr().add(offset + i)) }.store(*b, Ordering::Relaxed);
                }
                true
            }
            Memory::Device(d) => d.write(offset as u64, bytes).is_ok(),
            Memory::Pieces => false,
        }
    }
}

/// Purpose: This enum lists the errors starting, talking to or running the dovata
/// process can return.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HostError {
    /// This build of dovata cannot run a process: the `host` feature is off, or the
    /// system is not Unix.
    NotBuilt,
    /// The name is not one a model can have.
    BadName(String),
    /// The dovata process is not running.
    NotRunning,
    /// The dovata process is already running, with this process id.
    AlreadyRunning(u32),
    /// The model cannot be fetched, opened, laid out or planned.
    Model(String),
    /// The plan needs memory dovata cannot hold, such as VRAM on a machine without
    /// NVIDIA's driver.
    Unsupported(String),
    /// The dovata program could not be started.
    Start(String),
    /// The process refused a request, or a program asked for memory it cannot have,
    /// such as a model it does not hold, a different table hash, or a model that does not
    /// fit beside the others.
    Refused(String),
    /// A file in the run directory was not in the expected form, or was written by a
    /// dovata of another format.
    Record(String),
    /// A file, signal or memory call failed.
    Io(String),
}

impl fmt::Display for HostError {
    /// Purpose: This function formats errors from running or talking to the dovata
    /// process.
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
            HostError::NotBuilt => write!(
                f,
                "this build of dovata cannot run its process: it was compiled without the `host` cargo feature, or not for Unix"
            ),
            HostError::BadName(m) => write!(f, "{m}"),
            HostError::NotRunning => write!(f, "dovata is not running; start it with `dovata start`"),
            HostError::AlreadyRunning(pid) => write!(f, "dovata is already running, pid {pid}"),
            HostError::Model(m) => write!(f, "{m}"),
            HostError::Unsupported(m) => write!(f, "{m}"),
            HostError::Start(m) => write!(f, "the dovata process did not start: {m}"),
            HostError::Refused(m) => write!(f, "{m}"),
            HostError::Record(m) => write!(f, "{m}"),
            HostError::Io(m) => write!(f, "{m}"),
        }
    }
}

impl std::error::Error for HostError {}

impl Process {
    /// Purpose: This function gives the process's run directory.
    ///
    /// Inputs: none.
    ///
    /// Outputs: the directory.
    pub fn dir(&self) -> &Path
    {
        &self.dir
    }

    /// Purpose: This function gives the process's id.
    ///
    /// Inputs: none.
    ///
    /// Outputs: the process id.
    pub fn pid(&self) -> u32
    {
        self.pid
    }

    /// Purpose: This function gives the directory a program registers in once it maps a
    /// model, with an empty file named for its process id, so status can list it.
    ///
    /// Inputs:
    /// - `name`: the model's name in the process.
    ///
    /// Outputs: the directory's path.
    pub fn clients_dir(
        &self,
        name: &str,
    ) -> PathBuf
    {
        state::clients_dir(&self.dir, name)
    }

    /// Purpose: This function reads the record of every model the process holds. It
    /// reads files only, so it works in every build.
    ///
    /// Inputs: none.
    ///
    /// Outputs: the models, sorted by name, or a [`HostError`] when a record cannot be
    /// read.
    pub fn models(&self) -> Result<Vec<HeldModel>, HostError>
    {
        state::models(&self.dir)
    }

    /// Purpose: This function reads the record of one model the process holds: where
    /// each region of its memory is, so a program can open and map it by itself.
    ///
    /// Inputs:
    /// - `name`: the model's name in the process.
    ///
    /// Outputs: the [`HeldModel`], or [`HostError::Refused`] naming the models the
    /// process holds.
    pub fn model(
        &self,
        name: &str,
    ) -> Result<HeldModel, HostError>
    {
        state::model(&self.dir, name)
    }

    /// Purpose: This function reads one model's whole plan, the one `dovata plan --json`
    /// prints. It reads files only, so it works in every build.
    ///
    /// Inputs:
    /// - `name`: the model's name in the process.
    ///
    /// Outputs: the [`Plan`], or a [`HostError`].
    pub fn plan(
        &self,
        name: &str,
    ) -> Result<Plan, HostError>
    {
        state::plan(&self.dir, name)
    }

    /// Purpose: This function reads the process's status and every model's, with how much
    /// of each model's memory is in physical memory right now.
    ///
    /// Inputs: none.
    ///
    /// Outputs: the [`Status`], or a [`HostError`] when the process has stopped.
    pub fn status(&self) -> Result<Status, HostError>
    {
        #[cfg(all(feature = "host", unix))]
        return client::status(self);
        #[cfg(not(all(feature = "host", unix)))]
        Err(HostError::NotBuilt)
    }

    /// Purpose: This function gets a model and adds it to the process, and waits until
    /// it is in memory.
    ///
    /// Inputs:
    /// - `model`: a GGUF file, or a Hugging Face link to a repo or to one file in it.
    /// - `opts`: the add options. A repo's model is the one `opts.want` names, the
    ///   unquantized one by default; nothing is quantized.
    ///
    /// Outputs: the model's status once it is in memory, or a [`HostError`], such as a
    /// name already in use or a model that does not fit beside the others.
    pub fn add(
        &self,
        model: &str,
        opts: &AddOptions,
    ) -> Result<ModelStatus, HostError>
    {
        #[cfg(all(feature = "host", unix))]
        return client::add(self, model, opts);
        #[cfg(not(all(feature = "host", unix)))]
        {
            let _ = (model, opts);
            Err(HostError::NotBuilt)
        }
    }

    /// Purpose: This function adds a model already on disk to the process, and waits
    /// until it is in memory.
    ///
    /// Inputs:
    /// - `parts`: every part file of the model, part 1 first.
    /// - `opts`: the add options; `want` and `fetch` are not used.
    ///
    /// Outputs: the model's status once it is in memory, or a [`HostError`].
    pub fn add_parts(
        &self,
        parts: &[PathBuf],
        opts: &AddOptions,
    ) -> Result<ModelStatus, HostError>
    {
        #[cfg(all(feature = "host", unix))]
        return client::add_parts(self, parts, opts);
        #[cfg(not(all(feature = "host", unix)))]
        {
            let _ = (parts, opts);
            Err(HostError::NotBuilt)
        }
    }

    /// Purpose: This function removes a model from the process. Programs that mapped it
    /// keep their mappings; its memory goes when the last of them unmaps it.
    ///
    /// Inputs:
    /// - `name`: the model's name in the process.
    ///
    /// Outputs: `Ok(())`, or a [`HostError`] when the process holds no such model.
    pub fn remove(
        &self,
        name: &str,
    ) -> Result<(), HostError>
    {
        #[cfg(all(feature = "host", unix))]
        return client::remove(self, name);
        #[cfg(not(all(feature = "host", unix)))]
        {
            let _ = name;
            Err(HostError::NotBuilt)
        }
    }

    /// Purpose: This function maps one model's memory into this program, every region
    /// where the plan's offsets expect it, opening each file and shared memory object by
    /// the name the model's record gives, and each VRAM region by its IPC handle.
    ///
    /// Inputs:
    /// - `name`: the model's name in the process.
    /// - `table_hash`: the table hash of the plan this program's offsets came from. A
    ///   different one is refused, since the offsets would then be wrong.
    ///
    /// Outputs: the [`Mapping`], or a [`HostError`] such as a different table hash, a
    /// model that is still loading, or a model file changed on disk. VRAM cannot be
    /// opened by the dovata process itself, so a program running the process on one of
    /// its own threads cannot map a model held in VRAM.
    #[cfg(all(feature = "host", unix))]
    pub fn map(
        &self,
        name: &str,
        table_hash: &str,
    ) -> Result<Mapping, HostError>
    {
        client::map(self, name, table_hash)
    }

    /// Purpose: This function gives one model's tokenizer, built from the tokenizer its
    /// plan carries, to run in this program.
    ///
    /// Inputs:
    /// - `name`: the model's name in the process.
    /// - `table_hash`: the table hash of the plan this program was compiled against. A
    ///   different one is refused, since the tokenizer could then be another.
    ///
    /// Outputs: the [`crate::tokenize::Tokenizer`], or a [`HostError`].
    #[cfg(all(feature = "host", feature = "tokenize", unix))]
    pub fn tokenizer(
        &self,
        name: &str,
        table_hash: &str,
    ) -> Result<crate::tokenize::Tokenizer, HostError>
    {
        client::tokenizer(self, name, table_hash)
    }

    /// Purpose: This function stops the process, with every model in it, and waits until
    /// it has exited.
    ///
    /// Inputs: none.
    ///
    /// Outputs: `Ok(())` once the process is gone, or a [`HostError`] when it does not
    /// stop. Memory a program has mapped stays mapped until that program unmaps it.
    pub fn kill(&self) -> Result<(), HostError>
    {
        #[cfg(all(feature = "host", unix))]
        return client::kill(self);
        #[cfg(not(all(feature = "host", unix)))]
        Err(HostError::NotBuilt)
    }
}

/// Purpose: This function returns `NotBuilt` in a build without the `host` feature.
///
/// Inputs:
/// - `opts`: the start options; unused.
///
/// Outputs: always [`HostError::NotBuilt`].
#[cfg(not(all(feature = "host", unix)))]
pub fn start(
    opts: &StartOptions,
) -> Result<Process, HostError>
{
    let _ = opts;
    Err(HostError::NotBuilt)
}

/// Purpose: This function returns `NotBuilt` in a build without the `host` feature.
///
/// Inputs:
/// - `ready`: what to call once the process takes requests; unused.
///
/// Outputs: always [`HostError::NotBuilt`].
#[cfg(not(all(feature = "host", unix)))]
pub fn serve(
    ready: impl FnOnce(&Ready) -> bool,
) -> Result<(), HostError>
{
    let _ = ready;
    Err(HostError::NotBuilt)
}

/// Purpose: This function builds what the dovata process needs to add a model.
///
/// Inputs:
/// - `parts`: every part file of the model, part 1 first.
/// - `opts`: the add options; their name, layout, tokenizer, step and CPU choice are
///   used, and their fetch options when the tokenizer has to be found on the Hub.
///
/// Outputs: the [`Spec`], with absolute paths, a name and a tokenizer, or a
/// [`HostError`] when a file cannot be found or the name is not allowed.
pub fn spec(
    parts: &[PathBuf],
    opts: &AddOptions,
) -> Result<Spec, HostError>
{
    // Absolute, not canonical: a Hugging Face cache path is a link into its `blobs`
    // directory, and the link's path is the one a person can read.
    let absolute = |p: &PathBuf| absolute_path(p);
    let parts = parts.iter().map(absolute).collect::<Result<Vec<_>, _>>()?;
    let first = parts.first().ok_or_else(|| HostError::Model("the model has no files".into()))?;
    let model = Model::from_parts(&parts).map_err(|e| HostError::Model(format!("{}: {e}", first.display())))?;
    let name = opts.name.clone().unwrap_or_else(|| name_for(model.meta().name(), first));
    check_name(&name)?;
    let layout = opts.layout.as_ref().map(absolute).transpose()?;
    let tokenizer = match &opts.tokenizer {
        Some(t) => absolute(t)?,
        None => crate::tokenize::find(first, model.meta(), None, &opts.fetch).map_err(|e| HostError::Model(e.to_string()))?,
    };
    let expert_order = opts.expert_order.as_ref().map(absolute).transpose()?;
    Ok(Spec { name, parts, layout, tokenizer, step: opts.step, cpu: opts.cpu, vram_only: opts.vram_only, vram: opts.vram, offload_experts: opts.offload_experts, expert_order, instances: opts.instances.max(1), kv: opts.kv })
}

/// Purpose: This function makes a path absolute, once it is sure the file is there.
///
/// Inputs:
/// - `p`: the path.
///
/// Outputs: the absolute path, or [`HostError::Model`] when the file cannot be found.
fn absolute_path(
    p: &Path,
) -> Result<PathBuf, HostError>
{
    std::fs::metadata(p).and_then(|_| std::path::absolute(p)).map_err(|e| HostError::Model(format!("{}: {e}", p.display())))
}

/// Purpose: This function gives the memory a target lets the plans on it use.
///
/// Inputs:
/// - `target`: the target.
///
/// Outputs: the budget in bytes: Metal's working set on Apple, host memory on the CPU,
/// VRAM and the host memory weights may go in on CUDA.
pub fn budget(
    target: &Target,
) -> u64
{
    match *target {
        Target::Apple { unified_bytes, .. } => unified_bytes,
        Target::Cpu { ram_bytes, .. } => ram_bytes,
        Target::Cuda { vram_bytes, ram_bytes } => vram_bytes.saturating_add(ram_bytes),
    }
}

/// Purpose: This function checks that one more model fits beside the models the process
/// already holds. The planner checks each model alone; this keeps the sum of them within
/// one machine's memory.
///
/// Inputs:
/// - `held`: the bytes the process's models hold already, files and allocations.
/// - `adding`: the bytes the new model needs, its files and allocations.
/// - `target`: the new model's target, whose budget the sum must fit.
///
/// Outputs: `Ok(())`, or a message saying how far over the budget the sum is.
pub fn fits(
    held: u64,
    adding: u64,
    target: &Target,
) -> Result<(), String>
{
    let budget = budget(target);
    let sum = held.saturating_add(adding);
    if held > 0 && sum > budget {
        return Err(format!(
            "the model needs {adding} bytes, and the models dovata holds already use {held} of the {budget} this machine allows, so it does not fit; remove one with `dovata remove`"
        ));
    }
    Ok(())
}

/// Purpose: This function derives a model's name from its metadata or its file.
///
/// Inputs:
/// - `general_name`: the model's `general.name`, when it has one.
/// - `file`: the model's first part file.
///
/// Outputs: a name of lowercase letters, digits, dots and dashes, such as
/// `qwen3-coder-30b-a3b-instruct`, no longer than [`MAX_NAME`].
pub fn name_for(
    general_name: Option<&str>,
    file: &Path,
) -> String
{
    let stem = file.file_name().and_then(|s| s.to_str()).unwrap_or_default();
    let stem = stem.strip_suffix(".gguf").unwrap_or(stem);
    // A split model's parts end in `-00001-of-00003`; the name is the model's, not the part's.
    let stem = match stem.rsplit_once("-of-") {
        Some((head, tail)) if tail.len() == 5 && tail.bytes().all(|b| b.is_ascii_digit()) => {
            head.rsplit_once('-').map_or(head, |(h, _)| h)
        }
        _ => stem,
    };
    let source = general_name.filter(|n| !n.trim().is_empty()).unwrap_or(stem);
    let mut name = String::new();
    for c in source.chars().flat_map(char::to_lowercase) {
        let c = if c.is_ascii_alphanumeric() || c == '.' { c } else { '-' };
        if !(c == '-' && name.ends_with('-')) {
            name.push(c);
        }
    }
    let name: String = name.trim_matches(['-', '.']).chars().take(MAX_NAME).collect();
    let name = name.trim_end_matches(['-', '.']).to_owned();
    if name.is_empty() {
        "model".into()
    } else {
        name
    }
}

/// Purpose: This function checks that a name is one a model can have.
///
/// Inputs:
/// - `name`: the name.
///
/// Outputs: `Ok(())`, or [`HostError::BadName`] saying what is wrong.
pub fn check_name(
    name: &str,
) -> Result<(), HostError>
{
    let allowed = |c: char| c.is_ascii_lowercase() || c.is_ascii_digit() || matches!(c, '.' | '-' | '_');
    let starts = name.starts_with(|c: char| c.is_ascii_lowercase() || c.is_ascii_digit());
    if name.is_empty() || name.len() > MAX_NAME || !starts || !name.chars().all(allowed) {
        return Err(HostError::BadName(format!(
            "{name:?} is not a model name: use 1 to {MAX_NAME} lowercase letters, digits, dots, dashes and underscores, starting with a letter or digit"
        )));
    }
    Ok(())
}

/// Purpose: This function finds the directory that holds the dovata process's lock, its
/// log, and a record of every model it holds.
///
/// Inputs: none; it reads `DOVATA_RUN_DIR` and `HOME`.
///
/// Outputs: `DOVATA_RUN_DIR` when it is set, else `~/.dovata/run`; or a
/// [`HostError::Io`] when neither is set.
pub fn run_dir() -> Result<PathBuf, HostError>
{
    run_dir_from(std::env::var_os("DOVATA_RUN_DIR").map(PathBuf::from), std::env::var_os("HOME").map(PathBuf::from))
}

/// Purpose: This function picks the run directory from the two places it can come from.
///
/// Inputs:
/// - `over`: `DOVATA_RUN_DIR`, when set.
/// - `home`: `HOME`, when set.
///
/// Outputs: the directory, or a [`HostError::Io`] when neither is set.
fn run_dir_from(
    over: Option<PathBuf>,
    home: Option<PathBuf>,
) -> Result<PathBuf, HostError>
{
    match (over.filter(|p| !p.as_os_str().is_empty()), home.filter(|p| !p.as_os_str().is_empty())) {
        (Some(dir), _) => Ok(dir),
        (None, Some(home)) => Ok(home.join(".dovata").join("run")),
        (None, None) => Err(HostError::Io("neither DOVATA_RUN_DIR nor HOME is set, so dovata cannot find its run directory".into())),
    }
}

/// Purpose: This function gives the dovata process's log file.
///
/// Inputs:
/// - `dir`: the run directory.
///
/// Outputs: the path.
pub fn log_path(
    dir: &Path,
) -> PathBuf
{
    dir.join("dovata.log")
}

/// Purpose: This function lists what a region of a plan holds.
///
/// Inputs:
/// - `plan`: the plan.
/// - `region`: the region's id.
///
/// Outputs: each kind of thing in the region once, in the order the plan's entries name
/// them.
pub fn holds(
    plan: &Plan,
    region: u16,
) -> Vec<Holds>
{
    if plan.regions.get(usize::from(region)).is_some_and(|r| matches!(r.backing, Backing::File { .. })) {
        return vec![Holds::Weights];
    }
    // Another instance's copy of a region holds what instance 0's does.
    let region = plan.instances.iter().flat_map(|i| &i.regions).find(|(_, copy)| *copy == region).map_or(region, |(of, _)| *of);
    if plan.experts.as_ref().is_some_and(|p| p.region == region) {
        return vec![Holds::Experts];
    }
    let mut out = Vec::new();
    for e in plan.entries.iter().filter(|e| e.region == region || matches!(e.spill, Some(s) if s.region == region)) {
        let h = match e.role {
            Role::Weight => Holds::Weights,
            Role::Kv => Holds::KvCache,
            Role::State => Holds::State,
            Role::Input | Role::Scratch | Role::Output => Holds::Step,
            Role::View { .. } => continue,
        };
        if !out.contains(&h) {
            out.push(h);
        }
    }
    out
}

#[cfg(test)]
mod pure_tests {
    use super::*;

    #[test]
    fn names_come_from_the_model()
    {
        let f = Path::new("/m/Qwen3-8B-Q4_K_M.gguf");
        assert_eq!(name_for(Some("Qwen3-Coder-30B-A3B-Instruct"), f), "qwen3-coder-30b-a3b-instruct");
        assert_eq!(name_for(Some("refback fixture"), f), "refback-fixture");
        assert_eq!(name_for(None, f), "qwen3-8b-q4-k-m");
        assert_eq!(name_for(Some("  "), Path::new("/m/Kimi-K2-Q2_K-00001-of-00009.gguf")), "kimi-k2-q2-k");
        assert_eq!(name_for(Some("--!!--"), f), "model");
        let long = name_for(Some(&"a-".repeat(60)), f);
        assert!(long.len() <= MAX_NAME && !long.ends_with('-'), "{long}");
        for n in [name_for(Some("Qwen3 (8B) / instruct"), f), name_for(None, Path::new("/x/.gguf"))] {
            assert!(check_name(&n).is_ok(), "{n}");
        }
    }

    #[test]
    fn bad_names_are_refused()
    {
        for good in ["qwen3-8b", "a", "m.v2_beta", &"x".repeat(MAX_NAME)] {
            assert!(check_name(good).is_ok(), "{good:?}");
        }
        for bad in ["", "-a", ".a", "Qwen", "a b", "a/b", "../x", &"x".repeat(MAX_NAME + 1)] {
            assert!(matches!(check_name(bad), Err(HostError::BadName(_))), "{bad:?}");
        }
    }

    #[test]
    fn the_run_directory_is_dovata_run_dir_else_home()
    {
        let p = PathBuf::from;
        assert_eq!(run_dir_from(Some(p("/r")), Some(p("/h"))), Ok(p("/r")));
        assert_eq!(run_dir_from(Some(p("")), Some(p("/h"))), Ok(p("/h/.dovata/run")));
        assert_eq!(run_dir_from(None, Some(p("/h"))), Ok(p("/h/.dovata/run")));
        assert!(run_dir_from(None, None).is_err());
    }

    #[test]
    fn the_log_is_in_the_run_directory()
    {
        assert_eq!(log_path(Path::new("/r")), PathBuf::from("/r/dovata.log"));
    }

    #[test]
    fn a_model_must_fit_beside_the_others()
    {
        let apple = Target::Apple { unified_bytes: 100, max_buffer_bytes: 50, page_bytes: 16384 };
        assert_eq!(budget(&apple), 100);
        assert_eq!(budget(&Target::Cpu { ram_bytes: 7, page_bytes: 4096 }), 7);
        assert!(fits(60, 40, &apple).is_ok());
        let over = fits(61, 40, &apple).unwrap_err();
        assert!(over.contains("40 bytes") && over.contains("61 of the 100") && over.contains("dovata remove"), "{over}");
        // The first model is the planner's to judge, which counts what it holds the way
        // its target does; this check is only between models.
        assert!(fits(0, 1000, &apple).is_ok());
        assert!(fits(u64::MAX, 1, &apple).is_err());
    }

    #[test]
    fn records_keep_their_form()
    {
        let model = ModelStatus {
            name: "m".into(),
            added_unix: 5,
            state: State::Loading { loaded_bytes: 1, total_bytes: 2 },
            model: ModelInfo { name: None, architecture: "llama".into(), file_type: Some("F32".into()) },
            target: Target::Cpu { ram_bytes: 1 << 30, page_bytes: 4096 },
            table_hash: "ab".into(),
            files: vec![FileUse { path: PathBuf::from("/m.gguf"), bytes: 100, resident_bytes: 90 }],
            regions: vec![
                RegionUse { id: 0, kind: RegionKind::Mmap, holds: vec![Holds::Weights], bytes: 60, resident_bytes: 50 },
                RegionUse { id: 1, kind: RegionKind::Mmap, holds: vec![Holds::Weights], bytes: 60, resident_bytes: 50 },
                RegionUse { id: 2, kind: RegionKind::Host, holds: vec![Holds::KvCache], bytes: 10, resident_bytes: 8 },
            ],
            clients: vec![Client { pid: 9, mapped_unix: 4, alive: true }],
            tokenizer: Some(TokenizerUse { kind: "gpt2".into(), tokens: 32, stop: vec![2], sha256: "cd".into() }),
        };
        // The two windows overlap in the file, so the file counts once.
        assert_eq!((model.bytes(), model.resident_bytes()), (110, 98));
        let spilled = ModelStatus { target: Target::cuda(1 << 30, 1 << 30), ..model.clone() };
        assert_eq!(spilled.bytes(), 110, "a KV cache past VRAM counts whole, since all of it is taken");
        let other = ModelStatus { name: "n".into(), ..model.clone() };
        let status = Status { pid: 7, version: "3.1.0".into(), started_unix: 3, models: vec![model, other] };
        assert_eq!((status.bytes(), status.resident_bytes()), (220, 196));
        assert_eq!(status.model("n").map(|m| m.name.as_str()), Some("n"));
        assert!(status.model("x").is_none());
        let text = serde_json::to_string(&status).unwrap();
        assert_eq!(serde_json::from_str::<Status>(&text).unwrap(), status, "{text}");

        // A program reads where each region is from the model's record.
        let held = HeldModel {
            format: FORMAT,
            name: "m".into(),
            added_unix: 5,
            state: State::Ready,
            model: ModelInfo { name: None, architecture: "llama".into(), file_type: None },
            target: Target::Cpu { ram_bytes: 1 << 30, page_bytes: 4096 },
            table_hash: "ab".into(),
            files: vec![HeldFile { path: PathBuf::from("/m.gguf"), bytes: 100, modified_sec: 1_700_000_000, modified_nsec: 5 }],
            regions: vec![
                HeldRegion { id: 0, kind: RegionKind::Mmap, holds: vec![Holds::Weights], open: Open::File { part: 0 }, offset: 0, bytes: 60, align: 32, writable: false, reserved: false },
                HeldRegion {
                    id: 1,
                    kind: RegionKind::Host,
                    holds: vec![Holds::KvCache],
                    open: Open::Shared { name: "/dovata.0123456789abcdef.1".into() },
                    offset: 0,
                    bytes: 10,
                    align: 64,
                    writable: true,
                    reserved: true,
                },
            ],
            tokenizer: None,
            record: Some(HeldRecord { object: "/dovata.0123456789abcdef.record".into(), socket: PathBuf::from("/r/pools/0123456789abcdef.record"), swap: Some(PathBuf::from("/r/models/m/kv-swap")) }),
        };
        let text = serde_json::to_string(&held).unwrap();
        assert!(text.contains(r#""open":{"kind":"shared","name":"/dovata.0123456789abcdef.1"}"#), "{text}");
        assert_eq!(serde_json::from_str::<HeldModel>(&text).unwrap(), held);
        assert_eq!(held.file_of(&held.regions[0]).map(|f| f.bytes), Some(100));
        assert!(held.file_of(&held.regions[1]).is_none());

        let line = StartLine::Ready(Ready { pid: 7, dir: PathBuf::from("/r"), format: FORMAT, version: "3.2.2".into() });
        let text = serde_json::to_string(&line).unwrap();
        assert!(text.starts_with(r#"{"ready":{"#), "{text}");
        assert_eq!(serde_json::from_str::<StartLine>(&text).unwrap(), line);
    }

    #[test]
    fn a_spec_is_written_as_json()
    {
        let spec = Spec {
            name: "m".into(),
            parts: vec![PathBuf::from("/m.gguf")],
            layout: None,
            tokenizer: PathBuf::from("/m/tokenizer.json"),
            step: BindOptions { n_ctx: 8192, n_tokens: 64, n_outputs: 1, kv_k: KvType::Q8_0, kv_v: KvType::BF16 },
            cpu: true,
            vram_only: false,
            vram: None,
            offload_experts: 0.25,
            expert_order: Some(PathBuf::from("/m/order.json")),
            instances: 2,
            kv: crate::memplan::KvTiers { vram: Some(1 << 30), page: Some(64), disk: Some(0), start: None, ram: None },
        };
        let text = serde_json::to_string(&spec).unwrap();
        assert!(text.contains(r#""kv_k":"q8_0""#) && text.contains(r#""kv_v":"bf16""#), "{text}");
        assert_eq!(serde_json::from_str::<Spec>(&text).unwrap(), spec);
        let bad = text.replace("q8_0", "q2_k");
        assert!(serde_json::from_str::<Spec>(&bad).is_err());
    }
}
