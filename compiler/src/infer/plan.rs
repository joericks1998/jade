//! The model's plan, from dovata, read into what the backend writes into the
//! program.
//!
//! The compiler links dovata's library and calls it: `dovata::host::connect`
//! finds the dovata process, and the process's records say which models it
//! holds, where each region of a model's memory is, and the model's plan. The
//! plan says where every tensor sits, as a region and a byte offset; which ggml
//! ops make one forward step, in order; and how the model tokenizes text. This
//! file checks the plan describes a model these kernels can run, and turns it
//! into an [`InferPlan`]: one fixed-size record per op that launches a kernel,
//! the addresses of the inputs each step fills, the tokenizer's tables as text,
//! and the name of the file or shared memory object each region is in, so the
//! program opens and maps every region by itself.
//!
//! *The step size.* The plan places every short-lived tensor for a step of
//! `n_tokens` tokens. A step may run fewer: the program fills only the first
//! rows, and each kernel is told the count it runs. Every tensor that grows with
//! the step keeps its tokens outermost in memory, so the first rows of a tensor
//! planned for 512 tokens are that tensor for fewer. A record marks which
//! dimension of each tensor is the token count, the one equal to `n_tokens`
//! with the largest stride, and the program puts the real count there.

use std::collections::{BTreeMap, HashMap};
use std::path::Path;

use dovata::host::{HeldModel, HostError, Open};
use dovata::layout::Param;
use dovata::memplan::address::SCHEMA_VERSION;
use dovata::memplan::{AddressEntry, ContextBound, KvRecord, Plan, Role, record};

/// The words in one op record. See [`InferPlan::ops`].
pub const OP_WORDS: usize = 80;

/// The kernels in `kernels.metal`, by the number an op record names.
pub const KERNELS: &[&str] = &[
    "k_get_rows",
    "k_rms_norm",
    "k_mul",
    "k_add",
    "k_mul_mat",
    "k_rope",
    "k_cpy",
    "k_set_rows",
    "k_swiglu",
    "k_flash_attn",
    "k_mul_mm",
    "k_soft_max",
    "k_argsort",
    "k_sum_rows",
    "k_clamp",
    "k_div",
    "k_mul_mat_id",
    "k_mul_mm_id",
    "k_unary",
    "k_ssm_conv",
    "k_ssm_scan",
];

/// How many of [`KERNELS`], the first ones, `kernels.metal` has. The rest run
/// on NVIDIA only.
pub const METAL_KERNELS: usize = 18;

/// Mamba-2's convolution and its scan, by their places in [`KERNELS`]. The
/// step gives both where each token's rows of state are, in int 1.
pub const SSM_CONV: i64 = 19;
pub const SSM_SCAN: i64 = 20;

/// The sizes of a Mamba-2 layer the kernels are written for: the tokens its
/// convolution reads, and the values of state each channel has.
pub const SSM_D_CONV: i64 = 4;
pub const SSM_D_STATE: i64 = 128;

/// The kernel a `mul_mat` runs in a step of more than one token, by its place
/// in [`KERNELS`]. No op record names it; the step picks it.
pub const MUL_MM: i64 = 10;

/// The norm kernel, `k_rms_norm`, by its place in [`KERNELS`]. On NVIDIA it
/// has a block for every row, word 74 of its record wide, and may hold the ops
/// [`fuse_norms`] folds into it.
pub const NORM: i64 = 1;

/// The kernel a `mul_mat_id` runs in a step of more than one token, by its
/// place in [`KERNELS`]. No op record names it; the step picks it.
pub const MUL_MM_ID: i64 = 17;

/// How many threads an op runs, by what it computes one of. The number is
/// word 73 of its record.
pub mod threads {
    /// One per value of the destination.
    pub const DST: i64 = 0;
    /// One per row of the destination.
    pub const DST_ROWS: i64 = 1;
    /// One per value of the second source, which `set_rows` scatters.
    pub const SRC1: i64 = 2;
    /// One per query token and head, for attention.
    pub const ATTENTION: i64 = 3;
    /// For `mul_mat`: one per value of the destination, as [`DST`], in a step
    /// of one token. In a step of more, the step runs [`super::MUL_MM`]
    /// instead, with one per tile of [`TILE`] rows by [`TILE`] tokens, and
    /// [`TILE_THREADS`] threads each.
    pub const MAT: i64 = 4;
    /// For `mul_mat_id`: one per value of the destination, as [`DST`], in a
    /// step of one token. In a step of more, the step runs
    /// [`super::MUL_MM_ID`] instead, with one per expert and tile of [`TILE`]
    /// rows, and [`TILE_THREADS`] threads each.
    pub const MAT_ID: i64 = 5;
    /// One per value of the destination's first row, for Mamba-2's kernels,
    /// each of which works a channel's tokens in order.
    pub const CHANNELS: i64 = 6;
    /// The rows of weights and the tokens in one `k_mul_mm` tile. `TILE` in
    /// `kernels.metal` is the same number.
    pub const TILE: i64 = 32;
    /// The threads that compute one `k_mul_mm` tile: two SIMD groups, one
    /// threadgroup.
    pub const TILE_THREADS: i64 = 64;
    /// The threads that share each of those in `mul_mat`, `rms_norm` and
    /// `flash_attn_ext`, which read a whole row for each: one SIMD group. Word
    /// 74 of a record is this or 1.
    pub const GROUP: i64 = 32;
}

/// What `k_unary` works out of each value, int 0 of its record.
pub mod unary {
    /// x / (1 + e^-x).
    pub const SILU: i64 = 0;
    /// The larger of x and 0.
    pub const RELU: i64 = 1;
    /// x times x.
    pub const SQR: i64 = 2;
    /// 1 / (1 + e^-x).
    pub const SIGMOID: i64 = 3;
    /// x times f[0], plus f[1].
    pub const SCALE: i64 = 4;
}

/// Purpose: This struct holds where a tensor is: a region and a byte offset.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Addr {
    pub region: i64,
    pub offset: i64,
}

/// Purpose: This struct holds where one region of the model's memory is, as
/// the program opens and maps it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RegionOpen {
    /// The part file's path, or the shared memory object's name.
    pub name: String,
    /// Whether `name` is a shared memory object, opened with `shm_open`, rather
    /// than a file.
    pub shared: bool,
    /// Where the region starts in the file or object, in bytes.
    pub offset: i64,
    /// The region's size in bytes.
    pub bytes: i64,
    /// Whether the program may write it: allocations yes, weights never.
    pub writable: bool,
    /// For a part file: its size, and when it was last changed, in seconds and
    /// nanoseconds, as dovata loaded it. The program refuses a file that
    /// differs, since a file changed in place changes the bytes under it.
    pub file_bytes: i64,
    pub modified_sec: i64,
    pub modified_nsec: i64,
    /// For VRAM on an NVIDIA GPU: the GPU's PCI bus id. Empty for host memory.
    pub device: String,
    /// For VRAM that does not grow: the socket dovata hands it over through, as a
    /// file descriptor the program maps, read-only unless `writable`
    /// (codegen/infer/nvidia/grow.rs).
    pub vram_socket: Option<String>,
    /// For VRAM that grows, whose `bytes` are addresses to reserve: the socket
    /// dovata hands its memory over (codegen/infer/nvidia/grow.rs).
    pub pieces: Option<String>,
}

/// Purpose: This struct holds what sliding the KV cache in place needs: each
/// layer's K and V cache, and how the model rotates K. `kv.slide` moves the
/// kept cells down and rotates their keys back by the distance they moved,
/// rather than reading the conversation again.
#[derive(Debug, Clone, PartialEq)]
pub struct KvShift {
    /// Each layer's caches: K's address, V's, the bytes of one cell's row of
    /// each, and K's ggml type, f32, f16 or bf16.
    pub layers: Vec<KvLayer>,
    /// The width of one head of K, and how many KV heads one row holds.
    pub head_dim: i64,
    pub n_head_kv: i64,
    /// The K rope's floats, packed two to a word as an op record packs them,
    /// with its attention factor 1, since the cached keys already carry it.
    pub floats: [i64; 4],
    /// The K rope's dimensions and mode.
    pub n_dims: i64,
    pub mode: i64,
    /// The cells of each cache tensor in VRAM when the cache spills, else 0.
    pub split: i64,
}

/// Purpose: This struct holds the KV cache an NVIDIA GPU spilled to host memory:
/// every cache tensor's cells past the first `cells` are in one host region.
#[derive(Debug, Clone, PartialEq)]
pub struct KvSpill {
    /// The cells of each cache tensor in VRAM.
    pub cells: i64,
    /// The cells of each in the host region.
    pub rows: i64,
    /// The host region the rest are in.
    pub region: i64,
    /// Each cache tensor's spill: where it starts in the region, and the bytes
    /// of one cell's row.
    pub tensors: Vec<(i64, i64)>,
}

/// Purpose: This struct holds one tensor of the KV cache, for moving a page of
/// it between tiers (codegen/infer/pages.rs): where its cells are, and the bytes
/// of one cell's row.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KvTensor {
    /// Cell 0, in VRAM on NVIDIA, in unified memory on Apple.
    pub at: Addr,
    /// Cell [`KvSpill::cells`] when the cache spills, in host memory.
    pub spill: Option<Addr>,
    pub row: i64,
}

/// Purpose: This enum says what a program does when the cache's VRAM runs out:
/// `evict` in jade.toml's `[model]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Evict {
    /// Move the sequence that ran least recently down a tier.
    #[default]
    Lru,
    /// Move nothing: a step with no free page raises `kv.MEMORY`.
    None,
}

/// Purpose: This struct holds one layer's K and V cache, for [`KvShift`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KvLayer {
    pub k: Addr,
    pub v: Addr,
    pub k_row: i64,
    pub v_row: i64,
    pub k_type: i64,
    /// Where K's and V's cells past [`KvShift::split`] are, in host memory,
    /// when the cache spills.
    pub k_spill: Option<Addr>,
    pub v_spill: Option<Addr>,
}

/// Purpose: This enum names the GPU a program runs its model on, read from
/// where dovata holds the model's memory.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Gpu {
    /// Apple's GPU, over shared memory and the model's files, through Metal.
    Apple,
    /// An NVIDIA GPU, over VRAM dovata shares by IPC handle, through CUDA's
    /// driver API.
    Nvidia,
    /// No GPU: the scripted model tests build with (`scripted.rs`), whose step
    /// picks a reply from the program's replies file.
    Scripted,
}

/// Purpose: This struct holds everything about a model the backend writes into
/// a program that runs it.
#[derive(Debug, Clone)]
pub struct InferPlan {
    /// The model's name in the dovata process.
    pub model: String,
    /// The GPU the model's memory is on, and so the kernels the program runs.
    pub gpu: Gpu,
    /// dovata's record of the model, which a program on an NVIDIA GPU reads
    /// again after writing its lease, to see that dovata still holds the VRAM
    /// it was built against.
    pub record: String,
    /// Every region the program maps, in id order. The shared memory names
    /// include the plan's table hash, so a program compiled against another
    /// plan finds no memory to map rather than memory its offsets do not fit.
    pub regions: Vec<RegionOpen>,
    /// The directory the program registers in once it maps the model, so
    /// `dovata status` lists it.
    pub clients: String,
    /// The most tokens one step runs.
    pub n_tokens: i64,
    /// The most rows of logits one step returns, so the most sequences a
    /// batch step runs (design/dovata-batching.md); 1 runs no batches.
    pub n_outputs: i64,
    /// The KV cache's length: the most tokens a prompt and its reply hold.
    pub n_ctx: i64,
    /// What `n_ctx` comes from, which says the error a conversation past it
    /// raises.
    pub context: ContextBound,
    /// The cells in one page of the KV cache, which sequences take whole
    /// (codegen/infer/pages.rs): see `dovata::memplan::record::page_cells`.
    pub page: i64,
    /// One record per op that launches a kernel, in run order. Word 0 is the
    /// kernel, by its place in [`KERNELS`]. Words 1 to 60 are five tensors,
    /// the four sources then the destination, twelve words each: region (-1
    /// for none), byte offset, `ne` four times, `nb` four times, ggml type, and
    /// the dimension that counts tokens (-1 for none), or 4 plus the one that
    /// counts the rows whose logits come back. Words 61 to 64 are
    /// eight `f32` parameters, two to a word, low half first; words 65 to 72
    /// are eight integer parameters, of which the step sets the last two; word
    /// 73 says what the kernel computes one of, from [`threads`], and word 74
    /// how many threads share each one.
    pub ops: Vec<[i64; OP_WORDS]>,
    /// The step's inputs: token ids (i32), positions (i32), the KV cells each
    /// token is written to (i64, for K and for V), and which rows' logits come
    /// back (i32, up to `n_outputs`). Attention reads the positions too: a
    /// token sees its sequence's cells up to its own.
    pub tokens: Addr,
    pub positions: Addr,
    pub k_cells: Addr,
    pub v_cells: Addr,
    pub out_ids: Addr,
    /// The rows of recurrent state a model with Mamba layers has, or `None`.
    pub states: Option<StateRows>,
    /// Every tensor of recurrent state, with the bytes of one row of it.
    pub state_tensors: Vec<(Addr, i64)>,
    /// The logits of the last token, `n_vocab` f32 values.
    pub logits: Addr,
    pub n_vocab: i64,
    /// The token ids that end the reply.
    pub stops: Vec<i64>,
    /// The token pieces in id order, one per line.
    pub pieces: String,
    /// The tables the program's tokenizer runs on.
    pub vocabulary: std::sync::Arc<super::vocabulary::Vocabulary>,
    /// The added tokens, `id text` per line.
    pub added: String,
    /// Which pre-tokenizer splits text: 1 Qwen 2's, 2 Llama 3's, 3 GPT-2's,
    /// 4 Tekken's.
    pub split: i64,
    /// The model's turn format, for `dovata::promptkit`: `__infer.data(3)` to
    /// `data(16)`, in the order `dovata::promptkit` lists them, the last the
    /// special tokens, one per line. Empty when the plan has none.
    pub turns: Vec<String>,
    /// Why the model has no turn format, when it has none.
    pub turns_why: Option<String>,
    /// How to slide the KV cache in place, or `None` when this model's cache
    /// is not one a shift can move, and `kv.slide` reads the rest again.
    pub shift: Option<KvShift>,
    /// The part of the KV cache spilled to host memory, or `None` when VRAM
    /// holds it all.
    pub spill: Option<KvSpill>,
    /// The program's grammars as token tables for this model, which `?p |> G`
    /// constrains the reply with; empty when it declares none. The build
    /// fills them once the plan is read (`grammar.rs`).
    pub grammar: super::grammar::GrammarTables,
    /// Every tensor of the KV cache, which a page moves between tiers with,
    /// empty when they cannot be moved: the cache's cells are not its tensors'
    /// rows. See design/dovata-paged-kv.md.
    pub cache: Vec<KvTensor>,
    /// The pages wholly in VRAM, the first ones: all of them unless the cache
    /// spills. On Apple's unified memory, all of them.
    pub vram_pages: i64,
    /// The pages of the pool, VRAM's and then RAM's. It may be more than a
    /// conversation can have, or less.
    pub pool_pages: i64,
    /// The pages a program's swap file holds, 0 for no disk tier.
    pub disk_pages: i64,
    /// What a program does when VRAM runs out: jade.toml's `evict`.
    pub evict: Evict,
    /// A quantized cache's rotations, inputs the step fills with an n by n
    /// Hadamard matrix: where each is, and n.
    pub rot: Vec<(Addr, i64)>,
    /// A mixture of experts' pick counts: the layers whose picks are counted
    /// and each layer's experts, or (0, 0) for a dense model. On NVIDIA each
    /// layer's first `mul_mat_id` adds the experts its tokens picked to a
    /// table of `layers * experts` counts in VRAM, which `dovata::experts`
    /// reads, to rank them for offloading (`design/dovata-vram-cache.md`).
    pub expert_picks: (i64, i64),
    /// Each MoE expert tensor dovata keeps whole in host memory, its experts offloaded, with
    /// pages of VRAM for some of them (`design/dovata-vram-cache.md`). A `mul_mat_id` over
    /// one finds its experts through a table of their addresses, page or host memory, by
    /// expert id: int 1 of its record is the table's first place, plus one.
    pub expert_tensors: Vec<ExpertTensor>,
    /// The region those are paged through, and its tables.
    pub expert_pool: Option<dovata::memplan::ExpertPool>,
    /// The second instance of the model on: for each, the regions it uses in place of
    /// instance 0's, as (instance 0's, its own). A program claims an instance when it
    /// maps the model and maps its regions in place of instance 0's; empty for one.
    pub instances: Vec<Vec<(i64, i64)>>,
    /// The model's directory in dovata's run directory, where each instance's lock and
    /// claim files are: the parent of `clients`.
    pub lock_dir: String,
    /// The model's files, with the SHA-256 of each one's header and its size,
    /// for the key saved prompts are kept under.
    pub files: Vec<(std::path::PathBuf, String)>,
    /// The key of the model's saved prompts when the program saves them:
    /// jade.toml's `save_prompts` ([`super::saved`]).
    pub saved: Option<[u8; 32]>,
    /// The scripted model's replies, each a needle and a reply as tokens, for
    /// [`Gpu::Scripted`] only.
    pub script: Vec<(Vec<i64>, Vec<i64>)>,
    /// The pages of the RAM tier the scripted machine has memory for, so a
    /// test can run out of it.
    pub script_ram: i64,
    /// What the cache and the recurrent states start with when they are added with
    /// less memory than they can have, and grow as conversations need it.
    pub grows: Option<Grows>,
    /// The bytes of host memory the scripted model's step inputs and logits
    /// take, 0 on a GPU.
    pub scratch: i64,
    /// The layout of the record of the KV cache and the rows of state: which
    /// pages each conversation lists, the id in every cell, and what each row
    /// has read (design/dovata-shared-kv.md).
    pub kv_record: KvRecord,
    /// Where the record every program on the model shares is, from dovata; `None`
    /// for the scripted model, whose record is the program's own, or a file in
    /// its `share=` folder.
    pub kv_shared: Option<SharedRecord>,
}

/// Purpose: This struct holds where dovata keeps the record of a model's KV
/// cache that every program on it shares.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SharedRecord {
    /// The shared memory object, which the program maps read-write, whole.
    pub object: String,
    /// The socket the program asks dovata for more conversations through.
    pub socket: String,
    /// The model's swap file, empty when it has none.
    pub swap: String,
}

/// Purpose: This struct holds how the memory of a KV cache and recurrent states
/// grows. On an NVIDIA GPU the program learns all of it from dovata as it runs, so
/// these are 0; the scripted model has no dovata to ask.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Grows {
    /// The cells that have memory at first.
    pub cells: i64,
    /// The rows of state that have memory at first.
    pub states: i64,
    /// The most cells there is memory for.
    pub most_cells: i64,
}

/// Purpose: This struct holds the rows of recurrent state of a model with Mamba
/// layers. A row holds what every such layer keeps of one sequence's tokens
/// (codegen/infer/states.rs).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StateRows {
    /// The step's input that gives, for each token, the row its sequence's
    /// state is read from, -1 for a new sequence, and the row it is written to:
    /// two i32s.
    pub input: Addr,
    /// How many rows there are.
    pub rows: i64,
}

/// Purpose: This struct holds one MoE expert tensor whose experts are paged in and out of
/// VRAM as tokens pick them.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExpertTensor {
    /// The whole tensor, in host memory.
    pub host: Addr,
    /// The bytes of one expert.
    pub stride: i64,
    /// Its experts.
    pub n: i64,
    /// How many of them are in VRAM at a time.
    pub pages: i64,
    /// Where its table starts among all the tables' addresses.
    pub table: i64,
    /// Its layer's row of pick counts ([`InferPlan::expert_picks`]), and its place in the
    /// expert pool's layers.
    pub row: i64,
    /// Where its part of an expert starts in a page.
    pub page_at: i64,
}

/// Purpose: This function gives a ggml type's block: how many values, and how
/// many bytes.
///
/// Inputs:
/// - `t`: the ggml type number.
///
/// Outputs: the block, or `None` for a type the kernels cannot read.
pub fn block(t: i64) -> Option<(i64, i64)> {
    Some(match t {
        0 => (1, 4),      // f32
        1 => (1, 2),      // f16
        30 => (1, 2),     // bf16
        26 => (1, 4),     // i32
        27 => (1, 8),     // i64
        8 => (32, 34),    // q8_0
        2 => (32, 18),    // q4_0
        3 => (32, 20),    // q4_1
        6 => (32, 22),    // q5_0
        12 => (256, 144), // q4_K
        13 => (256, 176), // q5_K
        14 => (256, 210), // q6_K
        // q6_K repacked by dovata (`dovata::repack`): q6_K's blocks, rows padded
        // to 16 bytes, so a row's bytes come from `row_bytes`, not the block.
        1014 => (256, 210),
        // q4_K repacked: the same bytes a block, in another order.
        1012 => (256, 144),
        _ => return None,
    })
}

/// Purpose: This function gives the bytes of a row of `k` values of a layout whose rows
/// are not a whole number of its blocks, or `None` for a type whose are.
pub fn row_bytes(t: i64, k: i64) -> Option<i64> {
    (t == i64::from(dovata::repack::Q6_K_R))
        .then(|| dovata::repack::q6k_r_row_bytes(k as u64) as i64)
}

/// Purpose: This struct holds one tensor as a kernel sees it.
#[derive(Debug, Clone, Copy)]
struct Tensor {
    addr: Addr,
    ne: [i64; 4],
    nb: [i64; 4],
    ty: i64,
    token_axis: i64,
}

/// The advice every failure to find a model in dovata ends with.
const START: &str = "a program that dereferences a prompt runs a model the dovata process \
                     holds; install it with `curl -fsSL \
                     https://raw.githubusercontent.com/joericks1998/jade/main/dovata/install.sh \
                     | sh`, start it with `dovata start`, and add a model with `dovata add \
                     <model>`";

/// Purpose: This function asks dovata for the model a program runs and reads
/// its plan.
///
/// Inputs:
/// - `name`: the model to use, from `jade.toml`'s `[model]`, or `None` for the
///   model the process added first, which a note on stderr names when it holds
///   several.
///
/// Outputs: the plan, or a message: dovata is not running, holds no model, or
/// holds a model these kernels cannot run.
pub fn from_dovata(name: Option<&str>) -> Result<InferPlan, String> {
    let dovata = dovata::host::connect().map_err(|e| match e {
        HostError::NotRunning => format!("dovata is not running; {START}"),
        e => format!("dovata: {e}"),
    })?;
    let held = match name {
        Some(n) => dovata.model(n).map_err(|e| format!("dovata: {e}"))?,
        None => {
            let models = dovata.models().map_err(|e| format!("dovata: {e}"))?;
            let n = models.len();
            let Some(first) = first_added(models) else {
                return Err(format!("dovata holds no model; {START}"));
            };
            if n > 1 {
                eprintln!(
                    "note: dovata holds {n} models; this program runs {}, the one added first. \
                     To run another, name it in jade.toml:\n    [model]\n    name = \"...\"",
                    first.name
                );
            }
            first
        }
    };
    let plan = dovata.plan(&held.name).map_err(|e| format!("dovata: {e}"))?;
    read(&held, &plan, &dovata.clients_dir(&held.name))
}

/// Purpose: This function picks the model a program runs when `jade.toml` names
/// none: the one dovata added first, and of models added the same second, the
/// first by name.
///
/// Inputs:
/// - `models`: the models dovata holds.
///
/// Outputs: that model, or `None` when it holds none.
fn first_added(models: Vec<HeldModel>) -> Option<HeldModel> {
    models.into_iter().min_by(|a, b| (a.added_unix, &a.name).cmp(&(b.added_unix, &b.name)))
}

/// Purpose: This function gives an op parameter as a float.
///
/// Inputs:
/// - `params`: the op's parameters.
/// - `key`: the parameter's name.
///
/// Outputs: its value, or 0 when the op has no such number.
fn float(params: &BTreeMap<String, Param>, key: &str) -> f64 {
    match params.get(key) {
        Some(Param::Float(f)) => *f,
        Some(Param::Int(i)) => *i as f64,
        _ => 0.0,
    }
}

/// Purpose: This function gives an op parameter as an integer.
///
/// Inputs:
/// - `params`: the op's parameters.
/// - `key`: the parameter's name.
///
/// Outputs: its value, or 0 when the op has no such integer.
fn int(params: &BTreeMap<String, Param>, key: &str) -> i64 {
    match params.get(key) {
        Some(Param::Int(i)) => *i,
        _ => 0,
    }
}

/// Purpose: This function says where each region of a model's memory is, from
/// dovata's record of it.
///
/// Inputs:
/// - `held`: the record.
/// - `plan`: the model's plan, whose regions the record must match.
///
/// Outputs: one [`RegionOpen`] per region, in id order, or a message saying
/// the record and the plan disagree.
fn regions(held: &HeldModel, plan: &Plan) -> Result<Vec<RegionOpen>, String> {
    let again = "add the model to dovata again";
    if held.table_hash != plan.table_hash || held.regions.len() != plan.regions.len() {
        return Err(format!("dovata's record of {} and its plan disagree; {again}", held.name));
    }
    let mut out = Vec::new();
    for (i, r) in held.regions.iter().enumerate() {
        if usize::from(r.id) != i {
            return Err(format!("dovata lists region {} of {} at {i}; {again}", r.id, held.name));
        }
        let on_nvidia = matches!(plan.target, dovata::target::Target::Cuda { .. });
        if on_nvidia && matches!(r.open, Open::Shared { .. }) && r.writable && !r.reserved {
            return Err(format!(
                "an older dovata holds {}, and left the KV cache it keeps in RAM for programs to \
                 take; run `dovata upgrade` and {again}",
                held.name
            ));
        }
        let open = match &r.open {
            Open::File { .. } => {
                let f = held
                    .file_of(r)
                    .ok_or_else(|| format!("region {i} of {} names no file; {again}", held.name))?;
                let Some(name) = carried_path(&f.path) else {
                    return Err(format!(
                        "{} is not a path a program can carry; move the model to a plain path and {again}",
                        f.path.display()
                    ));
                };
                RegionOpen {
                    name,
                    shared: false,
                    offset: r.offset as i64,
                    bytes: r.bytes as i64,
                    writable: false,
                    file_bytes: f.bytes as i64,
                    modified_sec: f.modified_sec,
                    modified_nsec: f.modified_nsec,
                    device: String::new(),
                    vram_socket: None,
                    pieces: None,
                }
            }
            Open::Shared { name } => RegionOpen {
                name: name.clone(),
                shared: true,
                offset: r.offset as i64,
                bytes: r.bytes as i64,
                writable: r.writable,
                file_bytes: 0,
                modified_sec: 0,
                modified_nsec: 0,
                device: String::new(),
                vram_socket: None,
                pieces: None,
            },
            // Memory that grows, which the program asks dovata for a piece at a time.
            Open::Pieces { device, socket, object, .. } => {
                let Some(socket) = carried_path(socket) else {
                    return Err(format!(
                        "{} is not a path a program can carry; run dovata in a plain DOVATA_RUN_DIR",
                        socket.display()
                    ));
                };
                RegionOpen {
                    name: match object {
                        Some(object) => object.clone(),
                        None => format!("VRAM region {i} on the GPU at {device}"),
                    },
                    shared: object.is_some(),
                    offset: r.offset as i64,
                    bytes: r.bytes as i64,
                    writable: r.writable,
                    file_bytes: 0,
                    modified_sec: 0,
                    modified_nsec: 0,
                    device: device.clone(),
                    vram_socket: None,
                    pieces: Some(socket),
                }
            }
            // VRAM dovata hands over a socket, which the program maps itself.
            Open::Vram { device, socket } => {
                if socket.as_os_str().is_empty() {
                    return Err(format!(
                        "an older dovata holds {}, and shares its VRAM a way programs no longer \
                         open; run `dovata upgrade` and {again}",
                        held.name
                    ));
                }
                let Some(socket) = carried_path(socket) else {
                    return Err(format!(
                        "{} is not a path a program can carry; run dovata in a plain DOVATA_RUN_DIR",
                        socket.display()
                    ));
                };
                RegionOpen {
                    name: format!("VRAM region {i} on the GPU at {device}"),
                    shared: false,
                    offset: r.offset as i64,
                    bytes: r.bytes as i64,
                    writable: r.writable,
                    file_bytes: 0,
                    modified_sec: 0,
                    modified_nsec: 0,
                    device: device.clone(),
                    vram_socket: Some(socket),
                    pieces: None,
                }
            }
        };
        out.push(open);
    }
    Ok(out)
}

/// Purpose: This function reads one tensor of a plan into the shape and
/// address an op record carries.
///
/// Inputs:
/// - `name`: the tensor.
/// - `entries`: the plan's entries, by tensor name.
/// - `n_tokens`: the tokens a step takes.
/// - `n_outputs`: the tokens a step returns logits for.
///
/// Outputs: the tensor, or a message naming what these kernels cannot read.
fn plan_tensor(
    name: &str,
    entries: &HashMap<&str, &AddressEntry>,
    n_tokens: i64,
    n_outputs: i64,
) -> Result<Tensor, String> {
    let e = entries.get(name).ok_or_else(|| format!("tensor {name} is not in the plan"))?;
    let ty = i64::from(e.ggml_type);
    let (blk, bytes) = block(ty).ok_or_else(|| {
        format!("tensor {name} has ggml type {ty}, which these kernels do not read")
    })?;
    let mut ne = [1i64; 4];
    for (i, d) in e.dims.iter().take(4).enumerate() {
        ne[i] = *d as i64;
    }
    let nb = match &e.role {
        Role::View { nb, .. } => nb.map(|x| x as i64),
        _ => {
            let row = row_bytes(ty, ne[0]).unwrap_or(ne[0] / blk * bytes);
            [bytes, row, row * ne[1], row * ne[1] * ne[2]]
        }
    };
    // A view grows with the step only if what it views does: a view of the KV
    // cache, such as attention's `[D, n_kv, Hkv]`, has cells, not tokens, even
    // when the cache is exactly `n_tokens` long.
    let mut base = *e;
    for _ in 0..entries.len() {
        match &base.role {
            Role::View { of, .. } => match entries.get(of.as_str()) {
                Some(b) => base = *b,
                None => break,
            },
            _ => break,
        }
    }
    let grows = !matches!(base.role, Role::Weight | Role::Kv | Role::State) && n_tokens > 1;
    // The token dimension, or for a tensor after the step gathers the rows
    // whose logits it returns, 4 plus the outputs dimension.
    let token_axis = match (grows, largest_axis(&ne, &nb, n_tokens)) {
        (false, _) => -1,
        (true, Some(i)) => i as i64,
        (true, None) if n_outputs > 1 => {
            largest_axis(&ne, &nb, n_outputs).map_or(-1, |i| i as i64 + 4)
        }
        (true, None) => -1,
    };
    Ok(Tensor {
        addr: Addr { region: i64::from(e.region), offset: e.offset as i64 },
        ne,
        nb,
        ty,
        token_axis,
    })
}

/// Purpose: This function finds the dimension of a tensor of a given length
/// with the largest stride.
///
/// Inputs:
/// - `ne`: the tensor's lengths.
/// - `nb`: its strides.
/// - `len`: the length wanted.
///
/// Outputs: the dimension, or `None` when none has that length.
fn largest_axis(ne: &[i64; 4], nb: &[i64; 4], len: i64) -> Option<usize> {
    (0..4).filter(|&i| ne[i] == len).max_by_key(|&i| nb[i])
}

/// Purpose: This function counts a model's rows of recurrent state, which every
/// state tensor has as its last dimension.
///
/// Inputs:
/// - `input`: the step's input that names each token's rows.
/// - `plan`: the model's plan.
///
/// Outputs: the rows, or a message when the state tensors differ.
fn state_rows(input: Addr, plan: &Plan) -> Result<StateRows, String> {
    let mut rows: Option<i64> = None;
    for e in plan.entries.iter().filter(|e| e.role == Role::State) {
        let n = e.dims.get(2).map_or(1, |n| *n as i64);
        if *rows.get_or_insert(n) != n {
            return Err(format!("its state {} has {n} rows, and another has not", e.tensor));
        }
    }
    let rows = rows.ok_or("its step names rows of state, and it has none")?;
    Ok(StateRows { input, rows })
}

/// Purpose: This function finds where a cache tensor, or a view of one, has
/// its cells past the split.
///
/// Inputs:
/// - `entries`: the plan's entries, by tensor name.
/// - `name`: the tensor.
///
/// Outputs: the split, and the host region and byte offset of cell `split`
/// in the tensor, or `None` when its cache does not spill.
fn spill_in(entries: &HashMap<&str, &AddressEntry>, name: &str) -> Option<(i64, i64, i64)> {
    let e = entries.get(name)?;
    let mut root = *e;
    for _ in 0..entries.len() {
        match &root.role {
            Role::View { of, .. } => root = entries.get(of.as_str())?,
            _ => break,
        }
    }
    let sp = root.spill?;
    let within = e.offset as i64 - root.offset as i64;
    Some((sp.cells as i64, i64::from(sp.region), sp.offset as i64 + within))
}

/// Purpose: This function writes a tensor into one of an op record's slots.
///
/// Inputs:
/// - `rec`: the record.
/// - `slot`: the slot: 0 to 3 for sources, 4 for the destination.
/// - `t`: the tensor.
///
/// Outputs: nothing; `rec` holds the tensor.
fn put_tensor(rec: &mut [i64; OP_WORDS], slot: usize, t: Tensor) {
    let b = 1 + slot * 12;
    rec[b] = t.addr.region;
    rec[b + 1] = t.addr.offset;
    rec[b + 2..b + 6].copy_from_slice(&t.ne);
    rec[b + 6..b + 10].copy_from_slice(&t.nb);
    rec[b + 10] = t.ty;
    rec[b + 11] = t.token_axis;
}

/// Purpose: This function reads the address of an input a step fills,
/// checking its type.
///
/// Inputs:
/// - `t`: the input's tensor.
/// - `name`: its name.
/// - `ty`: the ggml type it must have.
/// - `model`: the model, which the message names.
///
/// Outputs: the input's address, or a message when its type differs.
fn typed_input(t: Tensor, name: &str, ty: i64, model: &str) -> Result<Addr, String> {
    if t.ty != ty {
        return Err(format!("model {model}: input {name} has ggml type {}, not {ty}", t.ty));
    }
    Ok(t.addr)
}

/// Purpose: This function says whether a path is one a program can carry,
/// as text with no NUL in it.
///
/// Inputs:
/// - `p`: the path.
///
/// Outputs: the path as text, or `None` when it cannot be carried.
fn carried_path(p: &Path) -> Option<String> {
    p.to_str().filter(|t| !t.contains('\0')).map(str::to_string)
}

/// Purpose: This function reads a plan into what the backend writes.
///
/// Inputs:
/// - `held`: dovata's record of the model: its name and where its memory is.
/// - `plan`: the model's plan.
/// - `clients`: the directory a program registers in once it maps the model.
///
/// Outputs: the plan, or a message naming what these kernels cannot run.
pub fn read(held: &HeldModel, plan: &Plan, clients: &Path) -> Result<InferPlan, String> {
    let model = held.name.as_str();
    let fail = |m: String| format!("model {model}: {m}");
    if plan.schema_version != SCHEMA_VERSION {
        return Err(fail(format!(
            "another version of dovata planned it (plan version {}, and this jade reads {SCHEMA_VERSION}); \
             install the dovata that goes with this jade, then remove the model and add it again",
            plan.schema_version
        )));
    }
    let step = plan.step.as_ref().ok_or_else(|| fail("the plan has no step".into()))?;
    let opts = step.options;
    let n_tokens = i64::from(opts.n_tokens);
    let n_ctx = i64::from(opts.n_ctx);
    let n_outputs = i64::from(opts.n_outputs);
    // A tensor's outputs dimension is found by its length, as the token
    // dimension is, so the two must differ.
    if n_outputs != 1 && n_outputs >= n_tokens {
        return Err(fail(format!(
            "the plan returns logits for {n_outputs} tokens a step of {n_tokens}, and a program \
             reads fewer rows than a step has tokens; add the model to dovata with fewer outputs"
        )));
    }
    let entries: HashMap<&str, &AddressEntry> =
        plan.entries.iter().map(|e| (e.tensor.as_str(), e)).collect();
    let regions = regions(held, plan).map_err(fail)?;
    // On an NVIDIA GPU, the experts offloaded from VRAM are in shared memory, which
    // the program maps and lets the GPU read; a part file it would map is not.
    let vram = regions.iter().any(|r| r.vram_socket.is_some());
    let gpu = if !vram {
        Gpu::Apple
    } else if regions.iter().all(|r| !r.device.is_empty() || r.shared) {
        Gpu::Nvidia
    } else {
        return Err(fail(
            "dovata holds part of it in VRAM and part in a model file, and a GPU reads a model \
             from VRAM and host memory only; add it to dovata again"
                .into(),
        ));
    };
    // The record sits beside the clients directory, as dovata's run directory lays
    // them out: models/<name>/model and models/<name>/clients.
    let record =
        clients.parent().map(|d| d.join("model")).and_then(|p| carried_path(&p)).ok_or_else(
            || fail(format!("{} is not a path a program can carry", clients.display())),
        )?;
    let lock_dir = clients.parent().and_then(carried_path).unwrap_or_default();
    let clients = clients
        .to_str()
        .filter(|t| !t.contains('\0'))
        .ok_or_else(|| fail(format!("{} is not a path a program can carry", clients.display())))?
        .to_string();

    let tensor = |name: &str| plan_tensor(name, &entries, n_tokens, n_outputs).map_err(fail);

    // Where a cache tensor, or a view of one, has its cells past the split: the
    // split, and the host region and byte offset of cell `split` in the view.
    let spill_of = |name: &str| spill_in(&entries, name);
    let mut ops = Vec::new();
    // Each record's op, sources and destination, by name, for fuse_norms.
    let mut named: Vec<(&str, Vec<&str>, &str)> = Vec::new();
    // The picks each counted layer's mul_mat_ids read, in layer order, and
    // the experts a layer has.
    let mut picked: Vec<&str> = Vec::new();
    let mut n_expert = 0i64;
    // Each offloaded expert tensor's place in expert_tensors, by its name.
    let mut tables: HashMap<String, usize> = HashMap::new();
    let mut expert_tensors: Vec<ExpertTensor> = Vec::new();
    // Every rope's head width, heads, packed floats, dimensions and mode.
    let mut ropes: Vec<(i64, i64, [i64; 4], i64, i64)> = Vec::new();
    for op in &step.ops {
        let kind = op.op.as_str();
        let inputs: Vec<&str> = op.inputs.iter().map(String::as_str).collect();
        let output = op.outputs.first().map_or("", String::as_str);
        let params = &op.params;
        let p = |k: &str| float(params, k);
        let (kernel, rule, width) = match kind {
            // These move no data: their tensors are views the plan placed.
            "view" | "reshape" | "permute" | "transpose" => continue,
            "get_rows" => (0, threads::DST, 1),
            "rms_norm" => (1, threads::DST_ROWS, threads::GROUP),
            "mul" => (2, threads::DST, 1),
            "add" => (3, threads::DST, 1),
            "mul_mat" => (4, threads::MAT, threads::GROUP),
            "rope" => (5, threads::DST, 1),
            "cpy" | "cont" => (6, threads::DST, 1),
            "set_rows" => (7, threads::SRC1, 1),
            "swiglu" => (8, threads::DST, 1),
            "flash_attn_ext" => (9, threads::ATTENTION, threads::GROUP),
            "soft_max" => (11, threads::DST_ROWS, threads::GROUP),
            "argsort" => (12, threads::DST_ROWS, threads::GROUP),
            "sum_rows" => (13, threads::DST_ROWS, threads::GROUP),
            "clamp" => (14, threads::DST, 1),
            "div" => (15, threads::DST, 1),
            "mul_mat_id" => (16, threads::MAT_ID, threads::GROUP),
            "silu" | "relu" | "sqr" | "sigmoid" | "scale" => (18, threads::DST, 1),
            "ssm_conv" => (SSM_CONV, threads::CHANNELS, 1),
            "ssm_scan" => (SSM_SCAN, threads::CHANNELS, threads::GROUP),
            other => {
                return Err(fail(format!(
                    "its step uses the op `{other}`, which the kernels do not run yet"
                )));
            }
        };
        if gpu == Gpu::Apple && kernel >= METAL_KERNELS as i64 {
            return Err(fail(format!(
                "its step uses the op `{kind}`, which only a program on an NVIDIA GPU runs so far"
            )));
        }
        let mut rec = [0i64; OP_WORDS];
        rec[0] = kernel;
        for slot in 0..5 {
            rec[1 + slot * 12] = -1;
        }
        for (i, name) in inputs.iter().enumerate().take(4) {
            put_tensor(&mut rec, i, tensor(name)?);
        }
        put_tensor(&mut rec, 4, tensor(output)?);
        if gpu == Gpu::Apple && [3, 6].contains(&rec[1 + 10]) {
            return Err(fail(format!(
                "its weight {} is q4_1 or q5_0, which only a program on an NVIDIA GPU reads so far",
                inputs.first().unwrap_or(&"")
            )));
        }
        let mut f = [0f32; 8];
        let mut ints = [0i64; 8];
        match kind {
            "rms_norm" => f[0] = p("eps") as f32,
            // The kernel decodes the weights and reads the other side as floats.
            "mul_mat" if ![0, 1, 30].contains(&rec[1 + 12 + 10]) => {
                return Err(fail(format!(
                    "its mul_mat {output} multiplies by {}, of ggml type {}, and the Metal kernels \
                     multiply weights by f32, f16 or bf16 values only",
                    inputs.get(1).unwrap_or(&""),
                    rec[1 + 12 + 10]
                )));
            }
            "mul_mat_id" if ![0, 1, 30].contains(&rec[1 + 12 + 10]) => {
                return Err(fail(format!(
                    "its mul_mat_id {output} multiplies by {}, of ggml type {}, and the kernels \
                     multiply experts by f32, f16 or bf16 values only",
                    inputs.get(1).unwrap_or(&""),
                    rec[1 + 12 + 10]
                )));
            }
            "mul_mat_id" if rec[1 + 2 * 12 + 10] != 26 => {
                return Err(fail(format!(
                    "its mul_mat_id {output} picks experts by {}, which is not i32",
                    inputs.get(2).unwrap_or(&"")
                )));
            }
            "soft_max" => {
                if inputs.len() > 1 || p("max_bias") != 0.0 {
                    return Err(fail(format!(
                        "its soft_max {output} takes a mask or ALiBi, which the kernels do not \
                         run yet"
                    )));
                }
                f[0] = p("scale") as f32;
            }
            "argsort" => {
                if rec[1 + 4 * 12 + 10] != 26 {
                    return Err(fail(format!("its argsort {output} does not write i32")));
                }
                ints[0] = int(params, "order");
            }
            "silu" => ints[0] = unary::SILU,
            "relu" => ints[0] = unary::RELU,
            "sqr" => ints[0] = unary::SQR,
            "sigmoid" => ints[0] = unary::SIGMOID,
            "scale" => {
                ints[0] = unary::SCALE;
                f[0] = p("s") as f32;
                f[1] = p("b") as f32;
            }
            "ssm_conv" if rec[1 + 2 * 12 + 2] != SSM_D_CONV => {
                return Err(fail(format!(
                    "its Mamba layers convolve {} tokens, and the kernels convolve {SSM_D_CONV}",
                    rec[1 + 2 * 12 + 2]
                )));
            }
            "ssm_scan" => {
                if rec[1 + 2] != SSM_D_STATE {
                    return Err(fail(format!(
                        "its Mamba layers keep {} values of state a channel, and the kernels \
                         keep {SSM_D_STATE}",
                        rec[1 + 2]
                    )));
                }
                ints[0] = int(params, "n_group");
            }
            "clamp" => {
                f[0] = p("min") as f32;
                f[1] = p("max") as f32;
            }
            "rope" => {
                if p("ext_factor") != 0.0 {
                    return Err(fail(
                        "its rope uses YaRN scaling, which the kernels do not run yet".into(),
                    ));
                }
                f[0] = p("freq_base") as f32;
                f[1] = p("freq_scale") as f32;
                f[2] = p("attn_factor") as f32;
                // The NVIDIA kernel raises the base to a power with the GPU's
                // `ex2`, so it takes the base's logarithm, worked out here in
                // double precision. Metal reads `pow` and ignores it.
                f[3] = p("freq_base").log2() as f32;
                ints[0] = int(params, "n_dims");
                ints[1] = int(params, "mode");
                if ints[1] != 0 && ints[1] != 2 {
                    return Err(fail(format!(
                        "its rope mode {} is not one the kernels run",
                        ints[1]
                    )));
                }
            }
            "flash_attn_ext" => {
                if p("max_bias") != 0.0 || p("logit_softcap") != 0.0 {
                    return Err(fail(
                        "its attention uses ALiBi or a soft cap, which the kernels do not run yet"
                            .into(),
                    ));
                }
                if int(params, "chunk") != 0 || inputs.get(3) != Some(&"inp_pos") {
                    return Err(fail(
                        "its attention does not see every cell up to each token's position, which \
                         is all the kernels run"
                            .into(),
                    ));
                }
                if rec[1 + 2 * 12 + 2] > 256 {
                    return Err(fail("its attention heads are wider than 256".into()));
                }
                for slot in [1, 2] {
                    let ty = rec[1 + slot * 12 + 10];
                    // NVIDIA's kernels also read a q8_0 or q4_0 cache.
                    let quant = gpu == Gpu::Nvidia && [8, 2].contains(&ty);
                    if ![0, 1, 30].contains(&ty) && !quant {
                        let which = if gpu == Gpu::Nvidia {
                            "the kernels read f32, f16, bf16, q8_0 or q4_0 caches only"
                        } else {
                            "the Metal kernels read f32, f16 or bf16 caches only"
                        };
                        return Err(fail(format!(
                            "its attention reads a KV cache of ggml type {ty}, and {which}; add the \
                             model to dovata with an f16 cache, the default"
                        )));
                    }
                }
                f[0] = p("scale") as f32;
            }
            _ => {}
        }
        // A cache that spills: the split, and where the cells past it are, which
        // the step turns into addresses: ints 1 and 2 for the destination of a
        // set_rows or for K, and 3 and 4 for V.
        match kind {
            "set_rows" => {
                if let Some((c, r, o)) = spill_of(output) {
                    ints[0] = c;
                    ints[1] = r;
                    ints[2] = o;
                }
            }
            // A layer's first mul_mat_id counts its picks, into the layer's
            // row of the table: int 0 is that row's first count, plus one.
            "mul_mat_id" if gpu == Gpu::Nvidia => {
                let ids = inputs.get(2).copied().unwrap_or("");
                let experts = rec[1 + 4];
                if !picked.contains(&ids) && (n_expert == 0 || n_expert == experts) {
                    n_expert = experts;
                    ints[0] = 1 + picked.len() as i64 * experts;
                    picked.push(ids);
                }
                // Experts paged in and out of VRAM: found through a table.
                let w = inputs.first().copied().unwrap_or("");
                if let Some(e) = entries.get(w)
                    && let Some(x) = &e.experts
                {
                    let row = picked.iter().position(|p| *p == ids).map_or(-1, |r| r as i64);
                    if plan.experts.is_none() {
                        return Err(fail(
                            "an older dovata offloaded its experts, and left the VRAM for them to \
                             programs; run `dovata upgrade` and add the model to dovata again"
                                .into(),
                        ));
                    }
                    if row != i64::from(x.row) {
                        return Err(fail(format!(
                            "its step reads the experts of {w} out of their layers' order, which \
                             offloaded experts cannot be; add it without --offload-experts"
                        )));
                    }
                    let at = match tables.get(w) {
                        Some(at) => *at,
                        None => {
                            let table = expert_tensors.last().map_or(0, |t| t.table + t.n);
                            expert_tensors.push(ExpertTensor {
                                host: Addr { region: i64::from(e.region), offset: e.offset as i64 },
                                stride: x.stride as i64,
                                n: x.order.len() as i64,
                                pages: i64::from(x.resident),
                                table,
                                row,
                                page_at: x.page_at as i64,
                            });
                            tables.insert(w.to_string(), expert_tensors.len() - 1);
                            expert_tensors.len() - 1
                        }
                    };
                    ints[1] = expert_tensors[at].table + 1;
                }
            }
            // How a step of one token works the matmul on NVIDIA: the rows a
            // group of warps reads at once and the warps of a group.
            "mul_mat" if gpu == Gpu::Nvidia => {
                let (rows, slices) = mv_layout(rec[1 + 2], rec[1 + 3]);
                ints[3] = rows;
                ints[4] = slices;
            }
            "flash_attn_ext" => {
                if let (Some((c, kr, ko)), Some((_, vr, vo))) =
                    (spill_of(inputs.get(1).unwrap_or(&"")), spill_of(inputs.get(2).unwrap_or(&"")))
                {
                    ints[0] = c;
                    ints[1] = kr;
                    ints[2] = ko;
                    ints[3] = vr;
                    ints[4] = vo;
                }
            }
            _ => {}
        }
        for k in 0..4 {
            let lo = f[2 * k].to_bits() as i64;
            let hi = f[2 * k + 1].to_bits() as i64;
            rec[61 + k] = lo | (hi << 32);
        }
        rec[65..73].copy_from_slice(&ints);
        rec[73] = rule;
        rec[74] =
            if kind == "rms_norm" && gpu == Gpu::Nvidia { norm_threads(rec[1 + 2]) } else { width };
        if kind == "rope" {
            // The attention factor scales a key once, as it is cached; turning a
            // cached key does not scale it again.
            let lo = f[0].to_bits() as i64;
            let hi = f[1].to_bits() as i64;
            let one = 1.0f32.to_bits() as i64;
            let log2 = f[3].to_bits() as i64;
            ropes.push((
                rec[3],
                rec[4],
                [lo | (hi << 32), one | (log2 << 32), 0, 0],
                ints[0],
                ints[1],
            ));
        }
        ops.push(rec);
        named.push((kind, inputs.clone(), output));
    }
    if gpu == Gpu::Nvidia {
        // How many ops read each tensor, views among them.
        let mut readers: HashMap<&str, usize> = HashMap::new();
        for op in &step.ops {
            for i in &op.inputs {
                *readers.entry(i.as_str()).or_default() += 1;
            }
        }
        ops = fuse_norms(ops, &named, &readers);
    }
    // A step pages every layer's experts or none's.
    let paged = |row: usize| expert_tensors.iter().any(|t| t.row == row as i64);
    if !expert_tensors.is_empty() && !(0..picked.len()).all(paged) {
        return Err(fail(
            "only some of its layers' experts are offloaded, which a program cannot run; add it \
             without --offload-experts"
                .into(),
        ));
    }
    mark_stages(&mut ops, &expert_tensors);
    let mut shift = kv_shift(&step.arch, step.n_layer, &ropes, |name| tensor(name).ok());
    if let Some(sh) = shift.as_mut() {
        for (l, layer) in sh.layers.iter_mut().enumerate() {
            let k = spill_of(&format!("cache_k_l{l}"));
            let v = spill_of(&format!("cache_v_l{l}"));
            if let (Some((c, kr, ko)), Some((_, vr, vo))) = (k, v) {
                sh.split = c;
                layer.k_spill = Some(Addr { region: kr, offset: ko });
                layer.v_spill = Some(Addr { region: vr, offset: vo });
            }
        }
    }
    let mut spill: Option<KvSpill> = None;
    let mut kv_names: Vec<&str> = plan
        .entries
        .iter()
        .filter(|e| e.role == Role::Kv && e.spill.is_some())
        .map(|e| e.tensor.as_str())
        .collect();
    kv_names.sort_unstable();
    for name in kv_names {
        let (c, r, o) = spill_of(name).expect("a spilled cache tensor");
        let row = tensor(name)?.nb[1];
        let e = entries[name];
        let rows = e.spill.map_or(0, |s| s.rows(e.dims.last().copied().unwrap_or(0))) as i64;
        let s = spill.get_or_insert(KvSpill { cells: c, rows, region: r, tensors: Vec::new() });
        if s.cells != c || s.region != r {
            return Err(fail(
                "its KV cache spills to host memory unevenly, which a program does not run".into(),
            ));
        }
        s.tensors.push((o, row));
    }
    // Every cache tensor, in name order, when each is one row per cell.
    let mut cache: Vec<KvTensor> = Vec::new();
    let mut cache_names: Vec<&str> =
        plan.entries.iter().filter(|e| e.role == Role::Kv).map(|e| e.tensor.as_str()).collect();
    cache_names.sort_unstable();
    for name in cache_names {
        let t = tensor(name)?;
        let rows = if t.nb[1] > 0 { t.ne[1] * t.ne[2] * t.ne[3] } else { 0 };
        if rows != n_ctx || t.nb[2] != t.nb[1] * t.ne[1] {
            cache.clear();
            break;
        }
        let spill = spill_of(name).map(|(_, r, o)| Addr { region: r, offset: o });
        cache.push(KvTensor { at: t.addr, spill, row: t.nb[1] });
    }

    // The inputs a step fills. Anything else the layout names as an input,
    // such as the rotation a quantized cache takes, is not one this program
    // knows how to fill.
    let known = ["inp_tokens", "inp_pos", "inp_k_idxs", "inp_v_idxs", "inp_out_ids", "inp_rs"];
    // A quantized cache's rotations, which NVIDIA's step fills: Hadamard
    // matrices llama.cpp turns Q, K and V by before the cache, so a few large
    // values do not take a whole block's range.
    let mut rot = Vec::new();
    for name in ["attn_inp_k_rot", "attn_inp_v_rot"] {
        if let Some(e) = entries.get(name) {
            let t = tensor(name)?;
            let n = t.ne[0];
            if gpu != Gpu::Nvidia
                || t.ty != 0
                || t.ne[1] != n
                || n & (n - 1) != 0
                || e.role != Role::Input
            {
                return Err(fail(format!(
                    "its step takes the input {name}, the rotation a quantized KV cache takes, which \
                     only a program on an NVIDIA GPU fills; add the model to dovata with an f16 cache"
                )));
            }
            rot.push((t.addr, n));
        }
    }
    for (name, e) in &entries {
        if e.role == Role::Input && !known.contains(name) && !name.ends_with("_rot") {
            return Err(fail(format!(
                "its step takes the input {name}, which a program does not fill yet; a quantized \
                 KV cache needs one, so add the model to dovata with an f16 cache"
            )));
        }
    }
    let at = |name: &str, ty: i64| typed_input(tensor(name)?, name, ty, model);
    let tokens = at("inp_tokens", 26)?;
    let positions = at("inp_pos", 26)?;
    let k_cells = at("inp_k_idxs", 27)?;
    let v_cells = at("inp_v_idxs", 27)?;
    let out_ids = at("inp_out_ids", 26)?;
    let states = match entries.contains_key("inp_rs") {
        true => Some(state_rows(at("inp_rs", 26)?, plan).map_err(fail)?),
        false => None,
    };
    let out_name = step.outputs.first().map_or("result_output", String::as_str);
    let out = tensor(out_name)?;
    if out.ty != 0 {
        return Err(fail(format!("its logits, {out_name}, are not f32")));
    }

    let page = match plan.kv.page {
        Some(asked) => record::page_cells(n_ctx as u64, asked) as i64,
        None => record::fitting_page(n_ctx as u64) as i64,
    };
    let pages = n_ctx / page;
    if pages > record::MAX_PAGES as i64 {
        return Err(format!(
            "its KV cache of {n_ctx} cells cuts into more than {} pages; add the model \
             with a --kv-page of {} or more, or without one",
            record::MAX_PAGES,
            record::fitting_page(n_ctx as u64)
        ));
    }
    // What a conversation may hold: the cells in whole pages.
    let n_ctx = pages * page;
    let vram_pages = spill.as_ref().map_or(pages, |s| s.cells / page);
    let pool_pages = spill.as_ref().map_or(pages, |s| (s.cells + s.rows) / page);
    let page_bytes: i64 = cache.iter().map(|t| t.row * page).sum();
    let disk_pages = match plan.kv.disk {
        _ if cache.is_empty() => 0,
        Some(b) => (b as i64 / page_bytes.max(1)).min(pages * 64),
        None => pages,
    };
    if let Some(r) = &plan.record {
        // The bytes of a page in the swap file count only when there is one.
        let swap_page = if disk_pages > 0 { page_bytes } else { 0 };
        let their_swap = if r.disk_pages > 0 { r.page_bytes } else { 0 };
        let ours = [page, n_ctx, vram_pages, pool_pages, disk_pages, swap_page];
        let theirs = [r.page, r.n_ctx, r.vram_pages, r.pool_pages, r.disk_pages, their_swap];
        let theirs = theirs.map(|n| n as i64);
        if ours != theirs {
            return Err(fail(format!(
                "dovata laid out its KV cache as {theirs:?} (page, cells, VRAM, pool and disk \
                 pages, bytes of a swap file page), and this jade reads {ours:?}; install the \
                 dovata that goes with this jade"
            )));
        }
    }
    let kv_shared = match (&plan.record, &held.record) {
        (None, _) => None,
        (Some(_), None) => {
            return Err(fail(
                "the dovata that holds it keeps no record of its KV cache for programs to share; \
                 run `dovata upgrade`, then add the model again"
                    .into(),
            ));
        }
        (Some(_), Some(r)) => Some(shared_record(r).map_err(fail)?),
    };
    if !plan.instances.is_empty() {
        return Err(fail(
            "it was added with --instances, and programs on a model now share one KV cache; \
             add it again without --instances"
                .into(),
        ));
    }
    let swap_page = if disk_pages > 0 { page_bytes } else { 0 };
    let rows = states.map_or(0, |s| s.rows);
    let kv_record = KvRecord::new(
        page as u64,
        n_ctx as u64,
        vram_pages as u64,
        pool_pages as u64,
        disk_pages as u64,
        swap_page as u64,
        rows as u64,
    );
    let tok = read_tokenizer(model, plan)?;
    let mut instances: Vec<Vec<(i64, i64)>> = Vec::new();
    for i in &plan.instances {
        instances.push(i.regions.iter().map(|(a, b)| (i64::from(*a), i64::from(*b))).collect());
    }
    Ok(InferPlan {
        grammar: Default::default(),
        model: model.to_string(),
        gpu,
        record,
        regions,
        clients,
        n_tokens,
        n_outputs,
        n_ctx,
        context: step.context,
        page,
        ops,
        tokens,
        positions,
        k_cells,
        v_cells,
        out_ids,
        states,
        state_tensors: plan
            .entries
            .iter()
            .filter(|e| e.role == Role::State)
            .map(|e| {
                let at = Addr { region: i64::from(e.region), offset: e.offset as i64 };
                (at, e.bytes as i64 / states.map_or(1, |s| s.rows))
            })
            .collect(),
        logits: out.addr,
        n_vocab: out.ne[0],
        stops: tok.stops,
        pieces: tok.pieces,
        vocabulary: std::sync::Arc::new(tok.vocabulary),
        added: tok.added,
        split: tok.split,
        turns: tok.turns,
        turns_why: tok.turns_why,
        shift,
        spill,
        cache,
        vram_pages,
        pool_pages,
        disk_pages,
        evict: Evict::Lru,
        rot,
        expert_picks: (picked.len() as i64, n_expert),
        expert_tensors,
        expert_pool: plan.experts.clone(),
        instances,
        lock_dir,
        files: held
            .files
            .iter()
            .zip(&plan.model.parts)
            .map(|(f, p)| (f.path.clone(), format!("{} {}", p.identity.header_sha256, f.bytes)))
            .collect(),
        saved: None,
        script: Vec::new(),
        script_ram: 0,
        grows: plan.regions.iter().any(|r| r.start.is_some()).then(Grows::default),
        scratch: 0,
        kv_record,
        kv_shared,
    })
}

/// Purpose: This function reads where dovata keeps a model's shared record,
/// as paths a program can carry.
fn shared_record(r: &dovata::host::HeldRecord) -> Result<SharedRecord, String> {
    let swap = match &r.swap {
        None => String::new(),
        Some(path) => carried_path(path).ok_or_else(|| {
            format!(
                "{} is not a path a program can carry; run dovata in a plain DOVATA_RUN_DIR",
                path.display()
            )
        })?,
    };
    let socket = carried_path(&r.socket).ok_or_else(|| {
        format!("{} is not a path a program can carry; run dovata in a plain DOVATA_RUN_DIR", r.socket.display())
    })?;
    Ok(SharedRecord { object: r.object.clone(), socket, swap })
}

/// Warps of a step of one token's `mul_mat` that keep an RTX 3090's 82 SMs
/// busy, and the fewest worth taking rows from a warp for: measured with
/// `bench_mul_mat_layouts` in `codegen/infer/nvidia/tests.rs`.
const MV_WARPS_WANTED: i64 = 1024;
const MV_WARPS_FLOOR: i64 = 512;

/// Purpose: This function marks, among the `mul_mat_id`s over offloaded expert tensors,
/// each layer's first and last: int 2 of the first and int 3 of the last are the layer's
/// row plus one. A step of one token pages in the experts picked before the first; one of
/// more copies a layer's experts not in pages into a staging buffer before the first, and
/// may reuse the buffer after the last.
fn mark_stages(ops: &mut [[i64; OP_WORDS]], tensors: &[ExpertTensor]) {
    let mut first: HashMap<i64, usize> = HashMap::new();
    let mut last: HashMap<i64, usize> = HashMap::new();
    for (i, rec) in ops.iter().enumerate() {
        if let Some(r) = expert_row(rec, tensors) {
            first.entry(r).or_insert(i);
            last.insert(r, i);
        }
    }
    for (r, i) in first {
        ops[i][65 + 2] = r + 1;
    }
    for (r, i) in last {
        ops[i][65 + 3] = r + 1;
    }
}

/// Purpose: This function finds the layer row of an op that reads an
/// offloaded expert tensor.
///
/// Inputs:
/// - `rec`: the op's record.
/// - `tensors`: the offloaded expert tensors.
///
/// Outputs: the row, or `None` when the op is not such a `mul_mat_id`.
fn expert_row(rec: &[i64; OP_WORDS], tensors: &[ExpertTensor]) -> Option<i64> {
    if rec[0] != 16 || rec[65 + 1] <= 0 {
        return None;
    }
    let table = rec[65 + 1] - 1;
    tensors.iter().find(|t| t.table == table).map(|t| t.row)
}

/// The alignment of each expert in a staging buffer: 64 KB, so a copy into it starts on
/// a GPU large page.
pub const STAGE_ALIGN: i64 = 65536;

/// Purpose: This function rounds `v` up to a multiple of `a`.
pub fn align_to(v: i64, a: i64) -> i64 {
    (v + a - 1) / a * a
}

/// Purpose: This function gives the threads of a norm's block on NVIDIA,
/// for rows of `n` values: about four values a thread, a whole number of
/// warps, at most [`NORM_MAX_THREADS`].
pub fn norm_threads(n: i64) -> i64 {
    let warps = (n + 127) / 128;
    (warps * 32).clamp(32, NORM_MAX_THREADS)
}

/// The most threads a norm's block has on NVIDIA. The kernel's shared memory
/// holds a sum for each of its warps, so it is the same number.
pub const NORM_MAX_THREADS: i64 = 1024;

/// Purpose: This function gives whether a kernel that works every row at once
/// could write a row of `dst` over another row of `src` before it is read: the
/// two share bytes, and are not the same rows in the same places.
///
/// Inputs:
/// - `dst`, `src`: the twelve words of a record's tensors.
fn overwrites(dst: [i64; 12], src: [i64; 12]) -> bool {
    if dst[0] != src[0] || dst[..10] == src[..10] {
        return false;
    }
    let end = |t: [i64; 12]| {
        let last: i64 = (0..4).map(|d| (t[2 + d] - 1) * t[6 + d]).sum();
        t[1] + last + t[6]
    };
    dst[1] < end(src) && src[1] < end(dst)
}

/// Purpose: This function folds into each norm, on NVIDIA, the ops next to it
/// that only feed it or only use it, so a step launches fewer kernels:
/// - an `add` just before it, whose sum it normalizes: the norm adds the two
///   itself, its src0 and src2, and writes the sum, which later ops read, as
///   its src3;
/// - a `mul` just after it by a weight of one row, its only reader: the norm
///   multiplies by the weight, its src1, and writes the `mul`'s destination.
///
/// A transformer runs each of its norms so, `add`, `rms_norm`, `mul`, and
/// both folds drop three launches to one.
///
/// The plan may put an op's result where an earlier op's source was, which the
/// folded norm still reads, so an op stays apart when the norm's result
/// [`overwrites`] a source of it.
///
/// Inputs:
/// - `ops`: the records, in run order.
/// - `named`: each record's op, sources and destination, by name.
/// - `readers`: how many of the step's ops read each tensor.
///
/// Outputs: the records with the folded ones gone.
fn fuse_norms(
    ops: Vec<[i64; OP_WORDS]>,
    named: &[(&str, Vec<&str>, &str)],
    readers: &HashMap<&str, usize>,
) -> Vec<[i64; OP_WORDS]> {
    let slot = |rec: &[i64; OP_WORDS], s: usize| -> [i64; 12] {
        rec[1 + s * 12..13 + s * 12].try_into().expect("twelve words")
    };
    let put = |rec: &mut [i64; OP_WORDS], s: usize, words: [i64; 12]| {
        rec[1 + s * 12..13 + s * 12].copy_from_slice(&words)
    };
    // ne, nb, type and token axis: the same tensor shape and layout.
    let same_shape = |a: [i64; 12], b: [i64; 12]| a[2..12] == b[2..12];
    let f32_row = |t: [i64; 12]| t[10] == 0 && t[6] == 4;
    let mut out: Vec<[i64; OP_WORDS]> = Vec::with_capacity(ops.len());
    // The record each of `out`'s came from, by its place in `ops`.
    let mut from: Vec<usize> = Vec::with_capacity(ops.len());
    let mut i = 0;
    while i < ops.len() {
        let (kind, inputs, output) = &named[i];
        if *kind != "rms_norm" {
            out.push(ops[i]);
            from.push(i);
            i += 1;
            continue;
        }
        let mut rec = ops[i];
        let x = slot(&rec, 0);
        let mut took = 1;
        // The mul just after, by a weight of one row, the norm's only reader.
        if let Some((nk, nin, _)) = named.get(i + 1)
            && *nk == "mul"
            && nin.first() == Some(output)
            && readers.get(output) == Some(&1)
        {
            let mul = ops[i + 1];
            let (w, dst) = (slot(&mul, 1), slot(&mul, 4));
            let one_row = w[3..6] == [1, 1, 1] && w[2] == x[2];
            let same_rows = dst[2..6] == slot(&rec, 4)[2..6];
            if one_row && f32_row(w) && same_rows && !overwrites(dst, x) {
                put(&mut rec, 1, w);
                put(&mut rec, 4, dst);
                took = 2;
            }
        }
        // The add just before, whose sum this norm reads, both its sources
        // the sum's shape.
        if let Some(&p) = from.last()
            && p + 1 == i
            && named[p].0 == "add"
            && inputs.first() == Some(&named[p].2)
        {
            let add = ops[p];
            let (a, b, sum) = (slot(&add, 0), slot(&add, 1), slot(&add, 4));
            let shapes = a[2..6] == sum[2..6] && b[2..6] == sum[2..6] && same_shape(sum, x);
            let dst = slot(&rec, 4);
            if shapes && !overwrites(dst, a) && !overwrites(dst, b) {
                out.pop();
                from.pop();
                put(&mut rec, 0, a);
                put(&mut rec, 2, b);
                put(&mut rec, 3, sum);
            }
        }
        out.push(rec);
        from.push(i);
        i += took;
    }
    out
}

/// Purpose: This function chooses how NVIDIA's `k_mul_mv` kernels work a
/// `mul_mat` for one token of K values a row and M rows: the rows a group of
/// warps reads at once, 8 or 4, and the warps that share a group, its slices,
/// 1, 2 or 4, each taking every so many 1024 values of K. More rows read the
/// column fewer times and keep more loads in flight; more slices give a
/// matrix of few rows enough warps. It takes 8 rows and the fewest slices
/// that make [`MV_WARPS_WANTED`] warps, as many as K allows when none do: a
/// slice for every 1024 values, up to 4. When even that leaves fewer than
/// [`MV_WARPS_FLOOR`], it takes 4 rows the same way.
///
/// Outputs: the rows and the slices, which ints 3 and 4 of the op carry.
pub fn mv_layout(k: i64, m: i64) -> (i64, i64) {
    let most = if k <= 1024 {
        1
    } else if k <= 2048 {
        2
    } else {
        4
    };
    let slices = mv_slices(m / 8, most);
    if m / 8 * slices >= MV_WARPS_FLOOR { (8, slices) } else { (4, mv_slices(m / 4, most)) }
}

/// Purpose: This function takes the fewest slices, 1, 2 or 4, that make
/// [`MV_WARPS_WANTED`] warps of `groups` groups.
///
/// Inputs:
/// - `groups`: the groups of rows the matrix makes.
/// - `most`: the most slices K allows.
///
/// Outputs: the slices, or `most` when none make enough warps.
fn mv_slices(groups: i64, most: i64) -> i64 {
    [1, 2, 4]
        .into_iter()
        .filter(|s| *s <= most)
        .find(|s| groups * s >= MV_WARPS_WANTED)
        .unwrap_or(most)
}

/// Purpose: This function works out how to slide the KV cache in place, for
/// the architectures whose cache is one row of whole roped keys per cell:
/// llama, qwen2, qwen3 and qwen3moe. A model with a compressed cache, such as
/// deepseek2's, or one with layers of their own window, such as llama4's, is
/// not one a shift can move.
///
/// Inputs:
/// - `arch`: the step's architecture.
/// - `n_layer`: its layers.
/// - `ropes`: every rope op's head width, heads, floats, dimensions and mode.
/// - `tensor`: finds a tensor of the plan.
///
/// Outputs: the shift, or `None` when the cache cannot be shifted.
fn kv_shift(
    arch: &str,
    n_layer: u32,
    ropes: &[(i64, i64, [i64; 4], i64, i64)],
    tensor: impl Fn(&str) -> Option<Tensor>,
) -> Option<KvShift> {
    if !["llama", "qwen2", "qwen3", "qwen3moe"].contains(&arch) || n_layer == 0 {
        return None;
    }
    let first_k = tensor("cache_k_l0")?;
    // K's rope is the one whose heads fill a row of the K cache.
    let mut k_ropes = ropes.iter().filter(|r| r.0 * r.1 == first_k.ne[0]);
    let &(head_dim, n_head_kv, floats, n_dims, mode) = k_ropes.next()?;
    if k_ropes.any(|r| (r.2, r.3, r.4) != (floats, n_dims, mode)) || n_dims > head_dim {
        return None;
    }
    let mut layers = Vec::new();
    for l in 0..n_layer {
        let k = tensor(&format!("cache_k_l{l}"))?;
        let v = tensor(&format!("cache_v_l{l}"))?;
        if ![0, 1, 30].contains(&k.ty) || k.ne[0] != first_k.ne[0] || k.ne[1] != v.ne[1] {
            return None;
        }
        layers.push(KvLayer {
            k: k.addr,
            v: v.addr,
            k_row: k.nb[1],
            v_row: v.nb[1],
            k_type: k.ty,
            k_spill: None,
            v_spill: None,
        });
    }
    Some(KvShift { layers, head_dim, n_head_kv, floats, n_dims, mode, split: 0 })
}

/// Purpose: This struct holds the tokenizer's tables, as the prelude reads them.
struct Tokenizer {
    stops: Vec<i64>,
    pieces: String,
    vocabulary: super::vocabulary::Vocabulary,
    added: String,
    split: i64,
    turns: Vec<String>,
    turns_why: Option<String>,
}

/// Purpose: This function reads the plan's tokenizer into the prelude's tables.
///
/// Inputs:
/// - `model`: the model's name, for messages.
/// - `plan`: the plan.
///
/// Outputs: the tables, or a message naming a tokenizer the prelude cannot run.
fn read_tokenizer(model: &str, plan: &Plan) -> Result<Tokenizer, String> {
    let fail = |m: String| format!("model {model}: {m}");
    let t = plan.tokenizer.as_ref().ok_or_else(|| {
        fail("the plan carries no tokenizer; dovata 3.2 or later plans with one".into())
    })?;
    if t.kind != "gpt2" {
        return Err(fail(format!(
            "its tokenizer is {:?}, and a program runs byte-level BPE (gpt2) only so far",
            t.kind
        )));
    }
    // The model's tokenizer.json, as Hugging Face writes it.
    let def: serde_json::Value = serde_json::from_str(&t.definition)
        .map_err(|e| fail(format!("its tokenizer.json does not read ({e})")))?;

    let mut by_id: BTreeMap<i64, String> = BTreeMap::new();
    if let Some(vocab) = def["model"]["vocab"].as_object() {
        for (piece, id) in vocab {
            if let Some(id) = id.as_i64() {
                by_id.insert(id, piece.clone());
            }
        }
    }
    let mut added = String::new();
    let mut special = String::new();
    let mut endoftext = None;
    for a in def["added_tokens"].as_array().into_iter().flatten() {
        let (Some(id), Some(text)) = (a["id"].as_i64(), a["content"].as_str()) else { continue };
        by_id.insert(id, text.to_string());
        added.push_str(&format!("{id} {text}\n"));
        if a["special"].as_bool() == Some(true) && !text.contains('\n') {
            special.push_str(text);
            special.push('\n');
        }
        if text == "<|endoftext|>" {
            endoftext = Some(id);
        }
    }
    let max = by_id.keys().next_back().copied().unwrap_or(-1);
    let mut pieces = String::new();
    for id in 0..=max {
        let p = by_id.get(&id).map(String::as_str).unwrap_or("");
        if p.contains('\n') {
            return Err(fail(format!(
                "token {id} holds a line break, which the table cannot carry"
            )));
        }
        pieces.push_str(p);
        pieces.push('\n');
    }
    let mut merges = String::new();
    for m in def["model"]["merges"].as_array().into_iter().flatten() {
        let line = match m {
            serde_json::Value::String(s) => s.clone(),
            serde_json::Value::Array(pair) => format!(
                "{} {}",
                pair.first().and_then(|x| x.as_str()).unwrap_or(""),
                pair.get(1).and_then(|x| x.as_str()).unwrap_or("")
            ),
            _ => continue,
        };
        merges.push_str(&line);
        merges.push('\n');
    }

    let normalizer = &def["normalizer"];
    let fine = normalizer.is_null() || normalizer["type"] == "NFC";
    if !fine {
        return Err(fail(format!(
            "its tokenizer normalizes text with {}, which the prelude does not do yet",
            normalizer["type"]
        )));
    }
    let split = pre_tokenizer(&def["pre_tokenizer"]).ok_or_else(|| {
        fail("its tokenizer splits text with a pattern the prelude does not know".into())
    })?;

    let mut stops: Vec<i64> = t.stop.iter().map(|&id| i64::from(id)).collect();
    // A raw completion ends at `<|endoftext|>`, which the GGUF does not list.
    if let Some(id) = endoftext
        && !stops.contains(&id)
    {
        stops.push(id);
    }
    let (turns, turns_why) = match &t.turns {
        dovata::tokenize::Turns::Fixed(f) => (
            vec![
                f.bos.clone(),
                f.implicit.clone(),
                f.system.0.clone(),
                f.system.1.clone(),
                f.user.0.clone(),
                f.user.1.clone(),
                f.assistant.0.clone(),
                f.assistant.1.clone(),
                f.open.clone(),
                f.open_think.clone(),
                f.end.clone(),
                f.think.0.clone(),
                f.think.1.clone(),
                special,
            ],
            None,
        ),
        dovata::tokenize::Turns::Unsupported(why) => (Vec::new(), Some(why.clone())),
        dovata::tokenize::Turns::None => (
            Vec::new(),
            Some(
                "its plan has no turn format: its GGUF has no chat template, or dovata added \
                 it before 3.4; remove it and add it again"
                    .to_string(),
            ),
        ),
    };
    let vocabulary =
        super::vocabulary::Vocabulary::build(&pieces, &merges, &added).map_err(fail)?;
    Ok(Tokenizer { stops, pieces, vocabulary, added, split, turns, turns_why })
}

/// Purpose: This function works out which split a pre-tokenizer makes.
///
/// Inputs:
/// - `p`: tokenizer.json's `pre_tokenizer`.
///
/// Outputs: 1 for Qwen 2's pattern, 2 for Llama 3's, 3 for GPT-2's, or `None`.
fn pre_tokenizer(p: &serde_json::Value) -> Option<i64> {
    let mut patterns = Vec::new();
    let mut byte_level_regex = false;
    let mut stack = vec![p];
    while let Some(v) = stack.pop() {
        if let Some(list) = v["pretokenizers"].as_array() {
            stack.extend(list);
        }
        if v["type"] == "Split"
            && let Some(r) = v["pattern"]["Regex"].as_str()
        {
            patterns.push(r.to_string());
        }
        if v["type"] == "ByteLevel" && v["use_regex"].as_bool().unwrap_or(true) {
            byte_level_regex = true;
        }
    }
    match patterns.as_slice() {
        [r] if r == TEKKEN => Some(4),
        [r] if r.contains(r"\p{N}{1,3}") => Some(2),
        [r] if r.contains(r"[^\r\n\p{L}\p{N}]?\p{L}+") && r.contains(r"\p{N}") => Some(1),
        [] if byte_level_regex => Some(3),
        [r] if r.contains(r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+") => Some(3),
        _ => None,
    }
}

/// The split Mistral's Tekken tokenizers use, and NVIDIA's Nemotron 3 models.
const TEKKEN: &str = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";

#[cfg(test)]
mod tests;
