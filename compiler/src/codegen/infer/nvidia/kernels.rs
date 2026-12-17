//! The NVIDIA kernels: one per op in `crate::infer::plan::KERNELS`, written as
//! LLVM IR from Rust, optimized with LLVM's `default<O3>` pipeline for the
//! NVPTX backend, and written out as PTX text. The program carries the PTX, and
//! NVIDIA's driver compiles it for the card when the program loads it, so one
//! program runs on every GPU from [`SM`] on.
//!
//! The math is `src/infer/kernels.metal`'s, op for op, so a step on NVIDIA and
//! a step on a Mac compute the same values. What differs is how a kernel asks
//! which thread it is, adds across a warp, and waits for its block, which are
//! NVVM intrinsics here; and where a Metal kernel loops over 32 values with
//! `#pragma unroll`, the loop here runs in Rust, so the IR already holds the 32
//! copies.
//!
//! Every kernel takes the same [`abi`] parameters: the five tensors' device
//! addresses, then each tensor's shape, strides and type, then the op's floats
//! and ints, all eight-byte words. The step packs them into one buffer and
//! passes it with `CU_LAUNCH_PARAM_BUFFER_POINTER`, so a kernel's parameters
//! are plain registers, never a struct in memory.
//!
//! The PTX reaches a program as an object the linker adds, [`object`], which
//! exports it as [`PTX_SYMBOL`]. Building it takes LLVM seconds; building the
//! kernels' IR takes milliseconds. So the object is kept in the library cache
//! under the SHA-256 of that IR and of what turns it into PTX, and a build
//! whose kernels are unchanged links the one an earlier build left.

use std::sync::OnceLock;

use inkwell::attributes::{Attribute, AttributeLoc};
use inkwell::basic_block::BasicBlock;
use inkwell::builder::Builder;
use inkwell::context::Context;
use inkwell::module::{Linkage, Module};
use inkwell::passes::PassBuilderOptions;
use inkwell::targets::{
    CodeModel, FileType, InitializationConfig, RelocMode, Target, TargetMachine, TargetTriple,
};
use inkwell::types::{BasicMetadataTypeEnum, BasicType, BasicTypeEnum};
use inkwell::values::{
    BasicMetadataValueEnum, BasicValue, BasicValueEnum, FloatValue, FunctionValue, IntValue,
    PointerValue,
};
use inkwell::{AddressSpace, FloatPredicate, IntPredicate, OptimizationLevel};

use crate::infer::plan::{KERNELS, SSM_D_CONV, SSM_D_STATE, unary};

/// The oldest GPU generation the PTX runs on: Ampere's GA10x, compute
/// capability 8.6, the RTX 3090's. NVIDIA's driver compiles it for any newer
/// card, such as the RTX 2000 Ada's 8.9, when the program loads it.
pub const SM: &str = "sm_86";

/// The PTX ISA version: 7.1, the first that knows `sm_86`, which driver r455
/// and later read.
const PTX_FEATURES: &str = "+ptx71";

/// The optimization pipeline the kernels run before they become PTX.
const PIPELINE: &str = "default<O3>";

/// The threads in a block for every kernel but `k_mul_mm`. A multiple of 32,
/// so the 32 threads that share an output are always one warp.
pub const BLOCK: i64 = 128;

/// The threads in a `k_mul_mm` block: two warps.
pub const MM_BLOCK: i64 = 64;

/// The rows of weights and the tokens one `k_mul_mm` block computes, as
/// `threads::TILE` in the plan says.
const TILE: i64 = crate::infer::plan::threads::TILE;

/// Where each kernel parameter sits in the buffer the step passes: every one an
/// eight-byte word.
pub mod abi {
    /// Words 0 to 4: the device address of each source, then the destination,
    /// at its tensor's byte offset; 0 for a source the op does not take.
    pub const PTRS: usize = 5;
    /// The words that describe one tensor: `ne` four times, `nb` four times,
    /// and the ggml type.
    pub const TENSOR: usize = 9;
    /// The first word of tensor `slot`'s description.
    pub const fn tensor(slot: usize) -> usize {
        PTRS + slot * TENSOR
    }
    /// The op's eight floats, two to a word, low half first.
    pub const FLOATS: usize = PTRS + 5 * TENSOR;
    /// The op's eight ints; the step sets the last two. Int 6 is the device
    /// address of an i64 holding how many cache cells hold tokens, which the
    /// step writes with its inputs, so a step's launches are the same at every
    /// position and replay as one CUDA graph; int 7 is the number of outputs.
    pub const INTS: usize = FLOATS + 4;
    /// Every word.
    pub const WORDS: usize = INTS + 8;
}

/// ggml's element types, by the numbers GGUF files use.
const T_F32: i64 = 0;
const T_F16: i64 = 1;
const T_Q4_0: i64 = 2;
const T_Q4_1: i64 = 3;
const T_Q5_0: i64 = 6;
const T_Q8_0: i64 = 8;
const T_Q4_K: i64 = 12;
const T_Q5_K: i64 = 13;
const T_Q6_K: i64 = 14;
/// q6_K's bits grouped by part, rows on 16 bytes: `dovata::repack`'s `q6_K_r`.
const T_Q6_K_R: i64 = dovata::repack::Q6_K_R as i64;
/// q4_K's quants grouped by 32 values, then its blocks' factors and scales:
/// `dovata::repack`'s `q4_K_r`.
const T_Q4_K_R: i64 = dovata::repack::Q4_K_R as i64;
/// The layouts whose prompt tiles a block stages in shared memory together.
pub const STAGED: [i64; 2] = [T_Q4_K_R, T_Q6_K_R];
const T_I64: i64 = 27;
const T_BF16: i64 = 30;
const T_I32: i64 = 26;

/// The symbol the kernels' object exports the PTX as, NUL-terminated, for
/// `cuModuleLoadData`.
pub const PTX_SYMBOL: &str = "jade_kernels_ptx";

/// Purpose: This function gives the kernels as PTX, built once per compiler
/// process: every program carries the same text.
///
/// Outputs: the PTX, or LLVM's complaint.
pub fn ptx() -> Result<String, String> {
    static PTX: OnceLock<Result<String, String>> = OnceLock::new();
    PTX.get_or_init(|| {
        let ctx = Context::create();
        let (m, tm) = module(&ctx)?;
        to_ptx(&m, &tm)
    })
    .clone()
}

/// Purpose: This function gives the object that carries the kernels' PTX to
/// the linker, from `dir` when an earlier build left it there, else built and
/// left there for the next. A `.key` file beside it remembers which object this
/// compiler's kernels are, so only a compiler's first build makes their IR.
///
/// Inputs:
/// - `dir`: the directory the objects are kept in, made if it is missing.
///
/// Outputs: the object's path, or why it could not be built or written.
pub fn object(dir: &std::path::Path) -> Result<std::path::PathBuf, String> {
    static OBJECT: OnceLock<Result<std::path::PathBuf, String>> = OnceLock::new();
    OBJECT
        .get_or_init(|| {
            let (a, b, c) = inkwell::support::get_llvm_version();
            let note = format!("{}-{a}.{b}.{c}.key", env!("JADE_SOURCE_HASH"));
            let object_of = |key: &str| dir.join(format!("kernels-{key}.o"));
            if let Ok(known) = std::fs::read_to_string(dir.join(&note)) {
                let path = object_of(&known);
                if path.is_file() {
                    return Ok(path);
                }
            }
            let ctx = Context::create();
            let (m, tm) = module(&ctx)?;
            let key = key(&m);
            let path = object_of(&key);
            // Without the note the next build only makes the IR again.
            std::fs::create_dir_all(dir).ok();
            crate::codegen::libcache::write_atomic(dir, &note, key.as_bytes()).ok();
            if path.is_file() {
                return Ok(path);
            }
            let ptx = to_ptx(&m, &tm)?;
            let bytes = ptx_object(&ptx)?;
            std::fs::create_dir_all(dir)
                .and_then(|()| {
                    let name = path.file_name().and_then(|n| n.to_str()).unwrap_or_default();
                    crate::codegen::libcache::write_atomic(dir, name, &bytes)
                })
                .map_err(|e| format!("could not keep the GPU kernels in {}: {e}", dir.display()))
        })
        .clone()
}

/// Purpose: This function gives the kernels' cache key: 64 hex digits of the
/// SHA-256 of LLVM's version, the NVPTX target, its features and pipeline, and
/// the kernels' IR before optimization, each prefixed by its length.
fn key(m: &Module<'_>) -> String {
    use sha2::{Digest, Sha256};
    let (a, b, c) = inkwell::support::get_llvm_version();
    let llvm = format!("{a}.{b}.{c}");
    let ir = m.print_to_string().to_string();
    let mut h = Sha256::new();
    for part in [llvm.as_str(), SM, PTX_FEATURES, PIPELINE, ir.as_str()] {
        h.update((part.len() as u64).to_le_bytes());
        h.update(part.as_bytes());
    }
    h.finalize().iter().map(|b| format!("{b:02x}")).collect()
}

/// Purpose: This function wraps the PTX in an object for this machine that
/// exports it, NUL-terminated, as [`PTX_SYMBOL`].
fn ptx_object(ptx: &str) -> Result<Vec<u8>, String> {
    let ctx = Context::create();
    let m = ctx.create_module("jade_kernels");
    let text = ctx.const_string(ptx.as_bytes(), true);
    let g = m.add_global(text.get_type(), None, PTX_SYMBOL);
    g.set_initializer(&text);
    g.set_constant(true);
    g.set_linkage(Linkage::External);
    let machine = crate::codegen::target_machine()?;
    crate::codegen::set_target(&m, &machine);
    machine
        .write_to_memory_buffer(&m, FileType::Object)
        .map(|b| b.as_slice().to_vec())
        .map_err(|e| format!("writing the GPU kernels' object: {e}"))
}

/// Purpose: This function has LLVM optimize the kernels' module and its
/// NVPTX backend write it as PTX.
fn to_ptx(m: &Module<'_>, tm: &TargetMachine) -> Result<String, String> {
    m.run_passes(PIPELINE, tm, PassBuilderOptions::create())
        .map_err(|e| format!("optimizing the NVIDIA kernels: {e}"))?;
    let buf = tm
        .write_to_memory_buffer(m, FileType::Assembly)
        .map_err(|e| format!("writing the NVIDIA kernels as PTX: {e}"))?;
    Ok(String::from_utf8_lossy(buf.as_slice()).into_owned())
}

/// Purpose: This function writes every kernel into a module for the NVPTX
/// target, unoptimized, and gives it with the target machine that turns it
/// into PTX.
fn module(ctx: &Context) -> Result<(Module<'_>, TargetMachine), String> {
    Target::initialize_nvptx(&InitializationConfig::default());
    let triple = TargetTriple::create("nvptx64-nvidia-cuda");
    let target = Target::from_triple(&triple).map_err(|e| format!("NVPTX: {e}"))?;
    let tm = target
        .create_target_machine(
            &triple,
            SM,
            PTX_FEATURES,
            OptimizationLevel::Aggressive,
            RelocMode::Default,
            CodeModel::Default,
        )
        .ok_or("LLVM could not make a target machine for NVPTX")?;
    let m = ctx.create_module("jade_kernels");
    m.set_triple(&triple);
    m.set_data_layout(&tm.get_target_data().get_data_layout());
    for name in KERNELS {
        match *name {
            "k_get_rows" => k_get_rows(ctx, &m),
            "k_rms_norm" => k_rms_norm(ctx, &m),
            "k_mul" => k_binary(ctx, &m, name, Bin::Mul),
            "k_add" => k_binary(ctx, &m, name, Bin::Add),
            "k_div" => k_binary(ctx, &m, name, Bin::Div),
            "k_mul_mat" => k_mul_mat(ctx, &m),
            "k_rope" => k_rope(ctx, &m),
            "k_cpy" => k_cpy(ctx, &m),
            "k_set_rows" => k_set_rows(ctx, &m),
            "k_swiglu" => k_swiglu(ctx, &m),
            "k_flash_attn" => k_flash_attn(ctx, &m),
            "k_mul_mm" => k_mul_mm(ctx, &m),
            "k_soft_max" => k_soft_max(ctx, &m),
            "k_argsort" => k_argsort(ctx, &m),
            "k_sum_rows" => k_sum_rows(ctx, &m),
            "k_clamp" => k_clamp(ctx, &m),
            "k_mul_mat_id" => k_mul_mat_id(ctx, &m),
            "k_mul_mm_id" => k_mul_mm_id(ctx, &m, name, false),
            "k_unary" => k_unary(ctx, &m),
            "k_ssm_conv" => k_ssm_conv(ctx, &m),
            "k_ssm_scan" => k_ssm_scan(ctx, &m),
            other => return Err(format!("internal compiler error: no NVIDIA kernel {other}")),
        }
    }
    // NVIDIA's alone, so not in KERNELS, which Metal's library answers too.
    k_flash_attn_tile(ctx, &m);
    k_mul_mm_tc(ctx, &m, "k_mul_mm_tc", false);
    k_mul_mm_tc(ctx, &m, "k_mul_mm_blocks", true);
    k_expert_picks(ctx, &m);
    k_expert_swap(ctx, &m);
    k_expert_fetch(ctx, &m);
    k_mul_mm_id(ctx, &m, "k_mul_mm_id_blocks", true);
    k_mul_mm_q8(ctx, &m);
    k_flash_attn_tc(ctx, &m, "k_flash_attn_tc", None);
    k_flash_attn_tc(ctx, &m, "k_flash_attn_tc_128", Some(128));
    k_attn_part(ctx, &m);
    for (name, rows, slices) in MV_KERNELS {
        k_mul_mv(ctx, &m, name, rows, slices);
    }
    for (name, cols) in MVC_KERNELS {
        k_mul_mv_cols(ctx, &m, name, cols);
    }
    k_mul_mv_q8(ctx, &m);
    k_attn_merge(ctx, &m, "k_attn_merge", ATTN_PARTS);
    k_attn_merge(ctx, &m, "k_flash_attn_join", FAT_PIECES);
    k_pick(ctx, &m);
    m.verify().map_err(|e| format!("internal compiler error: the NVIDIA kernels: {e}"))?;
    Ok((m, tm))
}

// ── the builder ─────────────────────────────────────────────────────────────

/// Purpose: This struct builds one kernel or device function. Locals are
/// stack slots in the entry block, which SROA turns into registers, the way
/// the program's own builder `F` works.
struct K<'a, 'ctx> {
    ctx: &'ctx Context,
    m: &'a Module<'ctx>,
    b: Builder<'ctx>,
    allocas: Builder<'ctx>,
    func: FunctionValue<'ctx>,
    entry: BasicBlock<'ctx>,
    body: BasicBlock<'ctx>,
}

/// The address space of the GPU's global memory, and of a block's shared
/// memory, in NVPTX.
const GLOBAL: u16 = 1;
const SHARED: u16 = 3;

impl<'a, 'ctx> K<'a, 'ctx> {
    /// Purpose: This function starts a function.
    ///
    /// Inputs:
    /// - `ctx`, `m`: the module's context and the module.
    /// - `name`: the function.
    /// - `ret`: its result, or `None`.
    /// - `params`: its parameters.
    /// - `kernel`: whether it is a kernel the host launches, rather than a
    ///   device function the kernels call.
    fn new(
        ctx: &'ctx Context,
        m: &'a Module<'ctx>,
        name: &str,
        ret: Option<BasicTypeEnum<'ctx>>,
        params: &[BasicMetadataTypeEnum<'ctx>],
        kernel: bool,
    ) -> Self {
        let ty = match ret {
            Some(r) => r.fn_type(params, false),
            None => ctx.void_type().fn_type(params, false),
        };
        let linkage = if kernel { Linkage::External } else { Linkage::Internal };
        let func = m.add_function(name, ty, Some(linkage));
        if kernel {
            // CallingConv::PTX_Kernel: the backend writes a `.entry`.
            func.set_call_conventions(71);
        }
        let entry = ctx.append_basic_block(func, "entry");
        let body = ctx.append_basic_block(func, "body");
        let b = ctx.create_builder();
        b.position_at_end(body);
        let allocas = ctx.create_builder();
        allocas.position_at_end(entry);
        K { ctx, m, b, allocas, func, entry, body }
    }

    /// Purpose: This function starts a kernel with the [`abi`] parameters.
    fn kernel(ctx: &'ctx Context, m: &'a Module<'ctx>, name: &str) -> Self {
        let g = ctx.ptr_type(AddressSpace::from(GLOBAL));
        let i64t = ctx.i64_type();
        let mut ps: Vec<BasicMetadataTypeEnum> = vec![g.into(); abi::PTRS];
        ps.extend(std::iter::repeat_n(BasicMetadataTypeEnum::from(i64t), abi::WORDS - abi::PTRS));
        K::new(ctx, m, name, None, &ps, true)
    }

    /// Purpose: This function ends the function: the entry block, which holds
    /// the locals, runs on into the body.
    fn finish(self) {
        if self.no_terminator() {
            if self.func.get_type().get_return_type().is_none() {
                self.b.build_return(None).unwrap();
            } else {
                self.b.build_unreachable().unwrap();
            }
        }
        self.allocas.build_unconditional_branch(self.body).unwrap();
        let _ = self.entry;
    }

    fn no_terminator(&self) -> bool {
        self.b.get_insert_block().is_some_and(|bb| bb.get_terminator().is_none())
    }

    // ── types and constants ──────────────────────────────────────────────

    fn i8t(&self) -> inkwell::types::IntType<'ctx> {
        self.ctx.i8_type()
    }
    fn i32t(&self) -> inkwell::types::IntType<'ctx> {
        self.ctx.i32_type()
    }
    fn i64t(&self) -> inkwell::types::IntType<'ctx> {
        self.ctx.i64_type()
    }
    fn f32t(&self) -> inkwell::types::FloatType<'ctx> {
        self.ctx.f32_type()
    }

    /// An i64 constant.
    fn c(&self, v: i64) -> IntValue<'ctx> {
        self.i64t().const_int(v as u64, true)
    }
    /// An i32 constant.
    fn c32(&self, v: i64) -> IntValue<'ctx> {
        self.i32t().const_int(v as u64, true)
    }
    /// An f32 constant.
    fn cf(&self, v: f64) -> FloatValue<'ctx> {
        self.f32t().const_float(v)
    }

    // ── parameters ──────────────────────────────────────────────────────

    fn param(&self, i: usize) -> BasicValueEnum<'ctx> {
        self.func.get_nth_param(i as u32).expect("the parameter exists")
    }
    fn pi(&self, i: usize) -> IntValue<'ctx> {
        self.param(i).into_int_value()
    }
    fn pp(&self, i: usize) -> PointerValue<'ctx> {
        self.param(i).into_pointer_value()
    }
    fn pf(&self, i: usize) -> FloatValue<'ctx> {
        self.param(i).into_float_value()
    }

    /// Tensor `slot`'s address: the kernel's parameter.
    fn tp(&self, slot: usize) -> PointerValue<'ctx> {
        self.pp(slot)
    }
    /// Tensor `slot`'s `ne[d]`.
    fn ne(&self, slot: usize, d: usize) -> IntValue<'ctx> {
        self.pi(abi::tensor(slot) + d)
    }
    /// Tensor `slot`'s `nb[d]`.
    fn nb(&self, slot: usize, d: usize) -> IntValue<'ctx> {
        self.pi(abi::tensor(slot) + 4 + d)
    }
    /// Tensor `slot`'s ggml type.
    fn ty(&self, slot: usize) -> IntValue<'ctx> {
        self.pi(abi::tensor(slot) + 8)
    }
    /// The op's float `k`.
    fn fparam(&self, k: usize) -> FloatValue<'ctx> {
        let w = self.pi(abi::FLOATS + k / 2);
        let w = if k % 2 == 1 { self.lshr(w, self.c(32)) } else { w };
        let bits = self.b.build_int_truncate(w, self.i32t(), "").unwrap();
        self.b.build_bit_cast(bits, self.f32t(), "").unwrap().into_float_value()
    }
    /// The op's int `k`.
    fn iparam(&self, k: usize) -> IntValue<'ctx> {
        self.pi(abi::INTS + k)
    }
    /// How many outputs the op computes: int 7, set by the step.
    fn count(&self) -> IntValue<'ctx> {
        self.iparam(7)
    }

    // ── integers ────────────────────────────────────────────────────────

    fn add(&self, a: IntValue<'ctx>, b: IntValue<'ctx>) -> IntValue<'ctx> {
        self.b.build_int_add(a, b, "").unwrap()
    }
    fn sub(&self, a: IntValue<'ctx>, b: IntValue<'ctx>) -> IntValue<'ctx> {
        self.b.build_int_sub(a, b, "").unwrap()
    }
    fn mul(&self, a: IntValue<'ctx>, b: IntValue<'ctx>) -> IntValue<'ctx> {
        self.b.build_int_mul(a, b, "").unwrap()
    }
    fn div(&self, a: IntValue<'ctx>, b: IntValue<'ctx>) -> IntValue<'ctx> {
        self.b.build_int_signed_div(a, b, "").unwrap()
    }
    fn rem(&self, a: IntValue<'ctx>, b: IntValue<'ctx>) -> IntValue<'ctx> {
        self.b.build_int_signed_rem(a, b, "").unwrap()
    }
    fn and(&self, a: IntValue<'ctx>, b: IntValue<'ctx>) -> IntValue<'ctx> {
        self.b.build_and(a, b, "").unwrap()
    }
    fn or(&self, a: IntValue<'ctx>, b: IntValue<'ctx>) -> IntValue<'ctx> {
        self.b.build_or(a, b, "").unwrap()
    }
    fn shl(&self, a: IntValue<'ctx>, b: IntValue<'ctx>) -> IntValue<'ctx> {
        self.b.build_left_shift(a, b, "").unwrap()
    }
    fn lshr(&self, a: IntValue<'ctx>, b: IntValue<'ctx>) -> IntValue<'ctx> {
        self.b.build_right_shift(a, b, false, "").unwrap()
    }
    fn cmp(&self, p: IntPredicate, a: IntValue<'ctx>, b: IntValue<'ctx>) -> IntValue<'ctx> {
        self.b.build_int_compare(p, a, b, "").unwrap()
    }
    fn lt(&self, a: IntValue<'ctx>, b: IntValue<'ctx>) -> IntValue<'ctx> {
        self.cmp(IntPredicate::SLT, a, b)
    }
    fn ge(&self, a: IntValue<'ctx>, b: IntValue<'ctx>) -> IntValue<'ctx> {
        self.cmp(IntPredicate::SGE, a, b)
    }
    fn eq(&self, a: IntValue<'ctx>, b: IntValue<'ctx>) -> IntValue<'ctx> {
        self.cmp(IntPredicate::EQ, a, b)
    }
    fn land(&self, a: IntValue<'ctx>, b: IntValue<'ctx>) -> IntValue<'ctx> {
        self.and(a, b)
    }
    fn lor(&self, a: IntValue<'ctx>, b: IntValue<'ctx>) -> IntValue<'ctx> {
        self.or(a, b)
    }
    fn sel_i(&self, c: IntValue<'ctx>, a: IntValue<'ctx>, b: IntValue<'ctx>) -> IntValue<'ctx> {
        self.b.build_select(c, a, b, "").unwrap().into_int_value()
    }
    fn min(&self, a: IntValue<'ctx>, b: IntValue<'ctx>) -> IntValue<'ctx> {
        self.sel_i(self.lt(a, b), a, b)
    }
    /// `a / b` for non-negative values below 2^31, worked in 32 bits: a 64-bit
    /// division is a long software routine on the GPU, a 32-bit one a short
    /// one. Every count and index of the models the kernels run fits.
    fn udiv(&self, a: IntValue<'ctx>, b: IntValue<'ctx>) -> IntValue<'ctx> {
        let q = self.b.build_int_unsigned_div(self.narrow(a), self.narrow(b), "").unwrap();
        self.b.build_int_z_extend(q, self.i64t(), "").unwrap()
    }
    /// `a % b`, as [`K::udiv`].
    fn urem(&self, a: IntValue<'ctx>, b: IntValue<'ctx>) -> IntValue<'ctx> {
        let r = self.b.build_int_unsigned_rem(self.narrow(a), self.narrow(b), "").unwrap();
        self.b.build_int_z_extend(r, self.i64t(), "").unwrap()
    }
    /// Whether a global address is a multiple of 16 bytes.
    fn aligned16(&self, p: PointerValue<'ctx>) -> IntValue<'ctx> {
        let a = self.b.build_ptr_to_int(p, self.i64t(), "").unwrap();
        self.eq(self.and(a, self.c(15)), self.c(0))
    }
    /// Whether a weight row of type `wt` starts where [`K::quants32`] can read
    /// its blocks: on 16 bytes for q4_K and q5_K, whose blocks are multiples
    /// of 16 bytes, and on 2 for the others, whose blocks are even. f32, f16
    /// and bf16 rows are read a value at a time, from anywhere.
    fn row_ok(&self, w: PointerValue<'ctx>, wt: IntValue<'ctx>) -> IntValue<'ctx> {
        let a = self.b.build_ptr_to_int(w, self.i64t(), "").unwrap();
        let wide = self.lor(
            self.lor(self.eq(wt, self.c(T_Q4_K)), self.eq(wt, self.c(T_Q5_K))),
            self.lor(self.eq(wt, self.c(T_Q6_K_R)), self.eq(wt, self.c(T_Q4_K_R))),
        );
        let mask = self.sel_i(wide, self.c(15), self.c(1));
        let floats = self.lor(
            self.eq(wt, self.c(T_F32)),
            self.lor(self.eq(wt, self.c(T_F16)), self.eq(wt, self.c(T_BF16))),
        );
        self.lor(floats, self.eq(self.and(a, mask), self.c(0)))
    }
    /// An i32 widened to i64, signed.
    fn wide(&self, v: IntValue<'ctx>) -> IntValue<'ctx> {
        self.b.build_int_s_extend(v, self.i64t(), "").unwrap()
    }
    /// An i64 narrowed to i32.
    fn narrow(&self, v: IntValue<'ctx>) -> IntValue<'ctx> {
        self.b.build_int_truncate(v, self.i32t(), "").unwrap()
    }

    // ── floats ──────────────────────────────────────────────────────────

    fn fadd(&self, a: FloatValue<'ctx>, b: FloatValue<'ctx>) -> FloatValue<'ctx> {
        self.b.build_float_add(a, b, "").unwrap()
    }
    fn fsub(&self, a: FloatValue<'ctx>, b: FloatValue<'ctx>) -> FloatValue<'ctx> {
        self.b.build_float_sub(a, b, "").unwrap()
    }
    fn fmul(&self, a: FloatValue<'ctx>, b: FloatValue<'ctx>) -> FloatValue<'ctx> {
        self.b.build_float_mul(a, b, "").unwrap()
    }
    fn fdiv(&self, a: FloatValue<'ctx>, b: FloatValue<'ctx>) -> FloatValue<'ctx> {
        self.b.build_float_div(a, b, "").unwrap()
    }
    /// `a * b + c`, fused.
    fn fma(
        &self,
        a: FloatValue<'ctx>,
        b: FloatValue<'ctx>,
        c: FloatValue<'ctx>,
    ) -> FloatValue<'ctx> {
        let f = self.f32t();
        let fun = self.intrinsic("llvm.fma.f32", f.fn_type(&[f.into(), f.into(), f.into()], false));
        self.callf(fun, &[a.into(), b.into(), c.into()])
    }
    fn fcmp(&self, p: FloatPredicate, a: FloatValue<'ctx>, b: FloatValue<'ctx>) -> IntValue<'ctx> {
        self.b.build_float_compare(p, a, b, "").unwrap()
    }
    fn sel_p(
        &self,
        c: IntValue<'ctx>,
        a: PointerValue<'ctx>,
        b: PointerValue<'ctx>,
    ) -> PointerValue<'ctx> {
        self.b.build_select(c, a, b, "").unwrap().into_pointer_value()
    }
    fn sel_f(
        &self,
        c: IntValue<'ctx>,
        a: FloatValue<'ctx>,
        b: FloatValue<'ctx>,
    ) -> FloatValue<'ctx> {
        self.b.build_select(c, a, b, "").unwrap().into_float_value()
    }
    /// An integer, of any width, as an f32.
    fn itof(&self, v: IntValue<'ctx>) -> FloatValue<'ctx> {
        self.b.build_signed_int_to_float(v, self.f32t(), "").unwrap()
    }
    fn fmax(&self, a: FloatValue<'ctx>, b: FloatValue<'ctx>) -> FloatValue<'ctx> {
        self.sel_f(self.fcmp(FloatPredicate::OGT, a, b), a, b)
    }

    /// `2^x`, from the GPU's special function unit, as CUDA's `exp2f` with
    /// `--use_fast_math`: a relative error of about 2^-22.
    fn ex2(&self, x: FloatValue<'ctx>) -> FloatValue<'ctx> {
        let f = self.f32t();
        let fun = self.intrinsic("llvm.nvvm.ex2.approx.f", f.fn_type(&[f.into()], false));
        self.callf(fun, &[x.into()])
    }
    /// `e^x`.
    fn exp(&self, x: FloatValue<'ctx>) -> FloatValue<'ctx> {
        self.ex2(self.fmul(x, self.cf(std::f64::consts::LOG2_E)))
    }
    fn sqrt(&self, x: FloatValue<'ctx>) -> FloatValue<'ctx> {
        let f = self.f32t();
        let fun = self.intrinsic("llvm.sqrt.f32", f.fn_type(&[f.into()], false));
        self.callf(fun, &[x.into()])
    }
    /// The sine and cosine of `x`, any size: reduced to [-pi, pi] in double
    /// precision, where the GPU's approximations are good to about 2^-21.
    fn sincos(&self, x: FloatValue<'ctx>) -> (FloatValue<'ctx>, FloatValue<'ctx>) {
        let d = self.ctx.f64_type();
        let xd = self.b.build_float_ext(x, d, "").unwrap();
        let tau = std::f64::consts::TAU;
        let turns = self.b.build_float_mul(xd, d.const_float(1.0 / tau), "").unwrap();
        let rint = self.intrinsic("llvm.rint.f64", d.fn_type(&[d.into()], false));
        let n = self.callf(rint, &[turns.into()]);
        let back = self.b.build_float_mul(n, d.const_float(tau), "").unwrap();
        let r = self.b.build_float_sub(xd, back, "").unwrap();
        let r = self.b.build_float_trunc(r, self.f32t(), "").unwrap();
        let f = self.f32t();
        let sin = self.intrinsic("llvm.nvvm.sin.approx.f", f.fn_type(&[f.into()], false));
        let cos = self.intrinsic("llvm.nvvm.cos.approx.f", f.fn_type(&[f.into()], false));
        (self.callf(sin, &[r.into()]), self.callf(cos, &[r.into()]))
    }

    // ── calls ───────────────────────────────────────────────────────────

    fn intrinsic(&self, name: &str, ty: inkwell::types::FunctionType<'ctx>) -> FunctionValue<'ctx> {
        self.m.get_function(name).unwrap_or_else(|| self.m.add_function(name, ty, None))
    }
    fn call(
        &self,
        f: FunctionValue<'ctx>,
        args: &[BasicMetadataValueEnum<'ctx>],
    ) -> Option<BasicValueEnum<'ctx>> {
        match self.b.build_call(f, args, "").unwrap().try_as_basic_value() {
            inkwell::values::ValueKind::Basic(v) => Some(v),
            inkwell::values::ValueKind::Instruction(_) => None,
        }
    }
    fn callf(
        &self,
        f: FunctionValue<'ctx>,
        args: &[BasicMetadataValueEnum<'ctx>],
    ) -> FloatValue<'ctx> {
        self.call(f, args).expect("a float result").into_float_value()
    }
    fn sreg(&self, name: &str) -> IntValue<'ctx> {
        let fun = self
            .intrinsic(&format!("llvm.nvvm.read.ptx.sreg.{name}"), self.i32t().fn_type(&[], false));
        let v = self.call(fun, &[]).expect("a register").into_int_value();
        self.b.build_int_z_extend(v, self.i64t(), "").unwrap()
    }
    /// The thread's index in its block.
    fn tid(&self) -> IntValue<'ctx> {
        self.sreg("tid.x")
    }
    /// The block's index in the grid.
    fn block_id(&self) -> IntValue<'ctx> {
        self.sreg("ctaid.x")
    }
    /// The thread's index in the grid.
    fn gid(&self) -> IntValue<'ctx> {
        self.add(self.mul(self.block_id(), self.sreg("ntid.x")), self.tid())
    }
    /// The thread's place in its warp.
    fn lane(&self) -> IntValue<'ctx> {
        self.and(self.tid(), self.c(31))
    }
    /// The sum of `v` over the 32 threads of the warp, given to all of them.
    fn warp_sum(&self, v: FloatValue<'ctx>) -> FloatValue<'ctx> {
        let (i32t, f) = (self.i32t(), self.f32t());
        let ty = f.fn_type(&[i32t.into(), f.into(), i32t.into(), i32t.into()], false);
        let shfl = self.intrinsic("llvm.nvvm.shfl.sync.bfly.f32", ty);
        let mut v = v;
        for s in [16, 8, 4, 2, 1] {
            let o = self.callf(
                shfl,
                &[self.c32(-1).into(), v.into(), self.c32(s).into(), self.c32(31).into()],
            );
            v = self.fadd(v, o);
        }
        v
    }
    /// The largest `v` over the 32 threads of the warp, given to all of them.
    fn warp_max(&self, v: FloatValue<'ctx>) -> FloatValue<'ctx> {
        let (i32t, f) = (self.i32t(), self.f32t());
        let ty = f.fn_type(&[i32t.into(), f.into(), i32t.into(), i32t.into()], false);
        let shfl = self.intrinsic("llvm.nvvm.shfl.sync.bfly.f32", ty);
        let mut v = v;
        for s in [16, 8, 4, 2, 1] {
            let o = self.callf(
                shfl,
                &[self.c32(-1).into(), v.into(), self.c32(s).into(), self.c32(31).into()],
            );
            v = self.fmax(v, o);
        }
        v
    }
    /// Purpose: This function says whether a candidate `(v, i)` beats the best
    /// so far `(bv, bi)`: a larger value, or an equal one at a lower index. An
    /// index below 0 is no candidate.
    fn better(
        &self,
        v: FloatValue<'ctx>,
        i: IntValue<'ctx>,
        bv: FloatValue<'ctx>,
        bi: IntValue<'ctx>,
    ) -> IntValue<'ctx> {
        let real = self.b.build_int_compare(IntPredicate::SGE, i, self.c32(0), "").unwrap();
        let none = self.b.build_int_compare(IntPredicate::SLT, bi, self.c32(0), "").unwrap();
        let larger = self.fcmp(FloatPredicate::OGT, v, bv);
        let equal = self.fcmp(FloatPredicate::OEQ, v, bv);
        let lower = self.b.build_int_compare(IntPredicate::SLT, i, bi, "").unwrap();
        let wins = self.lor(larger, self.land(equal, lower));
        self.land(real, self.lor(none, wins))
    }
    /// Purpose: This function gives the warp's best `(v, i)`, by [`K::better`],
    /// to every thread of the warp.
    fn warp_argmax(
        &self,
        v: FloatValue<'ctx>,
        i: IntValue<'ctx>,
    ) -> (FloatValue<'ctx>, IntValue<'ctx>) {
        let (i32t, f) = (self.i32t(), self.f32t());
        let fty = f.fn_type(&[i32t.into(), f.into(), i32t.into(), i32t.into()], false);
        let ity = i32t.fn_type(&[i32t.into(), i32t.into(), i32t.into(), i32t.into()], false);
        let shfl_f = self.intrinsic("llvm.nvvm.shfl.sync.bfly.f32", fty);
        let shfl_i = self.intrinsic("llvm.nvvm.shfl.sync.bfly.i32", ity);
        let (mut v, mut i) = (v, i);
        for s in [16, 8, 4, 2, 1] {
            let args = |x: BasicMetadataValueEnum<'ctx>| {
                [self.c32(-1).into(), x, self.c32(s).into(), self.c32(31).into()]
            };
            let ov = self.callf(shfl_f, &args(v.into()));
            let oi = self.call(shfl_i, &args(i.into())).expect("a lane's index").into_int_value();
            let take = self.better(ov, oi, v, i);
            v = self.b.build_select(take, ov, v, "").unwrap().into_float_value();
            i = self.sel_i(take, oi, i);
        }
        (v, i)
    }
    /// A mask of the warp's threads for which `p` holds, bit `lane` for each,
    /// given to all of them. Every thread of the warp must reach it.
    fn ballot(&self, p: IntValue<'ctx>) -> IntValue<'ctx> {
        let i32t = self.i32t();
        let ty = i32t.fn_type(&[i32t.into(), self.ctx.bool_type().into()], false);
        let f = self.intrinsic("llvm.nvvm.vote.ballot.sync", ty);
        self.call(f, &[self.c32(-1).into(), p.into()]).expect("a mask").into_int_value()
    }
    /// How many bits of an i32 are set.
    fn popc(&self, v: IntValue<'ctx>) -> IntValue<'ctx> {
        let i32t = self.i32t();
        let f = self.intrinsic("llvm.ctpop.i32", i32t.fn_type(&[i32t.into()], false));
        self.call(f, &[v.into()]).expect("a count").into_int_value()
    }
    /// A mask of the warp's threads before this one.
    fn lanemask_lt(&self) -> IntValue<'ctx> {
        self.narrow(self.sreg("lanemask.lt"))
    }
    /// Waits until every thread of the block is here, and their writes to
    /// shared memory are seen.
    fn barrier(&self) {
        let fun = self.intrinsic("llvm.nvvm.barrier0", self.ctx.void_type().fn_type(&[], false));
        self.call(fun, &[]);
    }

    // ── locals and control flow ─────────────────────────────────────────

    fn var(&self, init: BasicValueEnum<'ctx>) -> PointerValue<'ctx> {
        let p = self.allocas.build_alloca(init.get_type(), "").unwrap();
        self.b.build_store(p, init).unwrap();
        p
    }
    fn var_f(&self, init: f64) -> PointerValue<'ctx> {
        self.var(self.cf(init).into())
    }
    fn get_f(&self, v: PointerValue<'ctx>) -> FloatValue<'ctx> {
        self.b.build_load(self.f32t(), v, "").unwrap().into_float_value()
    }
    fn get_i(&self, v: PointerValue<'ctx>) -> IntValue<'ctx> {
        self.b.build_load(self.i64t(), v, "").unwrap().into_int_value()
    }
    fn get_i32(&self, v: PointerValue<'ctx>) -> IntValue<'ctx> {
        self.b.build_load(self.i32t(), v, "").unwrap().into_int_value()
    }
    fn set(&self, v: PointerValue<'ctx>, x: impl BasicValue<'ctx>) {
        self.b.build_store(v, x).unwrap();
    }

    /// Returns from the function, carrying on in a block nothing reaches.
    fn ret(&self) {
        self.b.build_return(None).unwrap();
        let dead = self.ctx.append_basic_block(self.func, "dead");
        self.b.position_at_end(dead);
    }
    fn ret_v(&self, v: impl BasicValue<'ctx>) {
        self.b.build_return(Some(&v)).unwrap();
        let dead = self.ctx.append_basic_block(self.func, "dead");
        self.b.position_at_end(dead);
    }

    fn if_(&self, c: IntValue<'ctx>, then: impl FnOnce(&Self)) {
        let t = self.ctx.append_basic_block(self.func, "then");
        let end = self.ctx.append_basic_block(self.func, "end");
        self.b.build_conditional_branch(c, t, end).unwrap();
        self.b.position_at_end(t);
        then(self);
        if self.no_terminator() {
            self.b.build_unconditional_branch(end).unwrap();
        }
        self.b.position_at_end(end);
    }

    fn if_else(&self, c: IntValue<'ctx>, then: impl FnOnce(&Self), els: impl FnOnce(&Self)) {
        let t = self.ctx.append_basic_block(self.func, "then");
        let e = self.ctx.append_basic_block(self.func, "else");
        let end = self.ctx.append_basic_block(self.func, "end");
        self.b.build_conditional_branch(c, t, e).unwrap();
        self.b.position_at_end(t);
        then(self);
        if self.no_terminator() {
            self.b.build_unconditional_branch(end).unwrap();
        }
        self.b.position_at_end(e);
        els(self);
        if self.no_terminator() {
            self.b.build_unconditional_branch(end).unwrap();
        }
        self.b.position_at_end(end);
    }

    /// `for (i = lo; i < hi; i += step) body(i)`, over i64.
    fn for_(
        &self,
        lo: IntValue<'ctx>,
        hi: IntValue<'ctx>,
        step: IntValue<'ctx>,
        body: impl FnOnce(&Self, IntValue<'ctx>),
    ) {
        let v = self.var(lo.into());
        let cond = self.ctx.append_basic_block(self.func, "loop");
        let inner = self.ctx.append_basic_block(self.func, "body");
        let end = self.ctx.append_basic_block(self.func, "done");
        self.b.build_unconditional_branch(cond).unwrap();
        self.b.position_at_end(cond);
        let i = self.get_i(v);
        self.b.build_conditional_branch(self.lt(i, hi), inner, end).unwrap();
        self.b.position_at_end(inner);
        body(self, i);
        if self.no_terminator() {
            self.set(v, self.add(i, step));
            self.b.build_unconditional_branch(cond).unwrap();
        }
        self.b.position_at_end(end);
    }

    // ── memory ──────────────────────────────────────────────────────────

    /// `base + off` bytes, in the same address space.
    fn at(&self, base: PointerValue<'ctx>, off: IntValue<'ctx>) -> PointerValue<'ctx> {
        // SAFETY of the IR, not of Rust: a byte offset inside the tensor.
        unsafe { self.b.build_in_bounds_gep(self.i8t(), base, &[off], "").unwrap() }
    }
    fn load(
        &self,
        ty: impl BasicType<'ctx>,
        p: PointerValue<'ctx>,
        align: u32,
    ) -> BasicValueEnum<'ctx> {
        let v = self.b.build_load(ty, p, "").unwrap();
        v.as_instruction_value().unwrap().set_alignment(align).unwrap();
        v
    }
    /// The unsigned byte at `base + off`, as an i32.
    fn u8(&self, base: PointerValue<'ctx>, off: IntValue<'ctx>) -> IntValue<'ctx> {
        let v = self.load(self.i8t(), self.at(base, off), 1).into_int_value();
        self.b.build_int_z_extend(v, self.i32t(), "").unwrap()
    }
    /// The signed byte at `base + off`, as an i32.
    fn s8(&self, base: PointerValue<'ctx>, off: IntValue<'ctx>) -> IntValue<'ctx> {
        let v = self.load(self.i8t(), self.at(base, off), 1).into_int_value();
        self.b.build_int_s_extend(v, self.i32t(), "").unwrap()
    }
    /// The f16 at `base + off`, as an f32.
    fn h(&self, base: PointerValue<'ctx>, off: IntValue<'ctx>) -> FloatValue<'ctx> {
        let v = self.load(self.ctx.f16_type(), self.at(base, off), 2).into_float_value();
        self.b.build_float_ext(v, self.f32t(), "").unwrap()
    }
    /// The bf16 at `base + off`, as an f32.
    fn bf(&self, base: PointerValue<'ctx>, off: IntValue<'ctx>) -> FloatValue<'ctx> {
        let v = self.load(self.ctx.i16_type(), self.at(base, off), 2).into_int_value();
        let w = self.b.build_int_z_extend(v, self.i32t(), "").unwrap();
        let w = self.shl(w, self.c32(16));
        self.b.build_bit_cast(w, self.f32t(), "").unwrap().into_float_value()
    }
    fn f(&self, base: PointerValue<'ctx>, off: IntValue<'ctx>) -> FloatValue<'ctx> {
        self.load(self.f32t(), self.at(base, off), 4).into_float_value()
    }
    /// Four f32s at `base + off`, which is 16-byte aligned, in one load.
    fn f4(&self, base: PointerValue<'ctx>, off: IntValue<'ctx>) -> [FloatValue<'ctx>; 4] {
        let v = self.load(self.f32t().vec_type(4), self.at(base, off), 16).into_vector_value();
        [0, 1, 2, 3]
            .map(|i| self.b.build_extract_element(v, self.c32(i), "").unwrap().into_float_value())
    }
    /// Purpose: This function gives the `n` bytes at `base`, 4, 8 or 16 of them
    /// aligned to as many, as i32s from 0 to 255, in one load.
    fn bytes_n(&self, base: PointerValue<'ctx>, n: u32) -> Vec<IntValue<'ctx>> {
        let words = n / 4;
        let v = self.load(self.i32t().vec_type(words), base, n).into_vector_value();
        let mut out = Vec::new();
        for w in 0..words {
            let word =
                self.b.build_extract_element(v, self.c32(w as i64), "").unwrap().into_int_value();
            for byte in 0..4 {
                out.push(self.and(self.lshr(word, self.c32(byte * 8)), self.c32(0xFF)));
            }
        }
        out
    }
    /// The 32 bytes at `base`, as i32s from 0 to 255, read with the widest
    /// loads `align` allows: two 16-byte loads, sixteen 2-byte ones, or bytes.
    fn bytes32(&self, base: PointerValue<'ctx>, align: u32) -> Vec<IntValue<'ctx>> {
        let ff = self.c32(0xFF);
        match align {
            16 => {
                let mut out = Vec::new();
                for half in 0..2 {
                    let v = self
                        .load(self.i32t().vec_type(4), self.at(base, self.c(half * 16)), 16)
                        .into_vector_value();
                    for w in 0..4 {
                        let word = self
                            .b
                            .build_extract_element(v, self.c32(w), "")
                            .unwrap()
                            .into_int_value();
                        for byte in 0..4 {
                            out.push(self.and(self.lshr(word, self.c32(byte * 8)), ff));
                        }
                    }
                }
                out
            }
            2 => {
                let mut out = Vec::new();
                for pair in 0..16 {
                    let v = self
                        .load(self.ctx.i16_type(), self.at(base, self.c(pair * 2)), 2)
                        .into_int_value();
                    let v = self.b.build_int_z_extend(v, self.i32t(), "").unwrap();
                    out.push(self.and(v, ff));
                    out.push(self.lshr(v, self.c32(8)));
                }
                out
            }
            _ => (0..32).map(|l| self.u8(base, self.c(l))).collect(),
        }
    }
    /// A small non-negative integer, below 2^23, as an f32, without the
    /// GPU's int-to-float conversion, which runs at a quarter of the rate of an
    /// add: the integer's bits become a float's mantissa under 2^23's exponent,
    /// and 2^23 is taken away again. `bias` is taken away too.
    fn small_f(&self, q: IntValue<'ctx>, bias: f64) -> FloatValue<'ctx> {
        let bits = self.or(q, self.c32(0x4B00_0000));
        let f = self.b.build_bit_cast(bits, self.f32t(), "").unwrap().into_float_value();
        self.fsub(f, self.cf(8_388_608.0 + bias))
    }
    fn st_f(&self, base: PointerValue<'ctx>, off: IntValue<'ctx>, v: FloatValue<'ctx>) {
        let s = self.b.build_store(self.at(base, off), v).unwrap();
        s.set_alignment(4).unwrap();
    }
    fn st_i32(&self, base: PointerValue<'ctx>, off: IntValue<'ctx>, v: IntValue<'ctx>) {
        let s = self.b.build_store(self.at(base, off), v).unwrap();
        s.set_alignment(4).unwrap();
    }
    fn ld_i32(&self, base: PointerValue<'ctx>, off: IntValue<'ctx>) -> IntValue<'ctx> {
        self.load(self.i32t(), self.at(base, off), 4).into_int_value()
    }

    // ── tensors ─────────────────────────────────────────────────────────

    /// Element `(i0, i1, i2, i3)` of tensor `slot` as an f32.
    fn load_t(&self, slot: usize, i: [IntValue<'ctx>; 4]) -> FloatValue<'ctx> {
        let f = self.m.get_function("load_elem").expect("defined first");
        let mut args: Vec<BasicMetadataValueEnum> =
            vec![self.tp(slot).into(), self.ty(slot).into()];
        args.extend((0..4).map(|d| BasicMetadataValueEnum::from(self.nb(slot, d))));
        args.extend(i.iter().map(|v| BasicMetadataValueEnum::from(*v)));
        args.push(self.ne(slot, 0).into());
        self.callf(f, &args)
    }
    fn fabs(&self, v: FloatValue<'ctx>) -> FloatValue<'ctx> {
        let f = self.intrinsic("llvm.fabs.f32", self.f32t().fn_type(&[self.f32t().into()], false));
        self.callf(f, &[v.into()])
    }
    fn fmin(&self, a: FloatValue<'ctx>, b: FloatValue<'ctx>) -> FloatValue<'ctx> {
        let t = self.f32t();
        let f = self.intrinsic("llvm.minnum.f32", t.fn_type(&[t.into(), t.into()], false));
        self.callf(f, &[a.into(), b.into()])
    }
    /// The nearest integer to `v`, halves away from zero, as C's `roundf`.
    fn round_to_int(&self, v: FloatValue<'ctx>) -> IntValue<'ctx> {
        let t = self.f32t();
        let f = self.intrinsic("llvm.round.f32", t.fn_type(&[t.into()], false));
        let r = self.callf(f, &[v.into()]);
        self.b.build_float_to_signed_int(r, self.i32t(), "").unwrap()
    }
    /// Writes `v` as an f16 at `p`, which is 2-byte aligned.
    fn store_half(&self, p: PointerValue<'ctx>, v: FloatValue<'ctx>) {
        let h = self.b.build_float_trunc(v, self.ctx.f16_type(), "").unwrap();
        self.b.build_store(p, h).unwrap().set_alignment(2).unwrap();
    }
    fn ne_i(&self, a: IntValue<'ctx>, b: IntValue<'ctx>) -> IntValue<'ctx> {
        self.b.build_int_compare(IntPredicate::NE, a, b, "").unwrap()
    }
    /// Purpose: This function finds cell `cell` of a KV cache tensor that may
    /// spill: row `cell` from `head` while `cell < split`, or no split is
    /// given (0), else row `cell - split` from `spill_head`, its cells in host
    /// memory, which ints 1 to 4 of the op carry.
    fn cell_at(
        &self,
        head: PointerValue<'ctx>,
        spill_head: PointerValue<'ctx>,
        split: IntValue<'ctx>,
        cell: IntValue<'ctx>,
        nb1: IntValue<'ctx>,
    ) -> PointerValue<'ctx> {
        let past = self.land(self.lt(self.c(0), split), self.ge(cell, split));
        let at = self.at(head, self.mul(cell, nb1));
        let over = self.at(spill_head, self.mul(self.sub(cell, split), nb1));
        self.b.build_select(past, over, at, "").unwrap().into_pointer_value()
    }
    /// Purpose: This function turns a sequence's cell into the cache's: an
    /// attention op whose int 3 is a page table and whose int 4 is the log2
    /// of a page's cells finds query token `t`'s cell `cell` at `row[cell >>
    /// shift] << shift | cell & (page - 1)`, where `row` is word `table[t]`
    /// of the table, all i32s. The table starts with two words a token, where
    /// its sequence's pages start and how many cells it holds (see
    /// [`K::own_cells`]), so each token of a batch step reads its own
    /// sequence. With no table, int 3 0, the cell is the cache's own. See
    /// design/dovata-paged-kv.md and design/dovata-batching.md.
    fn paged(&self, cell: IntValue<'ctx>, t: IntValue<'ctx>) -> IntValue<'ctx> {
        let (table, shift) = (self.iparam(3), self.iparam(4));
        let out = self.var(cell.into());
        self.if_(self.ne_i(table, self.c(0)), |k| {
            let tp =
                k.b.build_int_to_ptr(table, k.ctx.ptr_type(AddressSpace::from(GLOBAL)), "")
                    .unwrap();
            let word = |k: &K<'_, 'ctx>, i: IntValue<'ctx>| {
                let v = k.load(k.i32t(), k.at(tp, k.mul(i, k.c(4))), 4).into_int_value();
                k.b.build_int_z_extend(v, k.i64t(), "").unwrap()
            };
            let row = word(k, t);
            let pg = word(k, k.add(row, k.lshr(cell, shift)));
            let low = k.and(cell, k.sub(k.shl(k.c(1), shift), k.c(1)));
            k.set(out, k.or(k.shl(pg, shift), low));
        });
        self.get_i(out)
    }
    /// Purpose: This function gives the cells query token `t`'s sequence
    /// holds, at most `cells`: word `n + t` of the page table, where `n` is
    /// the step's tokens; `cells` itself with no table.
    fn own_cells(&self, t: IntValue<'ctx>, cells: IntValue<'ctx>) -> IntValue<'ctx> {
        let table = self.iparam(3);
        let out = self.var(cells.into());
        self.if_(self.ne_i(table, self.c(0)), |k| {
            let tp =
                k.b.build_int_to_ptr(table, k.ctx.ptr_type(AddressSpace::from(GLOBAL)), "")
                    .unwrap();
            let at = k.mul(k.add(k.ne(0, 1), t), k.c(4));
            let v = k.load(k.i32t(), k.at(tp, at), 4).into_int_value();
            let v = k.b.build_int_z_extend(v, k.i64t(), "").unwrap();
            k.set(out, k.min(cells, v));
        });
        self.get_i(out)
    }
    /// Purpose: This function gives how many of its sequence's cells token `t`
    /// of an attention op sees: those up to its own position, which the op's
    /// fourth source holds, an i32 a token.
    fn seen(&self, t: IntValue<'ctx>) -> IntValue<'ctx> {
        let pos = self.ld_i32(self.tp(3), self.mul(t, self.c(4)));
        self.add(self.wide(pos), self.c(1))
    }
    /// Purpose: This function gives int `i` of the op, a device address, as a
    /// pointer, offset by `off` bytes.
    fn iptr(&self, i: usize, off: IntValue<'ctx>) -> PointerValue<'ctx> {
        let p = self
            .b
            .build_int_to_ptr(self.iparam(i), self.ctx.ptr_type(AddressSpace::from(GLOBAL)), "")
            .unwrap();
        self.at(p, off)
    }
    /// Writes element `(i0, i1, i2, i3)` of a tensor laid out as the
    /// destination is, from `base`.
    fn store_at(&self, base: PointerValue<'ctx>, i: [IntValue<'ctx>; 4], v: FloatValue<'ctx>) {
        let f = self.m.get_function("store_elem").expect("defined first");
        let mut args: Vec<BasicMetadataValueEnum> = vec![base.into(), self.ty(4).into()];
        args.extend((0..4).map(|d| BasicMetadataValueEnum::from(self.nb(4, d))));
        args.extend(i.iter().map(|v| BasicMetadataValueEnum::from(*v)));
        args.push(v.into());
        self.call(f, &args);
    }
    /// Purpose: This function finds row `r` of expert `e` of src0, an expert tensor: at
    /// `e * nb2` from src0's start, or, when dovata split its experts between VRAM and
    /// host memory, from the expert's own address in the op's table of them, int 1, by
    /// expert id. One in host memory is read over PCIe.
    fn expert_row(&self, r: IntValue<'ctx>, e: IntValue<'ctx>) -> PointerValue<'ctx> {
        let row = self.mul(r, self.nb(0, 1));
        let packed = self.add(
            self.b.build_ptr_to_int(self.tp(0), self.i64t(), "").unwrap(),
            self.mul(e, self.nb(0, 2)),
        );
        let table = self.iparam(1);
        let base = self.var(packed.into());
        self.if_(self.ne_i(table, self.c(0)), |k| {
            let at = k.iptr(1, k.mul(e, k.c(8)));
            k.set(base, k.load(k.i64t(), at, 8));
        });
        let p = self
            .b
            .build_int_to_ptr(self.get_i(base), self.ctx.ptr_type(AddressSpace::from(GLOBAL)), "")
            .unwrap();
        self.at(p, row)
    }
    /// Purpose: This function adds `n` picks of expert `e` to the layer's row
    /// of pick counts, int 0 of the op, when the op counts them (int 0 not 0),
    /// as each layer's first `mul_mat_id` does on NVIDIA.
    fn count_picks(&self, e: IntValue<'ctx>, n: IntValue<'ctx>) {
        self.if_(self.ne_i(self.iparam(0), self.c(0)), |k| {
            let at = k.iptr(0, k.mul(e, k.c(4)));
            k.b.build_atomicrmw(
                inkwell::AtomicRMWBinOp::Add,
                at,
                k.narrow(n),
                inkwell::AtomicOrdering::Monotonic,
            )
            .unwrap();
        });
    }
    /// Where expert `e`'s list of picks starts, as [`k_expert_picks`] lays the
    /// lists out at int 4.
    fn picks_of(&self, e: IntValue<'ctx>) -> PointerValue<'ctx> {
        let words = self.add(self.ne(2, 1), self.c(1));
        self.iptr(4, self.mul(self.mul(e, words), self.c(4)))
    }
    /// Writes element `(i0, i1, i2, i3)` of the destination.
    fn store_t(&self, i: [IntValue<'ctx>; 4], v: FloatValue<'ctx>) {
        self.store_slot(4, i, v);
    }
    /// Writes element `(i0, i1, i2, i3)` of tensor `slot`, a source the op
    /// writes as well, as a fused norm does the sum it adds.
    fn store_slot(&self, slot: usize, i: [IntValue<'ctx>; 4], v: FloatValue<'ctx>) {
        let f = self.m.get_function("store_elem").expect("defined first");
        let mut args: Vec<BasicMetadataValueEnum> =
            vec![self.tp(slot).into(), self.ty(slot).into()];
        args.extend((0..4).map(|d| BasicMetadataValueEnum::from(self.nb(slot, d))));
        args.extend(i.iter().map(|v| BasicMetadataValueEnum::from(*v)));
        args.push(v.into());
        self.call(f, &args);
    }
    /// Whether tensor `slot` holds f32s with nothing between them in a row.
    fn packed_f32(&self, slot: usize) -> IntValue<'ctx> {
        let f32s = self.eq(self.ty(slot), self.c(T_F32));
        self.land(f32s, self.eq(self.nb(slot, 0), self.c(4)))
    }
    /// The integer index at `(i0, i1)` of tensor `slot`, i32 or i64.
    fn index_t(&self, slot: usize, i0: IntValue<'ctx>, i1: IntValue<'ctx>) -> IntValue<'ctx> {
        let off = self.add(self.mul(i0, self.nb(slot, 0)), self.mul(i1, self.nb(slot, 1)));
        let p = self.at(self.tp(slot), off);
        let out = self.var(self.c(0).into());
        self.if_else(
            self.eq(self.ty(slot), self.c(T_I64)),
            |k| k.set(out, k.load(k.i64t(), p, 8)),
            |k| {
                let v = k.load(k.i32t(), p, 4).into_int_value();
                k.set(out, k.wide(v));
            },
        );
        self.get_i(out)
    }
    /// A flat index split into four, by tensor `slot`'s shape.
    fn unflatten(&self, g: IntValue<'ctx>, slot: usize) -> [IntValue<'ctx>; 4] {
        let (n0, n1, n2) = (self.ne(slot, 0), self.ne(slot, 1), self.ne(slot, 2));
        let i0 = self.urem(g, n0);
        let g = self.udiv(g, n0);
        let i1 = self.urem(g, n1);
        let g = self.udiv(g, n1);
        [i0, i1, self.urem(g, n2), self.udiv(g, n2)]
    }
    /// Value `k` of an f32, f16 or bf16 row whose values are `nb0` apart.
    fn float_at(
        &self,
        row: PointerValue<'ctx>,
        nb0: IntValue<'ctx>,
        ty: IntValue<'ctx>,
        k: IntValue<'ctx>,
    ) -> FloatValue<'ctx> {
        let off = self.mul(k, nb0);
        let out = self.var_f(0.0);
        self.if_else(
            self.eq(ty, self.c(T_F16)),
            |s| s.set(out, s.h(row, off)),
            |s| {
                s.if_else(
                    s.eq(ty, s.c(T_BF16)),
                    |s| s.set(out, s.bf(row, off)),
                    |s| s.set(out, s.f(row, off)),
                )
            },
        );
        self.get_f(out)
    }
    /// Value `k` of a row of any type the kernels read, whose values, for f32,
    /// f16 and bf16, are `nb0` apart.
    fn elem_at(
        &self,
        row: PointerValue<'ctx>,
        nb0: IntValue<'ctx>,
        ty: IntValue<'ctx>,
        k: IntValue<'ctx>,
    ) -> FloatValue<'ctx> {
        let floats = self.lor(
            self.eq(ty, self.c(T_F32)),
            self.lor(self.eq(ty, self.c(T_F16)), self.eq(ty, self.c(T_BF16))),
        );
        let out = self.var_f(0.0);
        self.if_else(
            floats,
            |s| s.set(out, s.float_at(row, nb0, ty, k)),
            |s| {
                // The row's length, for a layout whose parts it places: src0's,
                // the only tensor such layouts are.
                let q = s.m.get_function("quant_at").expect("defined first");
                s.set(out, s.callf(q, &[row.into(), k.into(), ty.into(), s.ne(0, 0).into()]));
            },
        );
        self.get_f(out)
    }
    /// The row `(i1, i2, i3)` that row number `row` of the destination is, its
    /// rows counted in order.
    fn dst_row(&self, row: IntValue<'ctx>) -> [IntValue<'ctx>; 3] {
        let rows = self.ne(4, 1);
        let i1 = self.urem(row, rows);
        let rest = self.udiv(row, rows);
        [i1, self.urem(rest, self.ne(4, 2)), self.udiv(rest, self.ne(4, 2))]
    }
    /// The 6-bit scale and min of sub-block `is` of a q4_K or q5_K block whose
    /// scales start at `sc`.
    fn scale_min(
        &self,
        sc: PointerValue<'ctx>,
        is: IntValue<'ctx>,
    ) -> (IntValue<'ctx>, IntValue<'ctx>) {
        let is64 = self.wide(is);
        let at = |o: i64| self.u8(sc, self.add(is64, self.c(o)));
        // Every byte read lies inside the block's twelve scale bytes, or just
        // before them for the first four, whose value the select drops.
        let (a, b4, m4) = (at(0), at(4), at(-4));
        let lo = self.lt(is, self.c32(4));
        let s_lo = self.and(a, self.c32(63));
        let m_lo = self.and(b4, self.c32(63));
        let s_hi =
            self.or(self.and(b4, self.c32(0xF)), self.shl(self.lshr(m4, self.c32(6)), self.c32(4)));
        let m_hi =
            self.or(self.lshr(b4, self.c32(4)), self.shl(self.lshr(a, self.c32(6)), self.c32(4)));
        (self.sel_i(lo, s_lo, s_hi), self.sel_i(lo, m_lo, m_hi))
    }
}

// ── device functions ────────────────────────────────────────────────────────

/// Purpose: This function defines `quant_at(row, k, type) -> f32`: value `k`
/// of a block-quantized row.
fn quant_at<'ctx>(ctx: &'ctx Context, m: &Module<'ctx>) {
    let k = K::new(
        ctx,
        m,
        "quant_at",
        Some(ctx.f32_type().into()),
        &[
            ctx.ptr_type(AddressSpace::from(GLOBAL)).into(),
            ctx.i64_type().into(),
            ctx.i64_type().into(),
            ctx.i64_type().into(),
        ],
        false,
    );
    let (row, idx, ty, n) = (k.pp(0), k.pi(1), k.pi(2), k.pi(3));
    k.if_(k.eq(ty, k.c(T_Q4_K_R)), |k| {
        let c = k.div(idx, k.c(32));
        let l = k.rem(idx, k.c(32));
        let q = k.u8(row, k.add(k.mul(c, k.c(16)), k.rem(l, k.c(16))));
        let q = k.and(k.lshr(q, k.narrow(k.mul(k.div(l, k.c(16)), k.c(4)))), k.c32(0xF));
        let hdr = k.at(row, k.add(k.div(n, k.c(2)), k.mul(k.div(idx, k.c(256)), k.c(16))));
        let (s, mn) = k.scale_min(k.at(hdr, k.c(4)), k.narrow(k.rem(c, k.c(8))));
        let v = k.fsub(
            k.fmul(k.fmul(k.h(hdr, k.c(0)), k.itof(s)), k.itof(q)),
            k.fmul(k.h(hdr, k.c(2)), k.itof(mn)),
        );
        k.ret_v(v);
    });
    k.if_(k.eq(ty, k.c(T_Q6_K_R)), |k| {
        let c = k.div(idx, k.c(32));
        let l = k.rem(idx, k.c(32));
        let lo = k.u8(row, k.add(k.mul(c, k.c(16)), k.rem(l, k.c(16))));
        let lo = k.and(k.lshr(lo, k.narrow(k.mul(k.div(l, k.c(16)), k.c(4)))), k.c32(0xF));
        let hi_at = k.add(k.add(k.div(n, k.c(2)), k.mul(c, k.c(8))), k.rem(l, k.c(8)));
        let hi =
            k.and(k.lshr(k.u8(row, hi_at), k.narrow(k.mul(k.div(l, k.c(8)), k.c(2)))), k.c32(3));
        let sc_at =
            k.add(k.add(k.div(k.mul(n, k.c(3)), k.c(4)), k.mul(c, k.c(2))), k.div(l, k.c(16)));
        let sc = k.s8(row, sc_at);
        let d =
            k.h(row, k.add(k.div(k.mul(n, k.c(13)), k.c(16)), k.mul(k.div(idx, k.c(256)), k.c(2))));
        let q = k.or(lo, k.shl(hi, k.c32(4)));
        k.ret_v(k.fmul(k.fmul(d, k.itof(sc)), k.itof(k.sub(q, k.c32(32)))));
    });
    k.if_(k.eq(ty, k.c(T_Q8_0)), |k| {
        let b = k.at(row, k.mul(k.div(idx, k.c(32)), k.c(34)));
        let q = k.s8(b, k.add(k.c(2), k.rem(idx, k.c(32))));
        k.ret_v(k.fmul(k.h(b, k.c(0)), k.itof(q)));
    });
    k.if_(k.eq(ty, k.c(T_Q4_0)), |k| {
        let b = k.at(row, k.mul(k.div(idx, k.c(32)), k.c(18)));
        let j = k.rem(idx, k.c(32));
        let q = k.u8(b, k.add(k.c(2), k.rem(j, k.c(16))));
        let v = k.sel_i(k.lt(j, k.c(16)), k.and(q, k.c32(0xF)), k.lshr(q, k.c32(4)));
        k.ret_v(k.fmul(k.h(b, k.c(0)), k.itof(k.sub(v, k.c32(8)))));
    });
    k.if_(k.eq(ty, k.c(T_Q4_1)), |k| {
        // The factor, the least value, then the nibbles.
        let b = k.at(row, k.mul(k.div(idx, k.c(32)), k.c(20)));
        let j = k.rem(idx, k.c(32));
        let q = k.u8(b, k.add(k.c(4), k.rem(j, k.c(16))));
        let v = k.sel_i(k.lt(j, k.c(16)), k.and(q, k.c32(0xF)), k.lshr(q, k.c32(4)));
        k.ret_v(k.fadd(k.fmul(k.h(b, k.c(0)), k.itof(v)), k.h(b, k.c(2))));
    });
    k.if_(k.eq(ty, k.c(T_Q5_0)), |k| {
        // The factor, a fifth bit for each value, then the low nibbles.
        let b = k.at(row, k.mul(k.div(idx, k.c(32)), k.c(22)));
        let j = k.rem(idx, k.c(32));
        let q = k.u8(b, k.add(k.c(6), k.rem(j, k.c(16))));
        let lo = k.sel_i(k.lt(j, k.c(16)), k.and(q, k.c32(0xF)), k.lshr(q, k.c32(4)));
        let bits = k.u8(b, k.add(k.c(2), k.div(j, k.c(8))));
        let hi = k.and(k.lshr(bits, k.narrow(k.rem(j, k.c(8)))), k.c32(1));
        let v = k.or(lo, k.shl(hi, k.c32(4)));
        k.ret_v(k.fmul(k.h(b, k.c(0)), k.itof(k.sub(v, k.c32(16)))));
    });
    let blk = k.div(idx, k.c(256));
    let j = k.narrow(k.rem(idx, k.c(256)));
    k.if_(k.lor(k.eq(ty, k.c(T_Q4_K)), k.eq(ty, k.c(T_Q5_K))), |k| {
        let q4 = k.eq(ty, k.c(T_Q4_K));
        let size = k.sel_i(q4, k.c(144), k.c(176));
        let b = k.at(row, k.mul(blk, size));
        let d = k.h(b, k.c(0));
        let dmin = k.h(b, k.c(2));
        let group = k.b.build_int_signed_div(j, k.c32(64), "").unwrap();
        let sub =
            k.b.build_int_signed_div(
                k.b.build_int_signed_rem(j, k.c32(64), "").unwrap(),
                k.c32(32),
                "",
            )
            .unwrap();
        let is = k.add(k.mul(group, k.c32(2)), sub);
        let (s, mn) = k.scale_min(k.at(b, k.c(4)), is);
        let l = k.b.build_int_signed_rem(j, k.c32(32), "").unwrap();
        let shift = k.mul(sub, k.c32(4));
        let q = k.var(k.c32(0).into());
        k.if_else(
            q4,
            |k| {
                let byte = k.u8(b, k.wide(k.add(k.c32(16), k.add(k.mul(group, k.c32(32)), l))));
                k.set(q, k.and(k.lshr(byte, shift), k.c32(0xF)));
            },
            |k| {
                let byte = k.u8(b, k.wide(k.add(k.c32(48), k.add(k.mul(group, k.c32(32)), l))));
                let low = k.and(k.lshr(byte, shift), k.c32(0xF));
                let hb = k.u8(b, k.wide(k.add(k.c32(16), l)));
                let bit = k.and(k.lshr(hb, is), k.c32(1));
                k.set(q, k.add(low, k.shl(bit, k.c32(4))));
            },
        );
        let q = k.b.build_load(k.i32t(), q, "").unwrap().into_int_value();
        let v = k.fsub(k.fmul(k.fmul(d, k.itof(s)), k.itof(q)), k.fmul(dmin, k.itof(mn)));
        k.ret_v(v);
    });
    k.if_(k.eq(ty, k.c(T_Q6_K)), |k| {
        let b = k.at(row, k.mul(blk, k.c(210)));
        let d = k.h(b, k.c(208));
        let half_n = k.b.build_int_signed_div(j, k.c32(128), "").unwrap();
        let r = k.b.build_int_signed_rem(j, k.c32(128), "").unwrap();
        let quarter = k.b.build_int_signed_div(r, k.c32(32), "").unwrap();
        let l = k.b.build_int_signed_rem(r, k.c32(32), "").unwrap();
        let ql = k.at(b, k.wide(k.mul(half_n, k.c32(64))));
        let qh = k.at(b, k.wide(k.add(k.c32(128), k.mul(half_n, k.c32(32)))));
        let odd = k.and(quarter, k.c32(1));
        let lo_byte = k.u8(ql, k.wide(k.add(l, k.mul(odd, k.c32(32)))));
        let lo_shift = k.mul(k.lshr(quarter, k.c32(1)), k.c32(4));
        let lo = k.and(k.lshr(lo_byte, lo_shift), k.c32(0xF));
        let hi = k.and(k.lshr(k.u8(qh, k.wide(l)), k.mul(quarter, k.c32(2))), k.c32(3));
        let q = k.or(lo, k.shl(hi, k.c32(4)));
        let s_base =
            k.add(k.mul(half_n, k.c32(8)), k.b.build_int_signed_div(l, k.c32(16), "").unwrap());
        let sc = k.s8(b, k.wide(k.add(k.c32(192), k.add(s_base, k.mul(quarter, k.c32(2))))));
        k.ret_v(k.fmul(k.fmul(d, k.itof(sc)), k.itof(k.sub(q, k.c32(32)))));
    });
    k.ret_v(k.cf(0.0));
    k.finish();
}

/// Purpose: This function defines `load_elem(base, type, nb0..nb3, i0..i3) ->
/// f32`: one element of a tensor of any type the kernels read.
fn load_elem<'ctx>(ctx: &'ctx Context, m: &Module<'ctx>) {
    let i64t: BasicMetadataTypeEnum = ctx.i64_type().into();
    let mut ps: Vec<BasicMetadataTypeEnum> = vec![ctx.ptr_type(AddressSpace::from(GLOBAL)).into()];
    ps.extend(std::iter::repeat_n(i64t, 10));
    let k = K::new(ctx, m, "load_elem", Some(ctx.f32_type().into()), &ps, false);
    let (base, ty) = (k.pp(0), k.pi(1));
    let nb: Vec<IntValue> = (2..6).map(|i| k.pi(i)).collect();
    let i: Vec<IntValue> = (6..10).map(|n| k.pi(n)).collect();
    let row_off = k.add(k.mul(i[1], nb[1]), k.add(k.mul(i[2], nb[2]), k.mul(i[3], nb[3])));
    let row = k.at(base, row_off);
    let off = k.mul(i[0], nb[0]);
    k.if_(k.eq(ty, k.c(T_F32)), |k| k.ret_v(k.f(row, off)));
    k.if_(k.eq(ty, k.c(T_F16)), |k| k.ret_v(k.h(row, off)));
    k.if_(k.eq(ty, k.c(T_BF16)), |k| k.ret_v(k.bf(row, off)));
    k.if_(k.eq(ty, k.c(T_I32)), |k| {
        let v = k.load(k.i32t(), k.at(row, off), 4).into_int_value();
        k.ret_v(k.itof(v));
    });
    let q = m.get_function("quant_at").expect("defined first");
    let v = k.callf(q, &[row.into(), i[0].into(), ty.into(), k.pi(10).into()]);
    k.ret_v(v);
    k.finish();
}

/// Purpose: This function defines `store_elem(base, type, nb0..nb3, i0..i3,
/// v)`: writes one float into an f32, f16 or bf16 tensor.
fn store_elem<'ctx>(ctx: &'ctx Context, m: &Module<'ctx>) {
    let i64t: BasicMetadataTypeEnum = ctx.i64_type().into();
    let mut ps: Vec<BasicMetadataTypeEnum> = vec![ctx.ptr_type(AddressSpace::from(GLOBAL)).into()];
    ps.extend(std::iter::repeat_n(i64t, 9));
    ps.push(ctx.f32_type().into());
    let k = K::new(ctx, m, "store_elem", None, &ps, false);
    let (base, ty, v) = (k.pp(0), k.pi(1), k.pf(10));
    let mut off = k.c(0);
    for d in 0..4 {
        off = k.add(off, k.mul(k.pi(6 + d), k.pi(2 + d)));
    }
    let p = k.at(base, off);
    k.if_else(
        k.eq(ty, k.c(T_F16)),
        |k| {
            let h = k.b.build_float_trunc(v, k.ctx.f16_type(), "").unwrap();
            k.b.build_store(p, h).unwrap().set_alignment(2).unwrap();
        },
        |k| {
            k.if_else(
                k.eq(ty, k.c(T_BF16)),
                |k| {
                    let bits = k.b.build_bit_cast(v, k.i32t(), "").unwrap().into_int_value();
                    let top =
                        k.b.build_int_truncate(k.lshr(bits, k.c32(16)), k.ctx.i16_type(), "")
                            .unwrap();
                    k.b.build_store(p, top).unwrap().set_alignment(2).unwrap();
                },
                |k| k.b.build_store(p, v).unwrap().set_alignment(4).map(|_| ()).unwrap(),
            )
        },
    );
    k.finish();
}

/// Purpose: This function defines the device functions every module needs
/// once, before the kernels that call them.
fn device_fns<'ctx>(ctx: &'ctx Context, m: &Module<'ctx>) {
    if m.get_function("quant_at").is_none() {
        quant_at(ctx, m);
        // One copy, called: it decodes every block type, and pasted into each
        // read of one value it was most of the kernels' code, which the driver
        // compiles the first time a program runs.
        let kind = Attribute::get_named_enum_kind_id("noinline");
        let decode = m.get_function("quant_at").expect("just defined");
        decode.add_attribute(AttributeLoc::Function, ctx.create_enum_attribute(kind, 0));
        load_elem(ctx, m);
        store_elem(ctx, m);
    }
}

// ── 32 values at a time ─────────────────────────────────────────────────────
//
// A weight row's blocks sit back to back from the row's first byte. A q4_K or
// q5_K block is 144 or 176 bytes, and its quants 16-aligned within it, so in a
// row that starts on 16 bytes they load 16 bytes at a time. q8_0, q4_0 and q6_K
// blocks are an even number of bytes, not a multiple of 16, so every other q6_K
// row starts 8 bytes off 16, and their quants load two bytes at a time from a
// row that starts on 2. `K::row_ok` checks, and the kernels read a row that
// fails one value at a time.

/// The weight types whose blocks `decode32` and `dot32` read.
const QUANTS: [i64; 9] =
    [T_Q8_0, T_Q4_0, T_Q4_1, T_Q5_0, T_Q4_K, T_Q5_K, T_Q6_K, T_Q4_K_R, T_Q6_K_R];

/// A weight's quant as its decoder reads it: an integer from 0 to 255 and the
/// bias its value is lowered by, the value being `q - bias`.
type Q<'ctx> = (IntValue<'ctx>, f64);

impl<'ctx> K<'_, 'ctx> {
    /// Purpose: This function reads 32 values of an f32, f16 or bf16 row,
    /// checking its type and layout once for all 32.
    ///
    /// Inputs:
    /// - `x`: the row's first byte.
    /// - `xnb`: the stride between its values, in bytes.
    /// - `xt`: its element type.
    /// - `k0`: the first of the 32 values.
    /// - `len`: how many of the 32 the row has; the rest read as zero.
    ///
    /// Outputs: the 32 values.
    fn load32(
        &self,
        x: PointerValue<'ctx>,
        xnb: IntValue<'ctx>,
        xt: IntValue<'ctx>,
        k0: IntValue<'ctx>,
        len: IntValue<'ctx>,
    ) -> Vec<FloatValue<'ctx>> {
        let vars: Vec<PointerValue> = (0..32).map(|_| self.var_f(0.0)).collect();
        let row = self.at(x, self.mul(k0, xnb));
        let packed = self.land(self.eq(xt, self.c(T_F32)), self.eq(xnb, self.c(4)));
        let fast = self.land(self.land(self.eq(len, self.c(32)), packed), self.aligned16(row));
        self.if_else(
            fast,
            |k| {
                for q in 0..8usize {
                    let v = k.f4(row, k.c(q as i64 * 16));
                    for (i, x) in v.iter().enumerate() {
                        k.set(vars[q * 4 + i], *x);
                    }
                }
            },
            |k| {
                for (l, v) in vars.iter().enumerate() {
                    k.if_(k.lt(k.c(l as i64), len), |k| {
                        k.set(*v, k.float_at(x, xnb, xt, k.add(k0, k.c(l as i64))));
                    });
                }
            },
        );
        vars.iter().map(|v| self.get_f(*v)).collect()
    }

    /// Purpose: This function decodes the 32 quants of a weight row's values
    /// `k0` to `k0 + 31` and gives each 32's scale, for every block type: the
    /// values are `scale[l / 16] * q[l] - low` for value `l`.
    ///
    /// Inputs:
    /// - `w`: the weight row's first byte, 16-byte aligned.
    /// - `wt`: one of [`QUANTS`].
    /// - `k0`: a multiple of 32.
    ///
    /// Outputs: the quants as floats, two scales, one for each 16 values, and
    /// the amount every value is lowered by.
    fn quants32(
        &self,
        w: PointerValue<'ctx>,
        wt: i64,
        k0: IntValue<'ctx>,
    ) -> (Vec<FloatValue<'ctx>>, [FloatValue<'ctx>; 2], FloatValue<'ctx>) {
        let (q, scale, low) = self.quants32_raw(w, wt, k0);
        (q.into_iter().map(|(v, bias)| self.small_f(v, bias)).collect(), scale, low)
    }
    /// Purpose: This function, as the float version but with each quant left
    /// an integer and the bias it is lowered by,  decodes the 32 quants of a weight row's values
    /// `k0` to `k0 + 31` and gives each 32's scale, for every block type: the
    /// values are `scale[l / 16] * q[l] - low` for value `l`.
    ///
    /// Inputs:
    /// - `w`: the weight row's first byte, 16-byte aligned.
    /// - `wt`: one of [`QUANTS`].
    /// - `k0`: a multiple of 32.
    ///
    /// Outputs: the quants as floats, two scales, one for each 16 values, and
    /// the amount every value is lowered by.
    fn quants32_raw(
        &self,
        w: PointerValue<'ctx>,
        wt: i64,
        k0: IntValue<'ctx>,
    ) -> (Vec<Q<'ctx>>, [FloatValue<'ctx>; 2], FloatValue<'ctx>) {
        let zero = self.cf(0.0);
        match wt {
            T_Q8_0 => {
                let b = self.at(w, self.mul(self.udiv(k0, self.c(32)), self.c(34)));
                let d = self.h(b, self.c(0));
                // Signed bytes: flipping the top bit adds 128.
                let q = self.bytes32(self.at(b, self.c(2)), 2);
                let q = q
                    .iter()
                    .map(|u| (self.b.build_xor(*u, self.c32(0x80), "").unwrap(), 128.0))
                    .collect();
                (q, [d, d], zero)
            }
            T_Q4_0 => {
                let b = self.at(w, self.mul(self.udiv(k0, self.c(32)), self.c(18)));
                let d = self.h(b, self.c(0));
                let bytes = self.bytes32(self.at(b, self.c(2)), 2);
                let mut q = Vec::new();
                for v in &bytes[..16] {
                    q.push((self.and(*v, self.c32(0xF)), 8.0));
                }
                for v in &bytes[..16] {
                    q.push((self.lshr(*v, self.c32(4)), 8.0));
                }
                (q, [d, d], zero)
            }
            T_Q4_1 => {
                let b = self.at(w, self.mul(self.udiv(k0, self.c(32)), self.c(20)));
                let d = self.h(b, self.c(0));
                let low = self.fsub(zero, self.h(b, self.c(2)));
                let halves: Vec<_> = (0..8)
                    .map(|i| {
                        let at = self.at(b, self.c(4 + 2 * i));
                        let v = self.load(self.ctx.i16_type(), at, 2).into_int_value();
                        self.b.build_int_z_extend(v, self.i32t(), "").unwrap()
                    })
                    .collect();
                let q = (0..32i64)
                    .map(|l| {
                        let j = l % 16;
                        let shift = (j % 2) * 8 + (l / 16) * 4;
                        let word = halves[(j / 2) as usize];
                        (self.and(self.lshr(word, self.c32(shift)), self.c32(0xF)), 0.0)
                    })
                    .collect();
                (q, [d, d], low)
            }
            T_Q5_0 => {
                let b = self.at(w, self.mul(self.udiv(k0, self.c(32)), self.c(22)));
                let d = self.h(b, self.c(0));
                // The bits and the nibbles, 20 bytes from the third on: the
                // reader of 32 would run past the block.
                let half = |at: i64| {
                    let v = self.load(self.ctx.i16_type(), self.at(b, self.c(at)), 2);
                    self.b.build_int_z_extend(v.into_int_value(), self.i32t(), "").unwrap()
                };
                let bits = self.or(half(2), self.shl(half(4), self.c32(16)));
                let halves: Vec<_> = (0..8).map(|i| half(6 + 2 * i)).collect();
                let q = (0..32i64)
                    .map(|l| {
                        let j = l % 16;
                        let shift = (j % 2) * 8 + (l / 16) * 4;
                        let word = halves[(j / 2) as usize];
                        let lo = self.and(self.lshr(word, self.c32(shift)), self.c32(0xF));
                        let hi = self.and(self.lshr(bits, self.c32(l)), self.c32(1));
                        (self.or(lo, self.shl(hi, self.c32(4))), 16.0)
                    })
                    .collect();
                (q, [d, d], zero)
            }
            T_Q4_K | T_Q5_K => {
                let size = if wt == T_Q4_K { 144 } else { 176 };
                let blk = self.udiv(k0, self.c(256));
                let is = self.narrow(self.udiv(self.urem(k0, self.c(256)), self.c(32)));
                let b = self.at(w, self.mul(blk, self.c(size)));
                let (s, mn) = self.scale_min(self.at(b, self.c(4)), is);
                // Each value is d * s * q - dmin * m.
                let scale = self.fmul(self.h(b, self.c(0)), self.itof(s));
                let low = self.fmul(self.h(b, self.c(2)), self.itof(mn));
                let group = self.wide(self.lshr(is, self.c32(1)));
                let shift = self.mul(self.and(is, self.c32(1)), self.c32(4));
                let qs_at = if wt == T_Q4_K { 16 } else { 48 };
                let qs = self
                    .bytes32(self.at(b, self.add(self.c(qs_at), self.mul(group, self.c(32)))), 16);
                let qh = if wt == T_Q5_K {
                    Some(self.bytes32(self.at(b, self.c(16)), 16))
                } else {
                    None
                };
                let q = (0..32)
                    .map(|l| {
                        let lo = self.and(self.lshr(qs[l], shift), self.c32(0xF));
                        let v = match &qh {
                            Some(h) => self.or(
                                lo,
                                self.shl(self.and(self.lshr(h[l], is), self.c32(1)), self.c32(4)),
                            ),
                            None => lo,
                        };
                        (v, 0.0)
                    })
                    .collect();
                (q, [scale, scale], low)
            }
            T_Q6_K => {
                let blk = self.udiv(k0, self.c(256));
                let is = self.narrow(self.udiv(self.urem(k0, self.c(256)), self.c(32)));
                let b = self.at(w, self.mul(blk, self.c(210)));
                let half_n = self.lshr(is, self.c32(2));
                let quarter = self.and(is, self.c32(3));
                let ql = self.at(
                    b,
                    self.wide(self.add(
                        self.mul(half_n, self.c32(64)),
                        self.mul(self.and(quarter, self.c32(1)), self.c32(32)),
                    )),
                );
                let qh =
                    self.at(b, self.wide(self.add(self.c32(128), self.mul(half_n, self.c32(32)))));
                let sc = self.wide(self.add(
                    self.c32(192),
                    self.add(self.mul(half_n, self.c32(8)), self.mul(quarter, self.c32(2))),
                ));
                let lo_shift = self.mul(self.lshr(quarter, self.c32(1)), self.c32(4));
                let hi_shift = self.mul(quarter, self.c32(2));
                let (ql, qh) = (self.bytes32(ql, 2), self.bytes32(qh, 2));
                let q = (0..32)
                    .map(|l| {
                        let lo = self.and(self.lshr(ql[l], lo_shift), self.c32(0xF));
                        let hi = self.and(self.lshr(qh[l], hi_shift), self.c32(3));
                        (self.or(lo, self.shl(hi, self.c32(4))), 32.0)
                    })
                    .collect();
                // The first 16 values have one scale and the last 16 the next.
                let d = self.h(b, self.c(208));
                let first = self.fmul(d, self.itof(self.s8(b, sc)));
                let second = self.fmul(d, self.itof(self.s8(b, self.add(sc, self.c(1)))));
                (q, [first, second], zero)
            }
            T_Q4_K_R => {
                // `dovata::repack`: the 32 values' 16 bytes of quants, and their
                // block's factors and scales after the row's quants.
                let n = self.ne(0, 0);
                let c = self.udiv(k0, self.c(32));
                let hdr = self.at(
                    w,
                    self.add(
                        self.udiv(n, self.c(2)),
                        self.mul(self.udiv(k0, self.c(256)), self.c(16)),
                    ),
                );
                let (q, scale, low) = self.q4kr32_raw(
                    self.at(w, self.mul(c, self.c(16))),
                    hdr,
                    self.urem(c, self.c(8)),
                );
                (q, [scale, scale], low)
            }
            T_Q6_K_R => {
                // `dovata::repack`: the 32 values' low nibbles, high bits and
                // scales each at a fixed place in their part of the row.
                let n = self.ne(0, 0);
                let c = self.udiv(k0, self.c(32));
                let hi_at = self.add(self.udiv(n, self.c(2)), self.mul(c, self.c(8)));
                let sc_at =
                    self.add(self.udiv(self.mul(n, self.c(3)), self.c(4)), self.mul(c, self.c(2)));
                let d_at = self.add(
                    self.udiv(self.mul(n, self.c(13)), self.c(16)),
                    self.mul(self.udiv(k0, self.c(256)), self.c(2)),
                );
                let (q, scales) = self.q6kr32_raw(
                    self.at(w, self.mul(c, self.c(16))),
                    self.at(w, hi_at),
                    self.at(w, sc_at),
                    self.at(w, d_at),
                );
                (q, scales, zero)
            }
            _ => unreachable!("not a block type"),
        }
    }

    /// Purpose: This function copies block `blk` of 256 values of the
    /// `tile_rows` rows of a repacked layout from `base`, the tile's first, into
    /// `tq`, every thread of the block taking 16-byte pieces in turn, so each
    /// part of the tile is read as whole runs: for q6_K_r 128 bytes of low
    /// nibbles a row, 64 of high bits, 16 of scales and 2 of the factor; for
    /// q4_K_r 128 of quants and 16 of factors and scales. Rows past `rows` are
    /// left as they are; no thread decodes them.
    #[allow(clippy::too_many_arguments)]
    fn stage_rows(
        &self,
        layout: i64,
        tq: PointerValue<'ctx>,
        base: PointerValue<'ctx>,
        rows: IntValue<'ctx>,
        r0: IntValue<'ctx>,
        blk: IntValue<'ctx>,
        tile_rows: i64,
        threads: i64,
    ) {
        let n = self.ne(0, 0);
        let tid = self.tid();
        let v4 = self.i32t().vec_type(4);
        // (bytes a row, where the part starts in a global row, where in a shared row)
        let parts = if layout == T_Q6_K_R {
            vec![
                (128i64, self.mul(blk, self.c(128)), 0i64),
                (64, self.add(self.udiv(n, self.c(2)), self.mul(blk, self.c(64))), 128),
                (
                    16,
                    self.add(
                        self.udiv(self.mul(n, self.c(3)), self.c(4)),
                        self.mul(blk, self.c(16)),
                    ),
                    192,
                ),
            ]
        } else {
            vec![
                (128i64, self.mul(blk, self.c(128)), 0i64),
                (16, self.add(self.udiv(n, self.c(2)), self.mul(blk, self.c(16))), 128),
            ]
        };
        for (bytes, at, to) in parts {
            let per_row = bytes / 16;
            let pieces = tile_rows * per_row;
            for it in 0..(pieces + threads - 1) / threads {
                let p = self.add(tid, self.c(it * threads));
                let row = self.udiv(p, self.c(per_row));
                let part = self.urem(p, self.c(per_row));
                let ok = self.land(self.lt(p, self.c(pieces)), self.lt(self.add(r0, row), rows));
                self.if_(ok, |k| {
                    let src =
                        k.at(base, k.add(k.add(k.mul(row, k.nb(0, 1)), at), k.mul(part, k.c(16))));
                    let v = k.load(v4, src, 16);
                    let dst = k.at(
                        tq,
                        k.add(k.mul(row, k.c(TC_Q_ROW)), k.add(k.c(to), k.mul(part, k.c(16)))),
                    );
                    k.b.build_store(dst, v).unwrap().set_alignment(16).unwrap();
                });
            }
        }
        if layout != T_Q6_K_R {
            return;
        }
        // q6_K_r's factor: 2 bytes a row.
        let row = tid;
        self.if_(
            self.land(self.lt(row, self.c(tile_rows)), self.lt(self.add(r0, row), rows)),
            |k| {
                let at = k.add(k.udiv(k.mul(n, k.c(13)), k.c(16)), k.mul(blk, k.c(2)));
                let v = k.load(k.ctx.i16_type(), k.at(base, k.add(k.mul(row, k.nb(0, 1)), at)), 2);
                let dst = k.at(tq, k.add(k.mul(row, k.c(TC_Q_ROW)), k.c(208)));
                k.b.build_store(dst, v).unwrap().set_alignment(2).unwrap();
            },
        );
    }

    /// Purpose: This function lists what one thread of a [`k_mul_mm_q8`] block
    /// copies into shared memory for each 256 values of K: its share of the
    /// tile's raw rows, as [`K::stage_rows`] lays them out, and of the columns'
    /// entries, a column each [`MMQ_X_ROW`] bytes, its three planes 128 bytes
    /// each. A thread's neighbors take the neighboring 16 bytes.
    ///
    /// Inputs:
    /// - `layout`: the rows' layout, one of [`STAGED`].
    /// - `tq`, `tx`: the shared rows and columns.
    /// - `r0`, `c0`: the tile's first row and column.
    fn tile_pieces(
        &self,
        layout: i64,
        (tq, tx): (PointerValue<'ctx>, PointerValue<'ctx>),
        (r0, c0): (IntValue<'ctx>, IntValue<'ctx>),
    ) -> Vec<Piece<'ctx>> {
        let mut out = Vec::new();
        let (sixteenth, rows) = (self.lshr(self.ne(0, 0), self.c(4)), self.ne(4, 0));
        // Each part of a row: its bytes for 256 values, the sixteenths of K
        // values before it in a row, and where it goes in a shared row.
        let parts: &[(i64, i64, i64)] = if layout == T_Q6_K_R {
            &[(128, 0, 0), (64, 8, 128), (16, 12, 192)]
        } else {
            &[(128, 0, 0), (16, 8, 128)]
        };
        let row_piece = |row: IntValue<'ctx>, at: IntValue<'ctx>, to: IntValue<'ctx>| {
            let row_at = self.mul(self.add(r0, row), self.nb(0, 1));
            let ok = self.land(self.lt(row, self.c(MMQ_ROWS)), self.lt(self.add(r0, row), rows));
            let from = self.at(self.tp(0), self.add(row_at, at));
            (ok, from, self.at(tq, self.add(self.mul(row, self.c(TC_Q_ROW)), to)))
        };
        for (bytes, before, to) in parts {
            let per_row = bytes / 16;
            for it in 0..(MMQ_ROWS * per_row + MMQ_THREADS - 1) / MMQ_THREADS {
                let p = self.add(self.tid(), self.c(it * MMQ_THREADS));
                let part = self.mul(self.urem(p, self.c(per_row)), self.c(16));
                let at = self.add(self.mul(sixteenth, self.c(*before)), part);
                let (ok, from, to) =
                    row_piece(self.udiv(p, self.c(per_row)), at, self.add(self.c(*to), part));
                out.push(Piece { ok, from, to, step: *bytes, jump: 0, words: 4 });
            }
        }
        if layout == T_Q6_K_R {
            let at = self.mul(sixteenth, self.c(13));
            let (ok, from, to) = row_piece(self.tid(), at, self.c(208));
            out.push(Piece { ok, from, to, step: 2, jump: 0, words: 0 });
        }
        for it in 0..(MMQ_COLS * 3 * 8 + MMQ_THREADS - 1) / MMQ_THREADS {
            let p = self.add(self.tid(), self.c(it * MMQ_THREADS));
            let part = self.and(p, self.c(7));
            let run = self.lshr(p, self.c(3));
            let (plane, col) = (self.urem(run, self.c(3)), self.udiv(run, self.c(3)));
            let c = self.add(c0, col);
            let entry = self.add(mvc_entry_at(self, c, part), self.mul(plane, self.c(512)));
            let to = self.add(self.mul(plane, self.c(128)), self.mul(part, self.c(16)));
            out.push(Piece {
                ok: self.land(self.lt(col, self.c(MMQ_COLS)), self.lt(c, self.ne(4, 1))),
                from: self.iptr(5, entry),
                to: self.at(tx, self.add(self.mul(col, self.c(MMQ_X_ROW)), to)),
                step: 128,
                // 1024 values' planes, less the four steps inside a plane.
                jump: MVC_GROUP_BYTES - 512,
                words: 4,
            });
        }
        out
    }

    /// Purpose: This function starts the loads of every piece for block `blk` of
    /// 256 values.
    ///
    /// Outputs: each piece's value, undefined where the thread has no such piece.
    fn load_pieces(
        &self,
        pieces: &[Piece<'ctx>],
        blk: IntValue<'ctx>,
        into: &[PointerValue<'ctx>],
    ) {
        for (p, v) in pieces.iter().zip(into) {
            let jumps = self.mul(self.lshr(blk, self.c(2)), self.c(p.jump));
            let at = self.at(p.from, self.add(self.mul(blk, self.c(p.step)), jumps));
            self.if_(p.ok, |k| k.set(*v, k.load(p.ty(k), at, p.align())));
        }
    }

    /// Purpose: This function writes the pieces [`K::load_pieces`] loaded to their
    /// places in shared memory.
    fn store_pieces(&self, pieces: &[Piece<'ctx>], from: &[PointerValue<'ctx>]) {
        for (p, v) in pieces.iter().zip(from) {
            self.if_(p.ok, |k| {
                let value = k.b.build_load(p.ty(k), *v, "").unwrap();
                k.b.build_store(p.to, value).unwrap().set_alignment(p.align()).unwrap();
            });
        }
    }

    /// Purpose: This function stages a tile's rows for whichever repacked
    /// layout `wt` is, as [`K::stage_rows`] does; nothing for another type.
    #[allow(clippy::too_many_arguments)]
    fn stage_any(
        &self,
        wt: IntValue<'ctx>,
        tq: PointerValue<'ctx>,
        base: PointerValue<'ctx>,
        rows: IntValue<'ctx>,
        r0: IntValue<'ctx>,
        blk: IntValue<'ctx>,
        tile_rows: i64,
        threads: i64,
    ) {
        for layout in STAGED {
            self.if_(self.eq(wt, self.c(layout)), |k| {
                k.stage_rows(layout, tq, base, rows, r0, blk, tile_rows, threads)
            });
        }
    }

    /// Purpose: This function decodes the 32 values from `k0` of row `row` of a
    /// tile [`K::stage_rows`] put in `tq`, for whichever repacked layout `wt`
    /// is.
    fn staged32(
        &self,
        wt: IntValue<'ctx>,
        tq: PointerValue<'ctx>,
        row: IntValue<'ctx>,
        k0: IntValue<'ctx>,
    ) -> Vec<FloatValue<'ctx>> {
        let out: Vec<PointerValue> = (0..32).map(|_| self.var_f(0.0)).collect();
        let s = self.at(tq, self.mul(row, self.c(TC_Q_ROW)));
        let j = self.udiv(self.urem(k0, self.c(256)), self.c(32));
        self.if_else(
            self.eq(wt, self.c(T_Q6_K_R)),
            |k| {
                let (q, sc) = k.q6kr32(
                    k.at(s, k.mul(j, k.c(16))),
                    k.at(s, k.add(k.c(128), k.mul(j, k.c(8)))),
                    k.at(s, k.add(k.c(192), k.mul(j, k.c(2)))),
                    k.at(s, k.c(208)),
                );
                for (l, v) in out.iter().enumerate() {
                    k.set(*v, k.fmul(sc[l / 16], q[l]));
                }
            },
            |k| {
                let (q, scale, low) = k.q4kr32(k.at(s, k.mul(j, k.c(16))), k.at(s, k.c(128)), j);
                for (l, v) in out.iter().enumerate() {
                    k.set(*v, k.fsub(k.fmul(scale, q[l]), low));
                }
            },
        );
        out.iter().map(|v| self.get_f(*v)).collect()
    }

    /// Purpose: This function decodes 32 values of a `q4_K_r` row: their 16 bytes
    /// of quants at `qs`, and their block's 16 bytes of factors and packed
    /// scales at `hdr`, the 32 being the block's `is`-th, from global or shared
    /// memory.
    ///
    /// Outputs: the quants as floats, the scale they share, and what each is
    /// lowered by.
    fn q4kr32(
        &self,
        qs: PointerValue<'ctx>,
        hdr: PointerValue<'ctx>,
        is: IntValue<'ctx>,
    ) -> (Vec<FloatValue<'ctx>>, FloatValue<'ctx>, FloatValue<'ctx>) {
        let (q, scale, low) = self.q4kr32_raw(qs, hdr, is);
        (q.into_iter().map(|(v, bias)| self.small_f(v, bias)).collect(), scale, low)
    }
    /// Purpose: This function, as the float version but with each quant left
    /// an integer and the bias it is lowered by,  decodes 32 values of a `q4_K_r` row: their 16 bytes
    /// of quants at `qs`, and their block's 16 bytes of factors and packed
    /// scales at `hdr`, the 32 being the block's `is`-th, from global or shared
    /// memory.
    ///
    /// Outputs: the quants as floats, the scale they share, and what each is
    /// lowered by.
    fn q4kr32_raw(
        &self,
        qs: PointerValue<'ctx>,
        hdr: PointerValue<'ctx>,
        is: IntValue<'ctx>,
    ) -> (Vec<Q<'ctx>>, FloatValue<'ctx>, FloatValue<'ctx>) {
        let bytes = self.bytes_n(qs, 16);
        let (s, mn) = self.scale_min(self.at(hdr, self.c(4)), self.narrow(is));
        let scale = self.fmul(self.h(hdr, self.c(0)), self.itof(s));
        let low = self.fmul(self.h(hdr, self.c(2)), self.itof(mn));
        let q = (0..32)
            .map(|l| {
                (
                    self.and(
                        self.lshr(bytes[l % 16], self.c32(4 * (l as i64 / 16))),
                        self.c32(0xF),
                    ),
                    0.0,
                )
            })
            .collect();
        (q, scale, low)
    }

    /// Purpose: This function decodes 32 values of a `q6_K_r` row from its parts:
    /// their 16 bytes of low nibbles, 8 of high bits, 2 scales and the block's
    /// factor, from global or shared memory.
    ///
    /// Outputs: the quants as floats, less 32, and the two scales, each times
    /// the factor.
    fn q6kr32(
        &self,
        lo: PointerValue<'ctx>,
        hi: PointerValue<'ctx>,
        sc: PointerValue<'ctx>,
        d: PointerValue<'ctx>,
    ) -> (Vec<FloatValue<'ctx>>, [FloatValue<'ctx>; 2]) {
        let (q, scales) = self.q6kr32_raw(lo, hi, sc, d);
        (q.into_iter().map(|(v, bias)| self.small_f(v, bias)).collect(), scales)
    }
    /// Purpose: This function, as the float version but with each quant left
    /// an integer and the bias it is lowered by,  decodes 32 values of a `q6_K_r` row from its parts:
    /// their 16 bytes of low nibbles, 8 of high bits, 2 scales and the block's
    /// factor, from global or shared memory.
    ///
    /// Outputs: the quants as floats, less 32, and the two scales, each times
    /// the factor.
    fn q6kr32_raw(
        &self,
        lo: PointerValue<'ctx>,
        hi: PointerValue<'ctx>,
        sc: PointerValue<'ctx>,
        d: PointerValue<'ctx>,
    ) -> (Vec<Q<'ctx>>, [FloatValue<'ctx>; 2]) {
        let lo = self.bytes_n(lo, 16);
        let hi = self.bytes_n(hi, 8);
        let sc = self.load(self.ctx.i16_type(), sc, 2).into_int_value();
        let sc = self.b.build_int_z_extend(sc, self.i32t(), "").unwrap();
        let s0 = self.b.build_int_truncate(sc, self.i8t(), "").unwrap();
        let s1 = self.b.build_int_truncate(self.lshr(sc, self.c32(8)), self.i8t(), "").unwrap();
        let s0 = self.b.build_int_s_extend(s0, self.i32t(), "").unwrap();
        let s1 = self.b.build_int_s_extend(s1, self.i32t(), "").unwrap();
        let d = self.h(d, self.c(0));
        let q = (0..32)
            .map(|l| {
                let low =
                    self.and(self.lshr(lo[l % 16], self.c32(4 * (l as i64 / 16))), self.c32(0xF));
                let high =
                    self.and(self.lshr(hi[l % 8], self.c32(2 * (l as i64 / 8))), self.c32(3));
                (self.or(low, self.shl(high, self.c32(4))), 32.0)
            })
            .collect();
        (q, [self.fmul(d, self.itof(s0)), self.fmul(d, self.itof(s1))])
    }

    /// Purpose: This function decodes 32 values of a weight row.
    ///
    /// Inputs:
    /// - `w`: the weight row's first byte, 16-byte aligned for a block type.
    /// - `wt`: the weights' element type.
    /// - `wnb`: the stride between the weights, in bytes, for f32, f16 and bf16.
    /// - `k0`: the first of the 32 values, a multiple of 32.
    /// - `len`: how many of the 32 the row has; fewer only at the end of an
    ///   f32, f16 or bf16 row whose length is not a multiple of 32.
    ///
    /// Outputs: the 32 values, zero past `len`.
    fn decode32(
        &self,
        w: PointerValue<'ctx>,
        wt: IntValue<'ctx>,
        wnb: IntValue<'ctx>,
        k0: IntValue<'ctx>,
        len: IntValue<'ctx>,
    ) -> Vec<FloatValue<'ctx>> {
        let out: Vec<PointerValue> = (0..32).map(|_| self.var_f(0.0)).collect();
        let float_ty = self.lor(
            self.eq(wt, self.c(T_F32)),
            self.lor(self.eq(wt, self.c(T_F16)), self.eq(wt, self.c(T_BF16))),
        );
        self.if_(float_ty, |k| {
            for (l, v) in out.iter().enumerate() {
                k.if_(k.lt(k.c(l as i64), len), |k| {
                    k.set(*v, k.float_at(w, wnb, wt, k.add(k0, k.c(l as i64))))
                });
            }
        });
        for t in QUANTS {
            self.if_(self.eq(wt, self.c(t)), |k| {
                let (q, scale, low) = k.quants32(w, t, k0);
                for (l, v) in out.iter().enumerate() {
                    k.set(*v, k.fsub(k.fmul(scale[l / 16], q[l]), low));
                }
            });
        }
        out.iter().map(|v| self.get_f(*v)).collect()
    }

    /// Purpose: This function gives the dot product of 32 values of a weight
    /// row with the same 32 values of a float row, folding each block's scales
    /// in once rather than once per value.
    ///
    /// Inputs: as [`K::decode32`] for the weights, then the float row as
    /// [`K::load32`] reads it.
    ///
    /// Outputs: the dot product.
    #[allow(clippy::too_many_arguments)]
    fn dot32(
        &self,
        w: PointerValue<'ctx>,
        wt: IntValue<'ctx>,
        wnb: IntValue<'ctx>,
        x: PointerValue<'ctx>,
        xnb: IntValue<'ctx>,
        xt: IntValue<'ctx>,
        k0: IntValue<'ctx>,
        len: IntValue<'ctx>,
    ) -> FloatValue<'ctx> {
        self.dot32_rows(&QUANTS, &[w], wt, wnb, x, xnb, xt, k0, len)[0]
    }

    /// Purpose: This function gives the dot products of 32 values of each of
    /// several weight rows of one type with the same 32 values of a float row,
    /// which it reads once for all of them. Each row's quants are read before
    /// any is multiplied, so their loads are in flight together.
    ///
    /// Inputs: as [`K::dot32`], with `ws` the rows' first bytes, and `blocks`
    /// the block types the rows may have besides the float ones: a kernel carries
    /// the code of each.
    ///
    /// Outputs: a dot product for each row.
    #[allow(clippy::too_many_arguments)]
    fn dot32_rows(
        &self,
        blocks: &[i64],
        ws: &[PointerValue<'ctx>],
        wt: IntValue<'ctx>,
        wnb: IntValue<'ctx>,
        x: PointerValue<'ctx>,
        xnb: IntValue<'ctx>,
        xt: IntValue<'ctx>,
        k0: IntValue<'ctx>,
        len: IntValue<'ctx>,
    ) -> Vec<FloatValue<'ctx>> {
        let xv = self.load32(x, xnb, xt, k0, len);
        let outs: Vec<PointerValue> = ws.iter().map(|_| self.var_f(0.0)).collect();
        let float_ty = self.lor(
            self.eq(wt, self.c(T_F32)),
            self.lor(self.eq(wt, self.c(T_F16)), self.eq(wt, self.c(T_BF16))),
        );
        self.if_(float_ty, |k| {
            for (w, out) in ws.iter().zip(&outs) {
                for (l, x) in xv.iter().enumerate() {
                    k.if_(k.lt(k.c(l as i64), len), |k| {
                        let wv = k.float_at(*w, wnb, wt, k.add(k0, k.c(l as i64)));
                        k.set(*out, k.fma(wv, *x, k.get_f(*out)));
                    });
                }
            }
        });
        for t in blocks.iter().copied() {
            self.if_(self.eq(wt, self.c(t)), |k| {
                // Every row's quants first, then the sums.
                let rows: Vec<_> = ws.iter().map(|w| k.quants32(*w, t, k0)).collect();
                // sum(scale * q * x - low * x): the 32 share each term's factor.
                let mut xs = k.cf(0.0);
                if t == T_Q4_1 || t == T_Q4_K || t == T_Q5_K || t == T_Q4_K_R {
                    for x in &xv {
                        xs = k.fadd(xs, *x);
                    }
                }
                for ((q, scale, low), out) in rows.iter().zip(&outs) {
                    let (mut first, mut second) = (k.cf(0.0), k.cf(0.0));
                    for (l, x) in xv.iter().enumerate() {
                        if l < 16 {
                            first = k.fma(q[l], *x, first);
                        } else {
                            second = k.fma(q[l], *x, second);
                        }
                    }
                    let v = k.fadd(k.fmul(scale[0], first), k.fmul(scale[1], second));
                    let v = if t == T_Q4_1 || t == T_Q4_K || t == T_Q5_K || t == T_Q4_K_R {
                        k.fsub(v, k.fmul(*low, xs))
                    } else {
                        v
                    };
                    k.set(*out, v);
                }
            });
        }
        outs.iter().map(|o| self.get_f(*o)).collect()
    }

    /// Purpose: This function gives `dp4a`: `c` plus the dot product of `a`'s
    /// four unsigned bytes with `b`'s four signed ones, in one instruction.
    fn dp4a(&self, a: IntValue<'ctx>, b: IntValue<'ctx>, c: IntValue<'ctx>) -> IntValue<'ctx> {
        let i = self.i32t();
        let ty = i.fn_type(&[i.into(), i.into(), i.into()], false);
        let asm = self.ctx.create_inline_asm(
            ty,
            "dp4a.u32.s32 $0, $1, $2, $3;".to_string(),
            "=r,r,r,r".to_string(),
            false,
            false,
            None,
            false,
        );
        match self
            .b
            .build_indirect_call(ty, asm, &[a.into(), b.into(), c.into()], "")
            .unwrap()
            .try_as_basic_value()
        {
            inkwell::values::ValueKind::Basic(v) => v.into_int_value(),
            inkwell::values::ValueKind::Instruction(_) => unreachable!("dp4a gives a value"),
        }
    }

    /// Purpose: This function gives each of several rows' dot products with
    /// several columns over 32 values of K, in integers: each row's 32 quants
    /// are decoded once and packed four to a word, and each column's 32 values
    /// come as signed bytes with their scale ([`MVC_ENTRY`]), so a row and a
    /// column meet in eight `dp4a`s.
    ///
    /// Inputs:
    /// - `ws`: each row's first byte, 16-byte aligned.
    /// - `wt`: the weights' block type, one of [`QUANTS`].
    /// - `entry(k, c, k0)`: column `c`'s entry for the 32 values from `k0`, its
    ///   12 words.
    /// - `cols`: the columns; each reads, without a branch, so their reads
    ///   are in flight together, and the caller keeps only those the op has.
    /// - `k0`: a multiple of 32.
    ///
    /// Outputs: `out[c][r]`, column `c`'s dot product with row `r`.
    fn dot32_rows_cols_q8(
        &self,
        ws: &[PointerValue<'ctx>],
        wt: IntValue<'ctx>,
        entry: &dyn Fn(&K<'_, 'ctx>, usize, IntValue<'ctx>) -> Vec<IntValue<'ctx>>,
        cols: usize,
        k0: IntValue<'ctx>,
    ) -> Vec<Vec<FloatValue<'ctx>>> {
        let outs: Vec<Vec<PointerValue>> =
            (0..cols).map(|_| ws.iter().map(|_| self.var_f(0.0)).collect()).collect();
        for t in QUANTS.into_iter().filter(|t| !STAGED.contains(t)) {
            self.if_(self.eq(wt, self.c(t)), |k| {
                let rows: Vec<_> = ws
                    .iter()
                    .map(|w| {
                        let (q, scale, low) = k.quants32_raw(*w, t, k0);
                        let bias = q[0].1;
                        let words: Vec<IntValue> = q
                            .chunks(4)
                            .map(|four| {
                                let mut word = four[0].0;
                                for (b, (v, _)) in four.iter().enumerate().skip(1) {
                                    word = k.or(word, k.shl(*v, k.c32(8 * b as i64)));
                                }
                                word
                            })
                            .collect();
                        (words, scale, low, bias)
                    })
                    .collect();
                let lows = t == T_Q4_1 || t == T_Q4_K || t == T_Q5_K;
                let entries: Vec<_> = (0..cols).map(|c| entry(k, c, k0)).collect();
                for (e, out) in entries.iter().zip(&outs) {
                    for ((words, scale, low, bias), o) in rows.iter().zip(out) {
                        let low = lows.then_some(*low);
                        k.set(*o, k.meet_q8(words, *scale, low, *bias, e));
                    }
                }
            });
        }
        outs.iter().map(|out| out.iter().map(|o| self.get_f(*o)).collect()).collect()
    }

    /// Purpose: This function gives the dot product of a row and a column over
    /// 32 values: eight `dp4a`s, then the scales.
    ///
    /// Inputs:
    /// - `words`: the row's quants, four to a word.
    /// - `scale`: the scale of its first 16 values, and of its last.
    /// - `low`: what each of its values is lowered by, if its type has that.
    /// - `bias`: what each quant is lowered by.
    /// - `e`: the column's entry, its [`MVC_ENTRY`] words.
    fn meet_q8(
        &self,
        words: &[IntValue<'ctx>],
        scale: [FloatValue<'ctx>; 2],
        low: Option<FloatValue<'ctx>>,
        bias: f64,
        e: &[IntValue<'ctx>],
    ) -> FloatValue<'ctx> {
        let f32_of = |v: IntValue<'ctx>| {
            self.b.build_bit_cast(v, self.f32t(), "").unwrap().into_float_value()
        };
        let mut halves = [self.c32(0), self.c32(0)];
        for (wi, w) in words.iter().enumerate() {
            halves[wi / 4] = self.dp4a(*w, e[wi], halves[wi / 4]);
        }
        let half = |h: usize| {
            let v = self.itof(halves[h]);
            if bias == 0.0 {
                return v;
            }
            self.fsub(v, self.fmul(self.cf(bias), self.itof(e[10 + h])))
        };
        let v = self.fadd(self.fmul(scale[0], half(0)), self.fmul(scale[1], half(1)));
        let v = self.fmul(f32_of(e[8]), v);
        match low {
            Some(low) => self.fsub(v, self.fmul(low, f32_of(e[9]))),
            None => v,
        }
    }

    /// The 16 bytes at `base + off`, aligned, as four words in one load.
    fn words4(&self, base: PointerValue<'ctx>, off: IntValue<'ctx>) -> [IntValue<'ctx>; 4] {
        let v = self.load(self.i32t().vec_type(4), self.at(base, off), 16).into_vector_value();
        [0, 1, 2, 3]
            .map(|i| self.b.build_extract_element(v, self.c32(i), "").unwrap().into_int_value())
    }

    /// The low or high 16 bits of a word, an f16, as an f32.
    fn half_of(&self, word: IntValue<'ctx>, high: bool) -> FloatValue<'ctx> {
        let word = if high { self.lshr(word, self.c32(16)) } else { word };
        let bits = self.b.build_int_truncate(word, self.ctx.i16_type(), "").unwrap();
        let v = self.b.build_bit_cast(bits, self.ctx.f16_type(), "").unwrap().into_float_value();
        self.b.build_float_ext(v, self.f32t(), "").unwrap()
    }

    /// Purpose: This function adds, to `sums[c][r]`, this thread's part of the
    /// dot product of row `r` of repacked weights and column `c`, as
    /// [`K::dot32_rows_cols_q8`] gives it and in the same order, so to the same
    /// bits. Each pass takes the 32 values 1024 on from the last.
    ///
    /// All a pass does is load and multiply: a thread's values hold the same
    /// place in their 256 every pass, so what that decides, and where its first
    /// loads are, is worked out once, and the pointers then move by a fixed
    /// step. A block's factors and scales come in one load.
    ///
    /// Inputs:
    /// - `t`: the layout, `q4_K_r` or `q6_K_r`.
    /// - `ws`: each row's first byte.
    /// - `xs`: each column's entry for this thread's first 32 values.
    /// - `sums`: the sums, as locals.
    fn add_repacked(
        &self,
        t: i64,
        ws: &[PointerValue<'ctx>],
        xs: &[PointerValue<'ctx>],
        sums: &[Vec<PointerValue<'ctx>>],
    ) {
        let (n, lane) = (self.ne(0, 0), self.lane());
        // Each part of a row: where this thread's first piece is, and the bytes
        // to its next.
        let block = self.lshr(lane, self.c(3));
        let sixteenths = |of: i64| self.mul(self.lshr(n, self.c(4)), self.c(of));
        let parts: Vec<(IntValue<'ctx>, i64)> = if t == T_Q4_K_R {
            vec![
                (self.mul(lane, self.c(16)), 512),
                (self.add(sixteenths(8), self.mul(block, self.c(16))), 64),
            ]
        } else {
            vec![
                (self.mul(lane, self.c(16)), 512),
                (self.add(sixteenths(8), self.mul(lane, self.c(8))), 256),
                (self.add(sixteenths(12), self.mul(lane, self.c(2))), 64),
                (self.add(sixteenths(13), self.mul(block, self.c(2))), 8),
            ]
        };
        let rows: Vec<Vec<PointerValue>> = ws
            .iter()
            .map(|w| parts.iter().map(|(at, _)| self.var(self.at(*w, *at).into())).collect())
            .collect();
        let cols: Vec<PointerValue> = xs.iter().map(|x| self.var((*x).into())).collect();
        let steps: Vec<i64> = parts.iter().map(|(_, step)| *step).collect();
        // The 32's place among its block's eight, and its scales' shift.
        let place = self.narrow(self.and(lane, self.c(7)));
        let shift = self.mul(self.and(place, self.c32(3)), self.c32(8));
        let first_four = self.lt(place, self.c32(4));
        let pass = |k: &Self, ahead: i64| {
            let ptr = |p: PointerValue<'ctx>| {
                k.b.build_load(ws[0].get_type(), p, "").unwrap().into_pointer_value()
            };
            let at: Vec<Vec<PointerValue>> =
                rows.iter().map(|r| r.iter().map(|p| ptr(*p)).collect()).collect();
            let x_at: Vec<PointerValue> = cols.iter().map(|p| ptr(*p)).collect();
            for i in 0..ahead {
                let entries: Vec<Vec<IntValue>> = x_at
                    .iter()
                    .map(|x| {
                        let plane = |p: i64| k.words4(*x, k.c(i * MVC_GROUP_BYTES + p * 512));
                        [plane(0), plane(1), plane(2)].concat()
                    })
                    .collect();
                for (r, row) in at.iter().enumerate() {
                    let off = |part: usize| k.c(i * steps[part]);
                    let (words, scale, low, bias) = if t == T_Q4_K_R {
                        let q = k.words4(row[0], off(0));
                        let h = k.words4(row[1], off(1));
                        k.unpack_q4kr(q, h, shift, first_four)
                    } else {
                        k.unpack_q6kr(row, &[off(0), off(1), off(2), off(3)])
                    };
                    for (e, col) in entries.iter().zip(sums) {
                        let d = k.meet_q8(&words, scale, low, bias, e);
                        k.set(col[r], k.fadd(k.get_f(col[r]), d));
                    }
                }
            }
            for (vars, now) in rows.iter().zip(&at) {
                for ((v, p), step) in vars.iter().zip(now).zip(&steps) {
                    k.set(*v, k.at(*p, k.c(step * ahead)));
                }
            }
            for (v, p) in cols.iter().zip(&x_at) {
                k.set(*v, k.at(*p, k.c(MVC_GROUP_BYTES * ahead)));
            }
        };
        let start = self.mul(lane, self.c(32));
        let far = self.mul(self.udiv(n, self.c(1024 * MVC_AHEAD)), self.c(1024 * MVC_AHEAD));
        if MVC_AHEAD > 1 {
            self.for_(self.c(0), far, self.c(1024 * MVC_AHEAD), |k, _| pass(k, MVC_AHEAD));
        }
        let from = if MVC_AHEAD > 1 { self.add(far, start) } else { start };
        self.for_(from, n, self.c(1024), |k, _| pass(k, 1));
    }

    /// Purpose: This function unpacks 32 values of a `q4_K_r` row a word at a
    /// time, as [`K::q4kr32_raw`] does one by one.
    ///
    /// Inputs:
    /// - `q`: their 16 bytes of quants.
    /// - `h`: their block's two factors and twelve bytes of packed scales.
    /// - `shift`, `first_four`: their place among the block's eight 32s: 8 times
    ///   it modulo 4, and whether it is under 4.
    ///
    /// Outputs: the quants four to a word, their scales, what each is lowered
    /// by, and their bias.
    #[allow(clippy::type_complexity)]
    fn unpack_q4kr(
        &self,
        q: [IntValue<'ctx>; 4],
        h: [IntValue<'ctx>; 4],
        shift: IntValue<'ctx>,
        first_four: IntValue<'ctx>,
    ) -> (Vec<IntValue<'ctx>>, [FloatValue<'ctx>; 2], Option<FloatValue<'ctx>>, f64) {
        let nibbles = self.c32(0x0F0F_0F0F);
        let mut words: Vec<IntValue> = q.iter().map(|w| self.and(*w, nibbles)).collect();
        words.extend(q.iter().map(|w| self.and(self.lshr(*w, self.c32(4)), nibbles)));
        let (scale, low) = self.q4kr_scales(h, shift, first_four);
        (words, [scale, scale], Some(low), 0.0)
    }

    /// Purpose: This function unpacks the scale of 32 values of a `q4_K_r` row
    /// and what each is lowered by, from their block's header; its inputs are
    /// [`K::unpack_q4kr`]'s.
    fn q4kr_scales(
        &self,
        h: [IntValue<'ctx>; 4],
        shift: IntValue<'ctx>,
        first_four: IntValue<'ctx>,
    ) -> (FloatValue<'ctx>, FloatValue<'ctx>) {
        let [a, b, c] = [1, 2, 3].map(|i| self.lshr(h[i], shift));
        let six = |v: IntValue<'ctx>| self.and(v, self.c32(63));
        let top_two = |v: IntValue<'ctx>| self.and(self.lshr(v, self.c32(2)), self.c32(0x30));
        let low_four = |v: IntValue<'ctx>| self.and(v, self.c32(0xF));
        let s_hi = self.or(low_four(c), top_two(a));
        let m_hi = self.or(low_four(self.lshr(c, self.c32(4))), top_two(b));
        let s = self.sel_i(first_four, six(a), s_hi);
        let m = self.sel_i(first_four, six(b), m_hi);
        let scale = self.fmul(self.half_of(h[0], false), self.itof(s));
        let low = self.fmul(self.half_of(h[0], true), self.itof(m));
        (scale, low)
    }

    /// Purpose: This function unpacks 32 values of a `q6_K_r` row a word at a
    /// time, as [`K::q6kr32_raw`] does one by one.
    ///
    /// Inputs:
    /// - `row`, `off`: each part of the row, and how far past it to read: the
    ///   low nibbles, the high bits, the two scales and the block's factor.
    ///
    /// Outputs: as for [`K::unpack_q4kr`].
    #[allow(clippy::type_complexity)]
    fn unpack_q6kr(
        &self,
        row: &[PointerValue<'ctx>],
        off: &[IntValue<'ctx>; 4],
    ) -> (Vec<IntValue<'ctx>>, [FloatValue<'ctx>; 2], Option<FloatValue<'ctx>>, f64) {
        let lo = self.words4(row[0], off[0]);
        let hi = self.load(self.i32t().vec_type(2), self.at(row[1], off[1]), 8).into_vector_value();
        let hi = [0, 1]
            .map(|i| self.b.build_extract_element(hi, self.c32(i), "").unwrap().into_int_value());
        let scales = self.load(self.ctx.i16_type(), self.at(row[2], off[2]), 2).into_int_value();
        let d = self.h(row[3], off[3]);
        // Value `j` has its low bits in byte `j % 16`, its high in `j % 8`.
        let words = (0..8usize)
            .map(|w| {
                let low = self.lshr(lo[w % 4], self.c32(4 * (w as i64 / 4)));
                let low = self.and(low, self.c32(0x0F0F_0F0F));
                let high = self.lshr(hi[w % 2], self.c32(2 * (w as i64 / 2)));
                let high = self.and(high, self.c32(0x0303_0303));
                self.or(low, self.shl(high, self.c32(4)))
            })
            .collect();
        let scale = |byte: i64| {
            let v = self.b.build_int_z_extend(scales, self.i32t(), "").unwrap();
            let v = self.lshr(v, self.c32(byte * 8));
            let v = self.b.build_int_truncate(v, self.i8t(), "").unwrap();
            self.fmul(d, self.itof(self.b.build_int_s_extend(v, self.i32t(), "").unwrap()))
        };
        (words, [scale(0), scale(1)], None, 32.0)
    }
}

// ── the kernels ─────────────────────────────────────────────────────────────

/// Purpose: This function defines `k_get_rows`: dst[:, r] = src0[:, rows[r]].
fn k_get_rows<'ctx>(ctx: &'ctx Context, m: &Module<'ctx>) {
    device_fns(ctx, m);
    let k = K::kernel(ctx, m, "k_get_rows");
    let g = k.gid();
    k.if_(k.ge(g, k.count()), |k| k.ret());
    let i = k.unflatten(g, 4);
    let r = k.index_t(1, i[1], i[2]);
    let v = k.load_t(0, [i[0], r, i[2], i[3]]);
    k.store_t(i, v);
    k.finish();
}

/// The most threads a `k_rms_norm` block has: one block per row, so a wide
/// row's loads are in flight together rather than one warp's at a time.
const NORM_MAX_THREADS: i64 = crate::infer::plan::NORM_MAX_THREADS;

/// Purpose: This function defines `k_rms_norm`: one block per row, each thread
/// taking every `ntid`-th value, the warps' sums meeting in shared memory.
///
/// The plan folds the ops around a norm into it on NVIDIA
/// (`infer::plan::fuse_norms`), each part there when its tensor is:
/// - src2, a residual added first: the row is src0 + src2, and src3, when
///   given, gets that sum, as the `add` it replaces wrote it.
/// - src1, a weight the row is multiplied by after, as the `mul` it replaces
///   did, broadcast along the row's other dimensions.
///
/// A thread reads back in its second pass only what it wrote or read in its
/// first, at the same places, so src3 or the destination may share memory
/// with src0 or src2.
fn k_rms_norm<'ctx>(ctx: &'ctx Context, m: &Module<'ctx>) {
    device_fns(ctx, m);
    let partial = shared_array(m, ctx.f32_type(), NORM_MAX_THREADS / 32, "norm_part");
    let k = K::kernel(ctx, m, "k_rms_norm");
    max_threads(ctx, m, k.func, NORM_MAX_THREADS);
    let row = k.block_id();
    // A whole block has the same row, so it leaves together.
    k.if_(k.ge(row, k.count()), |k| k.ret());
    let rows = k.ne(4, 1);
    let i1 = k.urem(row, rows);
    let rest = k.udiv(row, rows);
    let i2 = k.urem(rest, k.ne(4, 2));
    let i3 = k.udiv(rest, k.ne(4, 2));
    let n = k.ne(0, 0);
    let threads = k.sreg("ntid.x");
    let given = |slot: usize| {
        let a = k.b.build_ptr_to_int(k.tp(slot), k.i64t(), "").unwrap();
        k.ne_i(a, k.c(0))
    };
    let (residual, keep_sum, weight) = (given(2), given(3), given(1));
    // Rows of f32 with a few values a thread: every value's load in flight at
    // once, in place of a trip to memory for each.
    let none = |slot: usize| {
        let a = k.b.build_ptr_to_int(k.tp(slot), k.i64t(), "").unwrap();
        k.eq(a, k.c(0))
    };
    let mut plain = k.land(k.packed_f32(0), k.packed_f32(4));
    for slot in [1, 2, 3] {
        plain = k.land(plain, k.lor(none(slot), k.packed_f32(slot)));
    }
    plain = k.land(plain, k.lor(none(1), k.eq(k.ne(1, 0), n)));
    let given = Given { residual, keep_sum, weight };
    for per in [4, 8] {
        let fits = k.ge(k.mul(threads, k.c(per)), n);
        k.if_(k.land(plain, fits), |k| {
            norm_row_at_once(k, partial, [i1, i2, i3], per, &given);
            k.ret();
        });
    }
    let sum = k.var_f(0.0);
    k.for_(k.tid(), n, threads, |k, j| {
        let at = [j, i1, i2, i3];
        let x = k.load_t(0, at);
        let v = k.var(x.into());
        k.if_(residual, |k| {
            let r = k.fadd(x, k.load_t(2, at));
            k.set(v, r);
            k.if_(keep_sum, |k| k.store_slot(3, at, r));
        });
        let v = k.get_f(v);
        k.set(sum, k.fma(v, v, k.get_f(sum)));
    });
    let scale = norm_scale(&k, partial, k.get_f(sum));
    let wn = k.ne(1, 0);
    k.for_(k.tid(), n, threads, |k, j| {
        let at = [j, i1, i2, i3];
        // The sum this thread wrote, or src0 + src2 again with none kept.
        let v = k.var(k.load_t(0, at).into());
        k.if_(residual, |k| {
            k.if_else(
                keep_sum,
                |k| k.set(v, k.load_t(3, at)),
                |k| k.set(v, k.fadd(k.get_f(v), k.load_t(2, at))),
            );
        });
        let y = k.var(k.fmul(k.get_f(v), scale).into());
        k.if_(weight, |k| {
            let w = k.load_t(1, [k.urem(j, wn), k.c(0), k.c(0), k.c(0)]);
            k.set(y, k.fmul(k.get_f(y), w));
        });
        k.store_t(at, k.get_f(y));
    });
    k.finish();
}

/// Purpose: This function gives what a norm multiplies its row by, 1 over the
/// root of the row's mean square, from each thread's part of the sum. Every
/// thread of the block calls it.
///
/// Inputs:
/// - `partial`: shared memory, an f32 for each warp.
/// - `sum`: the squares this thread added.
///
/// Outputs: the scale.
fn norm_scale<'ctx>(
    k: &K<'_, 'ctx>,
    partial: PointerValue<'ctx>,
    sum: FloatValue<'ctx>,
) -> FloatValue<'ctx> {
    let warp_total = k.warp_sum(sum);
    let warp = k.lshr(k.tid(), k.c(5));
    k.if_(k.eq(k.lane(), k.c(0)), |k| k.st_f(partial, k.mul(warp, k.c(4)), warp_total));
    k.barrier();
    let total = k.var_f(0.0);
    k.for_(k.c(0), k.lshr(k.sreg("ntid.x"), k.c(5)), k.c(1), |k, w| {
        k.set(total, k.fadd(k.get_f(total), k.f(partial, k.mul(w, k.c(4)))));
    });
    let mean = k.fdiv(k.get_f(total), k.itof(k.ne(0, 0)));
    k.fdiv(k.cf(1.0), k.sqrt(k.fadd(mean, k.fparam(0))))
}

/// Which of a norm's optional tensors an op carries (see `fuse_norms`).
struct Given<'ctx> {
    residual: IntValue<'ctx>,
    keep_sum: IntValue<'ctx>,
    weight: IntValue<'ctx>,
}

/// Purpose: This function norms one row of packed f32 values, at most `per` of
/// them to a thread, each thread taking the values `k_rms_norm`'s loop gives
/// it, in the same order, so the result is the same to the bit. It starts every
/// load before it uses one, and keeps the values in registers.
///
/// Inputs:
/// - `partial`: as for [`norm_scale`].
/// - `row`: the row's place in the tensors' last three dimensions.
/// - `per`: the most values a thread has.
/// - `given`: the tensors the op carries.
fn norm_row_at_once<'ctx>(
    k: &K<'_, 'ctx>,
    partial: PointerValue<'ctx>,
    row: [IntValue<'ctx>; 3],
    per: i64,
    given: &Given<'ctx>,
) {
    let (n, threads) = (k.ne(0, 0), k.sreg("ntid.x"));
    let start = |slot: usize| {
        let mut off = k.c(0);
        for (d, i) in row.iter().enumerate() {
            off = k.add(off, k.mul(*i, k.nb(slot, d + 1)));
        }
        k.at(k.tp(slot), off)
    };
    let places: Vec<IntValue> = (0..per).map(|i| k.add(k.tid(), k.mul(threads, k.c(i)))).collect();
    // A place past the row reads the row's first value and counts as 0.
    let load = |k: &K<'_, 'ctx>, base: PointerValue<'ctx>, at: IntValue<'ctx>| {
        let inside = k.lt(at, n);
        let v = k.f(base, k.mul(k.sel_i(inside, at, k.c(0)), k.c(4)));
        k.sel_f(inside, v, k.cf(0.0))
    };
    let x = start(0);
    let loaded: Vec<FloatValue> = places.iter().map(|at| load(k, x, *at)).collect();
    let more: Vec<PointerValue> = places.iter().map(|_| k.var_f(0.0)).collect();
    k.if_(given.residual, |k| {
        let base = start(2);
        for (v, at) in more.iter().zip(&places) {
            k.set(*v, load(k, base, *at));
        }
    });
    let by: Vec<PointerValue> = places.iter().map(|_| k.var_f(1.0)).collect();
    k.if_(given.weight, |k| {
        for (v, at) in by.iter().zip(&places) {
            k.set(*v, load(k, k.tp(1), *at));
        }
    });
    let values: Vec<FloatValue> = loaded
        .iter()
        .zip(&more)
        .map(|(v, r)| k.sel_f(given.residual, k.fadd(*v, k.get_f(*r)), *v))
        .collect();
    let store = |k: &K<'_, 'ctx>, base: PointerValue<'ctx>, vs: &[FloatValue<'ctx>]| {
        for (v, at) in vs.iter().zip(&places) {
            k.if_(k.lt(*at, n), |k| k.st_f(base, k.mul(*at, k.c(4)), *v));
        }
    };
    k.if_(given.keep_sum, |k| store(k, start(3), &values));
    let mut sum = k.cf(0.0);
    for v in &values {
        sum = k.fma(*v, *v, sum);
    }
    let scale = norm_scale(k, partial, sum);
    let normed: Vec<FloatValue> =
        values.iter().zip(&by).map(|(v, w)| k.fmul(k.fmul(*v, scale), k.get_f(*w))).collect();
    store(k, start(4), &normed);
}

/// The binary ops: what `k_binary` does to each pair.
#[derive(Clone, Copy)]
enum Bin {
    Mul,
    Add,
    Div,
}

/// Purpose: This function defines `k_mul`, `k_add` or `k_div`: dst = src0 op
/// src1, src1 broadcast over src0's shape, as ggml's binary ops do.
fn k_binary<'ctx>(ctx: &'ctx Context, m: &Module<'ctx>, name: &str, op: Bin) {
    device_fns(ctx, m);
    let k = K::kernel(ctx, m, name);
    let g = k.gid();
    k.if_(k.ge(g, k.count()), |k| k.ret());
    let i = k.unflatten(g, 4);
    let a = k.load_t(0, i);
    let j = [0, 1, 2, 3].map(|d| k.urem(i[d], k.ne(1, d)));
    let b = k.load_t(1, j);
    let v = match op {
        Bin::Mul => k.fmul(a, b),
        Bin::Add => k.fadd(a, b),
        Bin::Div => k.fdiv(a, b),
    };
    k.store_t(i, v);
    k.finish();
}

/// Purpose: This function defines `k_soft_max`: each row of src0, times the
/// scale f[0], through a softmax. One warp per row, each thread taking every
/// 32nd value: the row's largest value first, then the sum of the
/// exponentials, then each value over it. It writes only in the last pass, so
/// the destination may be the source.
fn k_soft_max<'ctx>(ctx: &'ctx Context, m: &Module<'ctx>) {
    device_fns(ctx, m);
    let k = K::kernel(ctx, m, "k_soft_max");
    let row = k.lshr(k.gid(), k.c(5));
    let lane = k.lane();
    k.if_(k.ge(row, k.count()), |k| k.ret());
    let [i1, i2, i3] = k.dst_row(row);
    let n = k.ne(0, 0);
    let scale = k.fparam(0);
    let big = k.var_f(f64::NEG_INFINITY);
    k.for_(lane, n, k.c(32), |k, j| {
        let x = k.fmul(k.load_t(0, [j, i1, i2, i3]), scale);
        k.set(big, k.fmax(k.get_f(big), x));
    });
    let big = k.warp_max(k.get_f(big));
    let sum = k.var_f(0.0);
    k.for_(lane, n, k.c(32), |k, j| {
        let x = k.fmul(k.load_t(0, [j, i1, i2, i3]), scale);
        k.set(sum, k.fadd(k.get_f(sum), k.exp(k.fsub(x, big))));
    });
    let inv = k.fdiv(k.cf(1.0), k.warp_sum(k.get_f(sum)));
    k.for_(lane, n, k.c(32), |k, j| {
        let x = k.fmul(k.load_t(0, [j, i1, i2, i3]), scale);
        k.store_t([j, i1, i2, i3], k.fmul(k.exp(k.fsub(x, big)), inv));
    });
    k.finish();
}

/// Purpose: This function defines `k_argsort`: each row of src0's indices,
/// ordered by their values, ascending for i[0] 0 and descending for 1, as
/// i32. One warp per row. Each thread takes every 32nd value and counts the
/// values that come before it, an equal value before it when its index is
/// lower; that count is where its index goes. A router's row is a few
/// hundred experts at most, so the count is short.
fn k_argsort<'ctx>(ctx: &'ctx Context, m: &Module<'ctx>) {
    device_fns(ctx, m);
    let k = K::kernel(ctx, m, "k_argsort");
    let row = k.lshr(k.gid(), k.c(5));
    let lane = k.lane();
    k.if_(k.ge(row, k.count()), |k| k.ret());
    let [i1, i2, i3] = k.dst_row(row);
    let n = k.ne(0, 0);
    let desc = k.eq(k.iparam(0), k.c(1));
    let base = k.at(
        k.tp(4),
        k.add(k.mul(i1, k.nb(4, 1)), k.add(k.mul(i2, k.nb(4, 2)), k.mul(i3, k.nb(4, 3)))),
    );
    k.for_(lane, n, k.c(32), |k, j| {
        let v = k.load_t(0, [j, i1, i2, i3]);
        let rank = k.var(k.c(0).into());
        k.for_(k.c(0), n, k.c(1), |k, i| {
            let u = k.load_t(0, [i, i1, i2, i3]);
            let first =
                k.sel_i(desc, k.fcmp(FloatPredicate::OGT, u, v), k.fcmp(FloatPredicate::OLT, u, v));
            let tie = k.land(k.fcmp(FloatPredicate::OEQ, u, v), k.lt(i, j));
            let before = k.lor(first, tie);
            let one = k.b.build_int_z_extend(before, k.i64t(), "").unwrap();
            k.set(rank, k.add(k.get_i(rank), one));
        });
        let at = k.at(base, k.mul(k.get_i(rank), k.nb(4, 0)));
        k.b.build_store(at, k.narrow(j)).unwrap().set_alignment(4).unwrap();
    });
    k.finish();
}

/// The threads of a `k_pick` block, the most the GPU allows: one block reads a
/// whole vocabulary, so its threads are all the reads in flight.
pub const PICK_THREADS: i64 = 1024;

/// Purpose: This function defines `k_pick`, the token pick
/// (`design/grammar-constraints.md`): for row `r` of the logits, src0
/// `[n_vocab, rows]` f32, dst[r], an i32, is the token with the largest logit
/// among those grammar state src1[r], an i64, allows. State `s`'s mask is row
/// src3[s], an i32, of src2: int 1 u32 words a row, bit `t % 32` of word
/// `t / 32` allowing token `t`; a state below 0 has row int 2, which allows
/// every token. Int 0 is `n_vocab`. Ties go to the lower id, as the host's pick does, and a row with
/// nothing allowed picks 0. One block of [`PICK_THREADS`] threads a row: each thread
/// takes every PICK_THREADS-th token, a warp's lanes trade their best by shuffles,
/// and thread 0 takes the warps' best from shared memory.
fn k_pick<'ctx>(ctx: &'ctx Context, m: &Module<'ctx>) {
    device_fns(ctx, m);
    let warps = PICK_THREADS / 32;
    let part_v = shared_array(m, ctx.f32_type(), warps, "pick_v");
    let part_i = shared_array(m, ctx.i32_type(), warps, "pick_i");
    let k = K::kernel(ctx, m, "k_pick");
    max_threads(ctx, m, k.func, PICK_THREADS);
    let row = k.block_id();
    k.if_(k.ge(row, k.count()), |k| k.ret());
    let (n, words) = (k.iparam(0), k.iparam(1));
    let logits = k.at(k.tp(0), k.mul(row, k.nb(0, 1)));
    let state = k.load(k.i64t(), k.at(k.tp(1), k.mul(row, k.c(8))), 8).into_int_value();
    let free = k.b.build_int_compare(IntPredicate::SLT, state, k.c(0), "").unwrap();
    let s = k.sel_i(free, k.c(0), state);
    let which = k.load(k.i32t(), k.at(k.tp(3), k.mul(s, k.c(4))), 4).into_int_value();
    let which = k.b.build_int_z_extend(which, k.i64t(), "").unwrap();
    let which = k.sel_i(free, k.iparam(2), which);
    let mask = k.at(k.tp(2), k.mul(which, k.mul(words, k.c(4))));
    let best = k.var_f(f64::NEG_INFINITY);
    let at = k.var(k.c32(-1).into());
    k.for_(k.tid(), n, k.c(PICK_THREADS), |k, t| {
        let word = k.ld_i32(mask, k.mul(k.lshr(t, k.c(5)), k.c(4)));
        let bit = k.and(k.lshr(word, k.narrow(k.and(t, k.c(31)))), k.c32(1));
        let allowed = k.b.build_int_compare(IntPredicate::NE, bit, k.c32(0), "").unwrap();
        pick_take(k, logits, t, allowed, best, at)
    });
    let (v, i) = k.warp_argmax(k.get_f(best), k.get_i32(at));
    let warp = k.lshr(k.tid(), k.c(5));
    k.if_(k.eq(k.lane(), k.c(0)), |k| {
        k.st_f(part_v, k.mul(warp, k.c(4)), v);
        k.st_i32(part_i, k.mul(warp, k.c(4)), i);
    });
    k.barrier();
    k.if_(k.ne_i(k.tid(), k.c(0)), |k| k.ret());
    let (mut bv, mut bi) = (k.f(part_v, k.c(0)), k.ld_i32(part_i, k.c(0)));
    for w in 1..warps {
        let v = k.f(part_v, k.c(w * 4));
        let i = k.ld_i32(part_i, k.c(w * 4));
        let take = k.better(v, i, bv, bi);
        bv = k.b.build_select(take, v, bv, "").unwrap().into_float_value();
        bi = k.sel_i(take, i, bi);
    }
    let none = k.b.build_int_compare(IntPredicate::SLT, bi, k.c32(0), "").unwrap();
    k.st_i32(k.tp(4), k.mul(row, k.c(4)), k.sel_i(none, k.c32(0), bi));
    k.finish();
}

/// Purpose: This function makes token `t` the thread's best so far, in `best`
/// and `at`, when `allowed` holds and its logit beats the best; ties keep the
/// lower id, which the thread saw first.
fn pick_take<'ctx>(
    k: &K<'_, 'ctx>,
    logits: PointerValue<'ctx>,
    t: IntValue<'ctx>,
    allowed: IntValue<'ctx>,
    best: PointerValue<'ctx>,
    at: PointerValue<'ctx>,
) {
    let x = k.f(logits, k.mul(t, k.c(4)));
    let take = k.land(allowed, k.fcmp(FloatPredicate::OGT, x, k.get_f(best)));
    let v = k.b.build_select(take, x, k.get_f(best), "").unwrap();
    k.set(best, v);
    k.set(at, k.sel_i(take, k.narrow(t), k.get_i32(at)));
}

/// Purpose: This function defines `k_sum_rows`: dst[0, r] = the sum of row r
/// of src0. One warp per row, each thread taking every 32nd value.
fn k_sum_rows<'ctx>(ctx: &'ctx Context, m: &Module<'ctx>) {
    device_fns(ctx, m);
    let k = K::kernel(ctx, m, "k_sum_rows");
    let row = k.lshr(k.gid(), k.c(5));
    let lane = k.lane();
    k.if_(k.ge(row, k.count()), |k| k.ret());
    let [i1, i2, i3] = k.dst_row(row);
    let sum = k.var_f(0.0);
    k.for_(lane, k.ne(0, 0), k.c(32), |k, j| {
        k.set(sum, k.fadd(k.get_f(sum), k.load_t(0, [j, i1, i2, i3])));
    });
    let total = k.warp_sum(k.get_f(sum));
    k.if_(k.eq(lane, k.c(0)), |k| k.store_t([k.c(0), i1, i2, i3], total));
    k.finish();
}

/// Purpose: This function defines `k_clamp`: dst = src0 held between f[0]
/// and f[1], as ggml's `MAX(MIN(x, max), min)`.
fn k_clamp<'ctx>(ctx: &'ctx Context, m: &Module<'ctx>) {
    device_fns(ctx, m);
    let k = K::kernel(ctx, m, "k_clamp");
    let g = k.gid();
    k.if_(k.ge(g, k.count()), |k| k.ret());
    let i = k.unflatten(g, 4);
    let x = k.load_t(0, i);
    let (lo, hi) = (k.fparam(0), k.fparam(1));
    let x = k.sel_f(k.fcmp(FloatPredicate::OLT, x, hi), x, hi);
    let x = k.sel_f(k.fcmp(FloatPredicate::OGT, x, lo), x, lo);
    k.store_t(i, x);
    k.finish();
}

/// Purpose: This function defines `k_unary`: dst = what int 0 names of each
/// value of src0, from [`unary`].
fn k_unary<'ctx>(ctx: &'ctx Context, m: &Module<'ctx>) {
    device_fns(ctx, m);
    let k = K::kernel(ctx, m, "k_unary");
    let g = k.gid();
    k.if_(k.ge(g, k.count()), |k| k.ret());
    let i = k.unflatten(g, 4);
    let x = k.load_t(0, i);
    let which = |k: &K<'_, 'ctx>, op: i64| k.eq(k.iparam(0), k.c(op));
    k.if_(which(&k, unary::RELU), |k| {
        let v = k.fmax(x, k.cf(0.0));
        k.store_t(i, v);
        k.ret();
    });
    k.if_(which(&k, unary::SQR), |k| {
        k.store_t(i, k.fmul(x, x));
        k.ret();
    });
    k.if_(which(&k, unary::SCALE), |k| {
        k.store_t(i, k.fadd(k.fmul(x, k.fparam(0)), k.fparam(1)));
        k.ret();
    });
    // SILU and SIGMOID: both divide by 1 + e^-x.
    let top = k.sel_f(which(&k, unary::SILU), x, k.cf(1.0));
    let neg = k.fsub(k.cf(0.0), x);
    k.store_t(i, k.fdiv(top, k.fadd(k.cf(1.0), k.exp(neg))));
    k.finish();
}

/// Purpose: This struct holds where a token's sequence has its state: the row
/// it is read from, below 0 for none, and the row it is written to.
struct Rows<'ctx> {
    from: IntValue<'ctx>,
    to: IntValue<'ctx>,
}

impl<'ctx> K<'_, 'ctx> {
    /// Purpose: This function reads token `t`'s rows of state from the step's
    /// input, whose address int 1 holds.
    fn state_rows(&self, t: IntValue<'ctx>) -> Rows<'ctx> {
        let at = self.mul(t, self.c(8));
        let pair = self.load(self.i32t().vec_type(2), self.iptr(1, at), 8).into_vector_value();
        let [from, to] = [0, 1]
            .map(|i| self.b.build_extract_element(pair, self.c32(i), "").unwrap().into_int_value());
        Rows { from: self.wide(from), to: self.wide(to) }
    }

    /// Purpose: This function walks a channel through the step's tokens, its
    /// state in `state`. Tokens next to each other that write one row are one
    /// sequence's: its first reads the state and its last writes it.
    ///
    /// Inputs:
    /// - `state`: the thread's values of the channel's state.
    /// - `at`: where those values are in row `row` of src0.
    /// - `token`: works token `t`, from `state` and into it.
    fn walk_tokens(
        &self,
        state: &[PointerValue<'ctx>],
        at: impl Fn(&Self, IntValue<'ctx>) -> Vec<PointerValue<'ctx>>,
        token: impl FnOnce(&Self, IntValue<'ctx>),
    ) {
        let save = |k: &Self, row: IntValue<'ctx>| {
            for (s, p) in state.iter().zip(at(k, row)) {
                k.st_f(p, k.c(0), k.get_f(*s));
            }
        };
        let row = self.var(self.c(-1).into());
        self.for_(self.c(0), self.ne(4, 1), self.c(1), |k, t| {
            let rows = k.state_rows(t);
            let held = k.get_i(row);
            k.if_(k.ne_i(rows.to, held), |k| {
                k.if_(k.ge(held, k.c(0)), |k| save(k, held));
                k.set(row, rows.to);
                k.if_else(
                    k.lt(rows.from, k.c(0)),
                    |k| {
                        for s in state {
                            k.set(*s, k.cf(0.0));
                        }
                    },
                    |k| {
                        for (s, p) in state.iter().zip(at(k, rows.from)) {
                            k.set(*s, k.f(p, k.c(0)));
                        }
                    },
                );
            });
            token(k, t);
        });
        let held = self.get_i(row);
        self.if_(self.ge(held, self.c(0)), |k| save(k, held));
    }

    /// `ln(1 + e^x)`: the larger of x and 0, plus `ln(1 + e)` for an e of at
    /// most 1, from the series of `2 atanh(e / (2 + e))`. The GPU's own
    /// logarithm loses most of its digits this close to 1.
    fn softplus(&self, x: FloatValue<'ctx>) -> FloatValue<'ctx> {
        let e = self.exp(self.fsub(self.cf(0.0), self.fabs(x)));
        let z = self.fdiv(e, self.fadd(e, self.cf(2.0)));
        let z2 = self.fmul(z, z);
        let mut sum = self.cf(2.0 / 13.0);
        for odd in [11.0, 9.0, 7.0, 5.0, 3.0, 1.0] {
            sum = self.fma(sum, z2, self.cf(2.0 / odd));
        }
        self.fma(sum, z, self.fmax(x, self.cf(0.0)))
    }
}

/// Purpose: This function defines `k_ssm_conv`, Mamba-2's convolution: each
/// channel's output at a token is the dot product of src2's four weights with
/// the channel's last three tokens and that one, of src1. src0 keeps those
/// three for each sequence, in its row. One thread a channel.
fn k_ssm_conv<'ctx>(ctx: &'ctx Context, m: &Module<'ctx>) {
    device_fns(ctx, m);
    let k = K::kernel(ctx, m, "k_ssm_conv");
    let c = k.gid();
    k.if_(k.ge(c, k.count()), |k| k.ret());
    let last = SSM_D_CONV - 1;
    let w = k.at(k.tp(2), k.mul(c, k.nb(2, 1)));
    let w: Vec<_> = (0..SSM_D_CONV).map(|j| k.f(w, k.c(4 * j))).collect();
    let seen: Vec<_> = (0..last).map(|_| k.var_f(0.0)).collect();
    let (x, y) = (k.at(k.tp(1), k.mul(c, k.c(4))), k.at(k.tp(4), k.mul(c, k.c(4))));
    let at = |k: &K<'_, 'ctx>, row: IntValue<'ctx>| {
        let own = k.add(k.mul(row, k.nb(0, 2)), k.mul(c, k.nb(0, 1)));
        (0..last).map(|j| k.at(k.tp(0), k.add(own, k.c(4 * j)))).collect()
    };
    k.walk_tokens(&seen, at, |k, t| {
        let now = k.f(x, k.mul(t, k.nb(1, 1)));
        let mut sum = k.fmul(now, w[last as usize]);
        for (s, w) in seen.iter().zip(&w) {
            sum = k.fma(k.get_f(*s), *w, sum);
        }
        k.st_f(y, k.mul(t, k.nb(4, 1)), sum);
        for j in 1..seen.len() {
            k.set(seen[j - 1], k.get_f(seen[j]));
        }
        k.set(seen[seen.len() - 1], now);
    });
    k.finish();
}

/// Purpose: This function defines `k_ssm_scan`, Mamba-2's state update. Each
/// channel of x has 128 values of state, which every token fades by its head's
/// `e^(dt A)` and adds `dt x B` to; the channel's output is their dot product
/// with C. src1 holds x, then B and C for each of int 0's groups of heads, src2
/// dt before its softplus, src3 A. One warp a channel, four values of state a
/// thread, held in registers from the sequence's first token to its last.
fn k_ssm_scan<'ctx>(ctx: &'ctx Context, m: &Module<'ctx>) {
    device_fns(ctx, m);
    let k = K::kernel(ctx, m, "k_ssm_scan");
    let c = k.lshr(k.gid(), k.c(5));
    let lane = k.lane();
    k.if_(k.ge(c, k.count()), |k| k.ret());
    let (d_inner, heads, groups) = (k.ne(4, 0), k.ne(2, 0), k.iparam(0));
    let head = k.udiv(c, k.udiv(d_inner, heads));
    let group = k.udiv(head, k.udiv(heads, groups));
    let a = k.f(k.tp(3), k.mul(head, k.c(4)));
    let mine = k.mul(lane, k.c(16));
    let b_at = k.add(k.mul(k.add(d_inner, k.mul(group, k.c(SSM_D_STATE))), k.c(4)), mine);
    let c_at = k.add(b_at, k.mul(groups, k.c(SSM_D_STATE * 4)));
    let state: Vec<_> = (0..SSM_D_STATE / 32).map(|_| k.var_f(0.0)).collect();
    let at = |k: &K<'_, 'ctx>, row: IntValue<'ctx>| {
        let own = k.add(k.mul(row, k.nb(0, 2)), k.add(k.mul(c, k.nb(0, 1)), mine));
        (0..SSM_D_STATE / 32).map(|j| k.at(k.tp(0), k.add(own, k.c(4 * j)))).collect()
    };
    k.walk_tokens(&state, at, |k, t| {
        let x = k.at(k.tp(1), k.mul(t, k.nb(1, 1)));
        let dt = k.at(k.tp(2), k.add(k.mul(t, k.nb(2, 1)), k.mul(head, k.c(4))));
        let dt = k.softplus(k.f(dt, k.c(0)));
        let fade = k.exp(k.fmul(dt, a));
        let x_dt = k.fmul(k.f(x, k.mul(c, k.c(4))), dt);
        let (b, c_) = (k.f4(x, b_at), k.f4(x, c_at));
        let mut sum = k.cf(0.0);
        for (j, s) in state.iter().enumerate() {
            let v = k.fma(k.get_f(*s), fade, k.fmul(b[j], x_dt));
            k.set(*s, v);
            sum = k.fma(v, c_[j], sum);
        }
        let y = k.warp_sum(sum);
        k.if_(k.eq(lane, k.c(0)), |k| {
            k.st_f(k.tp(4), k.add(k.mul(t, k.nb(4, 1)), k.mul(c, k.c(4))), y);
        });
    });
    k.finish();
}

/// Purpose: This function defines `k_mul_mat` for a step of one token: each
/// output is the dot product of a row of src0 and a column of src1, src0's
/// batch dimensions broadcast over src1's. One warp per output: thread `lane`
/// takes the row's 32-value chunks `lane`, `lane + 32` and so on. It runs a
/// `mul_mat` the `k_mul_mv` kernels cannot: rows that do not start where their
/// blocks read whole, or too few to fill a block.
fn k_mul_mat<'ctx>(ctx: &'ctx Context, m: &Module<'ctx>) {
    device_fns(ctx, m);
    let k = K::kernel(ctx, m, "k_mul_mat");
    let out = k.lshr(k.gid(), k.c(5));
    k.if_(k.ge(out, k.count()), |k| k.ret());
    let (i, w, x) = k.mv_place(out);
    let total = k.warp_dot(w, x);
    k.if_(k.eq(k.lane(), k.c(0)), |k| k.store_t(i, total));
    k.finish();
}

/// The `mul_mat` kernels for float weights and a step of one token that read
/// several rows at a time, NVIDIA's alone, by the rows a group of warps works and the warps of
/// a group, its slices, both fixed when the kernel is built so that its rows'
/// sums stay in registers. The plan picks one for each op, ints 3 and 4 of
/// the op (`infer::plan::mv_layout`), and the step runs it when the op's rows
/// all read whole and come in whole blocks, `k_mul_mat` when not.
pub const MV_KERNELS: [(&str, i64, i64); 6] = [
    ("k_mul_mv_r4s1", 4, 1),
    ("k_mul_mv_r4s2", 4, 2),
    ("k_mul_mv_r4s4", 4, 4),
    ("k_mul_mv_r8s1", 8, 1),
    ("k_mul_mv_r8s2", 8, 2),
    ("k_mul_mv_r8s4", 8, 4),
];

/// The warps of a `k_mul_mv` block: [`MV_WARPS`] / slices groups of rows,
/// each worked by `slices` warps.
pub const MV_WARPS: i64 = 4;

/// The `k_mul_mv_cols` kernels, `mul_mat` for a step of one token or a batch
/// step, by the columns each block multiplies at once: B tokens run the one of
/// the fewest columns that holds B, or several passes of the widest.
pub const MVC_KERNELS: [(&str, i64); 4] =
    [("k_mul_mv_c1", 1), ("k_mul_mv_c2", 2), ("k_mul_mv_c4", 4), ("k_mul_mv_c8", 8)];

/// The rows each warp of a `k_mul_mv_cols` block works, and its warps: a
/// block works `MVC_ROWS * MVC_WARPS` rows, and M must be a multiple of that.
pub const MVC_ROWS: i64 = 2;
pub const MVC_WARPS: i64 = 8;
/// The `k_mul_mv_cols` blocks a multiprocessor should hold at once, so that
/// some warps load the next weights while others multiply. At two, the kernel
/// of 8 columns spills a few registers and still runs faster on Qwen3 14B than
/// at one.
const MVC_BLOCKS_PER_SM: i64 = 2;

/// How many 32s a pass of `k_mul_mv_cols`'s loop over repacked weights takes.
const MVC_AHEAD: i64 = 1;

impl<'a, 'ctx> K<'a, 'ctx> {
    /// Purpose: This function finds output `out` of a `mul_mat`: its index in
    /// the destination, its row of src0, src0's batch dimensions broadcast over
    /// src1's, and its column of src1.
    fn mv_place(
        &self,
        out: IntValue<'ctx>,
    ) -> ([IntValue<'ctx>; 4], PointerValue<'ctx>, PointerValue<'ctx>) {
        let i = self.unflatten(out, 4);
        let b2 = self.udiv(i[2], self.udiv(self.ne(4, 2), self.ne(0, 2)));
        let b3 = self.udiv(i[3], self.udiv(self.ne(4, 3), self.ne(0, 3)));
        let w = self.at(
            self.tp(0),
            self.add(
                self.mul(i[0], self.nb(0, 1)),
                self.add(self.mul(b2, self.nb(0, 2)), self.mul(b3, self.nb(0, 3))),
            ),
        );
        let x = self.at(
            self.tp(1),
            self.add(
                self.mul(i[1], self.nb(1, 1)),
                self.add(self.mul(i[2], self.nb(1, 2)), self.mul(i[3], self.nb(1, 3))),
            ),
        );
        (i, w, x)
    }
}

/// Purpose: This function defines a `k_mul_mv` kernel, `mul_mat` for a step of
/// one token. A block of [`MV_WARPS`] warps works `MV_WARPS / slices` groups
/// of `rows` outputs next to each other of one column. A group's warps each
/// take every `slices`-th 1024 values of K, so a matrix of few rows, such as a
/// model's K and V projections, still has enough warps to fill the GPU;
/// within a warp each thread reads its chunks of the column once for all the
/// group's rows, whose weights' loads are in flight together, as
/// [`K::warp_dot_rows`] works them, and with more than one slice the warps'
/// sums meet in shared memory. The step runs it only on rows that all start
/// where their blocks read whole, M a multiple of the block's rows.
fn k_mul_mv<'ctx>(ctx: &'ctx Context, m: &Module<'ctx>, name: &str, rows: i64, slices: i64) {
    device_fns(ctx, m);
    let partial = shared_array(m, ctx.f32_type(), rows * MV_WARPS, &format!("{name}_part"));
    let k = K::kernel(ctx, m, name);
    let per_block = MV_WARPS / slices * rows;
    let block_first = k.mul(k.block_id(), k.c(per_block));
    // A whole block has the same rows, so it leaves together.
    k.if_(k.ge(block_first, k.count()), |k| k.ret());
    let warp = k.lshr(k.tid(), k.c(5));
    let group = k.udiv(warp, k.c(slices));
    let slice = k.urem(warp, k.c(slices));
    let first = k.add(block_first, k.mul(group, k.c(rows)));
    let (i, w, x) = k.mv_place(first);
    let ws: Vec<PointerValue> = (0..rows).map(|j| k.at(w, k.mul(k.c(j), k.nb(0, 1)))).collect();
    let sums = k.warp_dot_rows(&ws, x, slice, k.c(slices));
    if slices == 1 {
        // The warp has its rows' whole sums, and writes them.
        k.if_(k.eq(k.lane(), k.c(0)), |k| {
            for (j, s) in sums.iter().enumerate() {
                k.store_t([k.add(i[0], k.c(j as i64)), i[1], i[2], i[3]], *s);
            }
        });
        k.finish();
        return;
    }
    let four = k.c(4);
    k.if_(k.eq(k.lane(), k.c(0)), |k| {
        for (j, s) in sums.iter().enumerate() {
            let at = k.add(k.mul(warp, k.c(rows)), k.c(j as i64));
            k.st_f(partial, k.mul(at, four), *s);
        }
    });
    k.barrier();
    // Thread t gives row t % rows of group t / rows, adding up its slices'
    // sums.
    let t = k.tid();
    k.if_(k.lt(t, k.c(per_block)), |k| {
        let g = k.udiv(t, k.c(rows));
        let j = k.urem(t, k.c(rows));
        let mut total = k.cf(0.0);
        for sl in 0..slices {
            let w = k.add(k.mul(g, k.c(slices)), k.c(sl));
            let at = k.add(k.mul(w, k.c(rows)), j);
            total = k.fadd(total, k.f(partial, k.mul(at, four)));
        }
        let (i, _, _) = k.mv_place(k.add(block_first, t));
        k.store_t(i, total);
    });
    k.finish();
}

/// The words of a column's entry for 32 values, as `k_mul_mv_q8` writes it
/// for `k_mul_mv_cols`: the 32 values as signed bytes, four to a word, their
/// scale and sum as f32s, and the sums of the first and the last 16 bytes.
/// Twelve words, three pieces of 16 bytes. The entries of each 32 next to each
/// other, the 1024 values a warp reads at once, lie in three planes, each
/// one piece of every entry, so a warp's read of a piece is 512 bytes in a
/// row: read whole, an entry's 48 bytes a lane spread each read over three
/// times the cache lines.
pub const MVC_ENTRY: i64 = 12;

/// The bytes of a column's entries for each 1024 values of K.
pub const MVC_GROUP_BYTES: i64 = 32 * MVC_ENTRY * 4;

/// The weight types `k_mul_mv_cols` takes: the block types.
pub const MVC_TYPES: [i64; 9] = QUANTS;

/// Purpose: This function defines `k_mul_mv_q8`, which readies a batch step's
/// columns for `k_mul_mv_cols`: a thread to each 32 values of each column,
/// whose largest size sets the scale, each value becoming the nearest of -127
/// to 127 times it, as llama.cpp's `q8_1` does. It writes [`MVC_ENTRY`]
/// words for each at int 5, column after column, [`MVC_GROUP_BYTES`] for each
/// 1024 values. Int 7, the count, is the threads, `N * K / 32`; the columns are
/// f32, K a multiple of 32 and each column on 16 bytes.
fn k_mul_mv_q8<'ctx>(ctx: &'ctx Context, m: &Module<'ctx>) {
    device_fns(ctx, m);
    let k = K::kernel(ctx, m, "k_mul_mv_q8");
    let t = k.gid();
    k.if_(k.ge(t, k.count()), |k| k.ret());
    let chunks = k.udiv(k.ne(0, 0), k.c(32));
    let (c, chunk) = (k.udiv(t, chunks), k.urem(t, chunks));
    let src = k.at(k.tp(1), k.add(k.mul(c, k.nb(1, 1)), k.mul(chunk, k.c(128))));
    let x: Vec<FloatValue> = (0..8).flat_map(|i| k.f4(src, k.c(i * 16))).collect();
    let mut amax = k.cf(0.0);
    let mut total = k.cf(0.0);
    for v in &x {
        amax = k.fmax(amax, k.fabs(*v));
        total = k.fadd(total, *v);
    }
    let d = k.fdiv(amax, k.cf(127.0));
    let inv =
        k.sel_f(k.fcmp(FloatPredicate::OGT, amax, k.cf(0.0)), k.fdiv(k.cf(127.0), amax), k.cf(0.0));
    let f = k.f32t();
    let rint = k.intrinsic("llvm.rint.f32", f.fn_type(&[f.into()], false));
    let q: Vec<IntValue> = x
        .iter()
        .map(|v| {
            let r = k.callf(rint, &[k.fmul(*v, inv).into()]);
            k.b.build_float_to_signed_int(r, k.i32t(), "").unwrap()
        })
        .collect();
    let f2i = |v: FloatValue<'ctx>| k.b.build_bit_cast(v, k.i32t(), "").unwrap().into_int_value();
    let mut words = Vec::new();
    for four_q in q.chunks(4) {
        let mut w = k.and(four_q[0], k.c32(0xFF));
        for (b, v) in four_q.iter().enumerate().skip(1) {
            w = k.or(w, k.shl(k.and(*v, k.c32(0xFF)), k.c32(8 * b as i64)));
        }
        words.push(w);
    }
    let isum = |h: usize| q[h * 16..h * 16 + 16].iter().fold(k.c32(0), |a, v| k.add(a, *v));
    words.extend([f2i(d), f2i(total), isum(0), isum(1)]);
    let v4 = k.i32t().vec_type(4);
    let dst = mvc_entry_at(&k, c, chunk);
    for (i, part) in words.chunks(4).enumerate() {
        let mut v = v4.get_undef();
        for (j, w) in part.iter().enumerate() {
            v = k.b.build_insert_element(v, *w, k.c32(j as i64), "").unwrap();
        }
        let st = k.b.build_store(k.iptr(5, k.add(dst, k.c(i as i64 * 32 * 16))), v).unwrap();
        st.set_alignment(16).unwrap();
    }
    k.finish();
}

/// Purpose: This function gives where the first piece of column `c`'s entry
/// for its `chunk`-th 32 values lies, in bytes from int 5: its group of 32
/// entries' planes, then the entry's place in the first.
fn mvc_entry_at<'ctx>(k: &K<'_, 'ctx>, c: IntValue<'ctx>, chunk: IntValue<'ctx>) -> IntValue<'ctx> {
    let groups = k.udiv(k.add(k.ne(0, 0), k.c(1023)), k.c(1024));
    let group = k.add(k.mul(c, groups), k.udiv(chunk, k.c(32)));
    k.add(k.mul(group, k.c(MVC_GROUP_BYTES)), k.mul(k.urem(chunk, k.c(32)), k.c(16)))
}

/// The slots of the matmuls a `k_mul_mv_cols` launch works past its op's own.
pub const MVC_FOLLOWERS: [usize; 2] = [2, 3];

/// One of the matmuls a `k_mul_mv_cols` launch works.
struct Mat<'ctx> {
    w: PointerValue<'ctx>,
    ty: IntValue<'ctx>,
    row_bytes: IntValue<'ctx>,
    dst: PointerValue<'ctx>,
    col_bytes: IntValue<'ctx>,
    row_blocks: IntValue<'ctx>,
}

/// Purpose: This function defines a `k_mul_mv_cols` kernel, `mul_mat` for a
/// batch step of a few tokens: [`k_mul_mv`]'s warp of [`MVC_ROWS`] rows, for
/// `cols` columns at once. A block of [`MVC_WARPS`] warps works `MVC_ROWS *
/// MVC_WARPS` rows next to each other; block `b` works rows `b % row_blocks`
/// and columns `cols * (b / row_blocks)` on. Each warp decodes each 32 of its
/// rows' quants once and multiplies them by every column in `dp4a`s
/// ([`K::dot32_rows_cols_q8`]), the columns as `k_mul_mv_q8` left them at int
/// 5, read straight from there: a block's warps read the same entries, so
/// they come from L1. Staged in shared memory instead, each 1024 values of K
/// behind a barrier, the columns kept a block's warps in step, none loading
/// weights while the others multiplied, and the kernel ran at a third of the
/// weights' bandwidth. Int 7, the count, is the blocks. The weights are a
/// block type of [`QUANTS`], M a multiple of the block's rows, every row
/// reads whole, and the destination is packed f32s.
///
/// One launch works up to three matmuls of the same columns, such as a layer's
/// q, k and v, since starting and ending a launch takes as long as reading a
/// small matrix. Sources 2 and 3, which a matmul has none of, are the second's
/// and third's weights, 0 for none; each one's `ne[2]` is its destination's
/// address and its `ne[3]` the bytes from one of its columns to the next. The
/// blocks of each come after those of the one before.
fn k_mul_mv_cols<'ctx>(ctx: &'ctx Context, m: &Module<'ctx>, name: &str, cols: i64) {
    device_fns(ctx, m);
    let k = K::kernel(ctx, m, name);
    max_threads(ctx, m, k.func, 32 * MVC_WARPS);
    min_blocks(ctx, m, k.func, MVC_BLOCKS_PER_SM);
    k.if_(k.ge(k.block_id(), k.count()), |k| k.ret());
    let per_block = MVC_ROWS * MVC_WARPS;
    let n_cols = k.ne(4, 1);
    let passes = k.udiv(k.add(n_cols, k.c(cols - 1)), k.c(cols));
    // The matmul this block works: the op's own, or past its blocks the next
    // one's that reads the same columns.
    let mut mat = Mat {
        w: k.tp(0),
        ty: k.ty(0),
        row_bytes: k.nb(0, 1),
        dst: k.tp(4),
        col_bytes: k.nb(4, 1),
        row_blocks: k.udiv(k.ne(4, 0), k.c(per_block)),
    };
    let mut block = k.block_id();
    let mut before = k.mul(mat.row_blocks, passes);
    for slot in MVC_FOLLOWERS {
        let there = k.b.build_ptr_to_int(k.tp(slot), k.i64t(), "").unwrap();
        let past = k.land(k.ne_i(there, k.c(0)), k.ge(k.block_id(), before));
        let dst = k.b.build_int_to_ptr(k.ne(slot, 2), k.tp(4).get_type(), "").unwrap();
        let next = Mat {
            w: k.tp(slot),
            ty: k.ty(slot),
            row_bytes: k.nb(slot, 1),
            dst,
            col_bytes: k.ne(slot, 3),
            row_blocks: k.udiv(k.ne(slot, 1), k.c(per_block)),
        };
        block = k.sel_i(past, k.sub(k.block_id(), before), block);
        before = k.add(before, k.mul(next.row_blocks, passes));
        mat = Mat {
            w: k.sel_p(past, next.w, mat.w),
            ty: k.sel_i(past, next.ty, mat.ty),
            row_bytes: k.sel_i(past, next.row_bytes, mat.row_bytes),
            dst: k.sel_p(past, next.dst, mat.dst),
            col_bytes: k.sel_i(past, next.col_bytes, mat.col_bytes),
            row_blocks: k.sel_i(past, next.row_blocks, mat.row_blocks),
        };
    }
    let rb = k.urem(block, mat.row_blocks);
    let c0 = k.mul(k.udiv(block, mat.row_blocks), k.c(cols));
    let warp = k.lshr(k.tid(), k.c(5));
    let r0 = k.add(k.mul(rb, k.c(per_block)), k.mul(warp, k.c(MVC_ROWS)));
    let ws: Vec<PointerValue> =
        (0..MVC_ROWS).map(|j| k.at(mat.w, k.mul(k.add(r0, k.c(j)), mat.row_bytes))).collect();
    let live: Vec<IntValue> = (0..cols).map(|c| k.lt(k.add(c0, k.c(c)), n_cols)).collect();
    let lane = k.lane();
    let k_n = k.ne(0, 0);
    let wt = mat.ty;
    let sums: Vec<Vec<PointerValue>> =
        (0..cols).map(|_| (0..MVC_ROWS).map(|_| k.var_f(0.0)).collect()).collect();
    let v4 = k.i32t().vec_type(4);
    // Column `c`'s entry for the 32 values from `k0`.
    let entry = |k: &K<'_, 'ctx>, c: usize, k0: IntValue<'ctx>| -> Vec<IntValue<'ctx>> {
        // A column past the batch reads the last one, and is not kept.
        let col = k.min(k.add(c0, k.c(c as i64)), k.sub(n_cols, k.c(1)));
        let at = mvc_entry_at(k, col, k.udiv(k0, k.c(32)));
        (0..3)
            .flat_map(|i| {
                let v = k.load(v4, k.iptr(5, k.add(at, k.c(i * 32 * 16))), 16).into_vector_value();
                (0..4).map(move |w| {
                    k.b.build_extract_element(v, k.c32(w), "").unwrap().into_int_value()
                })
            })
            .collect()
    };
    for t in STAGED {
        k.if_(k.eq(wt, k.c(t)), |k| {
            let xs: Vec<PointerValue> = (0..cols)
                .map(|c| {
                    let col = k.min(k.add(c0, k.c(c)), k.sub(n_cols, k.c(1)));
                    k.iptr(5, mvc_entry_at(k, col, lane))
                })
                .collect();
            k.add_repacked(t, &ws, &xs, &sums);
        });
    }
    let plain = k.land(k.ne_i(wt, k.c(T_Q4_K_R)), k.ne_i(wt, k.c(T_Q6_K_R)));
    k.if_(plain, |k| {
        k.for_(k.mul(lane, k.c(32)), k_n, k.c(32 * 32), |k, k0| {
            let d = k.dot32_rows_cols_q8(&ws, wt, &entry, cols as usize, k0);
            for (col, dc) in sums.iter().zip(d) {
                for (s, d) in col.iter().zip(dc) {
                    k.set(*s, k.fadd(k.get_f(*s), d));
                }
            }
        });
    });
    for (c, col) in sums.iter().enumerate() {
        let totals: Vec<FloatValue> = col.iter().map(|s| k.warp_sum(k.get_f(*s))).collect();
        k.if_(k.land(live[c], k.eq(lane, k.c(0))), |k| {
            for (j, v) in totals.iter().enumerate() {
                let row = k.mul(k.add(r0, k.c(j as i64)), k.c(4));
                let col = k.mul(k.add(c0, k.c(c as i64)), mat.col_bytes);
                k.st_f(mat.dst, k.add(col, row), *v);
            }
        });
    }
    k.finish();
}

/// Purpose: This function defines `k_mul_mat_id` for a step of one token:
/// mul_mat_id(as [K, M, E], b [K, B, T], ids [U, T]) → dst [M, U, T]. Output
/// `(r, u, t)` is the dot product of row `r` of expert `ids[u, t]` and column
/// `u % B` of token `t` of b: the experts' up and gate projections read the
/// token's one column for every expert it picked, and their down projection
/// reads the column its own expert wrote. One warp per output, as
/// `k_mul_mat`; only the experts a token picked are read.
fn k_mul_mat_id<'ctx>(ctx: &'ctx Context, m: &Module<'ctx>) {
    device_fns(ctx, m);
    let k = K::kernel(ctx, m, "k_mul_mat_id");
    let out = k.lshr(k.gid(), k.c(5));
    k.if_(k.ge(out, k.count()), |k| k.ret());
    let i = k.unflatten(out, 4);
    let e = k.index_t(2, i[1], i[2]);
    let w = k.expert_row(i[0], e);
    let col = k.urem(i[1], k.ne(1, 1));
    let x = k.at(k.tp(1), k.add(k.mul(col, k.nb(1, 1)), k.mul(i[2], k.nb(1, 2))));
    let total = k.warp_dot(w, x);
    k.if_(k.eq(k.lane(), k.c(0)), |k| {
        k.store_t(i, total);
        // The warp of a pick's first row counts it.
        k.if_(k.eq(i[0], k.c(0)), |k| k.count_picks(e, k.c(1)));
    });
    k.finish();
}

impl<'a, 'ctx> K<'a, 'ctx> {
    /// Purpose: This function gives the dot product of a row of src0's type
    /// and a column of src1's, `ne(0, 0)` long, worked by one warp: thread
    /// `lane` takes the 32-value chunks `lane`, `lane + 32` and so on, and the
    /// warp adds up their sums.
    ///
    /// Inputs:
    /// - `w`: the row's first byte.
    /// - `x`: the column's first byte.
    ///
    /// Outputs: the dot product, given to every thread of the warp.
    fn warp_dot(&self, w: PointerValue<'ctx>, x: PointerValue<'ctx>) -> FloatValue<'ctx> {
        let lane = self.lane();
        let k_n = self.ne(0, 0);
        let (wt, xt, wnb, xnb) = (self.ty(0), self.ty(1), self.nb(0, 0), self.nb(1, 0));
        let sum = self.var_f(0.0);
        self.if_else(
            self.row_ok(w, wt),
            |k| {
                k.for_(k.mul(lane, k.c(32)), k_n, k.c(32 * 32), |k, k0| {
                    let len = k.min(k.sub(k_n, k0), k.c(32));
                    let d = k.dot32(w, wt, wnb, x, xnb, xt, k0, len);
                    k.set(sum, k.fadd(k.get_f(sum), d));
                });
            },
            |k| {
                // A row that does not start where its blocks can be read whole:
                // one value at a time.
                k.for_(lane, k_n, k.c(32), |k, kk| {
                    let a = k.elem_at(w, wnb, wt, kk);
                    let b = k.float_at(x, xnb, xt, kk);
                    k.set(sum, k.fma(a, b, k.get_f(sum)));
                });
            },
        );
        self.warp_sum(self.get_f(sum))
    }

    /// Purpose: This function gives the dot products of several rows of
    /// src0's type, of one alignment [`K::row_ok`] accepts, with one column of
    /// src1's, worked by one warp as [`K::warp_dot`] works one: each thread
    /// reads a chunk of the column once for every row.
    ///
    /// Inputs:
    /// - `ws`: the rows' first bytes.
    /// - `x`: the column's first byte.
    /// - `slice`, `slices`: the warp takes every `slices`-th 1024 values of
    ///   the rows from the `slice`-th, so that several warps can share them.
    ///
    /// Outputs: a dot product for each row, over the warp's values, given to
    /// every thread of the warp.
    fn warp_dot_rows(
        &self,
        ws: &[PointerValue<'ctx>],
        x: PointerValue<'ctx>,
        slice: IntValue<'ctx>,
        slices: IntValue<'ctx>,
    ) -> Vec<FloatValue<'ctx>> {
        let lane = self.lane();
        let k_n = self.ne(0, 0);
        let (wt, xt, wnb, xnb) = (self.ty(0), self.ty(1), self.nb(0, 0), self.nb(1, 0));
        let sums: Vec<PointerValue> = ws.iter().map(|_| self.var_f(0.0)).collect();
        let start = self.add(self.mul(lane, self.c(32)), self.mul(slice, self.c(32 * 32)));
        self.for_(start, k_n, self.mul(self.c(32 * 32), slices), |k, k0| {
            let len = k.min(k.sub(k_n, k0), k.c(32));
            let d = k.dot32_rows(&[], ws, wt, wnb, x, xnb, xt, k0, len);
            for (s, d) in sums.iter().zip(d) {
                k.set(*s, k.fadd(k.get_f(*s), d));
            }
        });
        sums.iter().map(|s| self.warp_sum(self.get_f(*s))).collect()
    }

    /// Purpose: This function multiplies one tile: 32 rows of src0 by 32
    /// columns of src1, over all `ne(0, 0)` values of K, by a block of two
    /// warps. For every 32 values of K, warp 0 decodes the tile's weights into
    /// `sa`, a row per thread, and warp 1 copies the tile's columns into `sb`,
    /// a column per thread; then each thread adds up sixteen outputs: row
    /// `lane`, and columns `16 * warp` to `16 * warp + 15`. Rows in shared
    /// memory are 33 floats apart, so the 32 threads of a warp reading down a
    /// column touch 32 different banks.
    ///
    /// Inputs:
    /// - `sa`, `sb`: the block's two shared tiles.
    /// - `mine`: this thread's row of weights, in warp 0, or its column, in
    ///   warp 1: its first byte.
    /// - `have`: whether the tile has that row or column; one it lacks reads
    ///   as zeros.
    /// - `stage`: for q6_K_r weights, where the block copies each 256 values of
    ///   the tile's raw rows together ([`K::stage_rows`]), the tile's first row,
    ///   the rows there are and the tile's first row's number.
    ///
    /// Outputs: the sixteen sums, as locals.
    fn mm_tile(
        &self,
        sa: PointerValue<'ctx>,
        sb: PointerValue<'ctx>,
        mine: PointerValue<'ctx>,
        have: IntValue<'ctx>,
        stage: (PointerValue<'ctx>, PointerValue<'ctx>, IntValue<'ctx>, IntValue<'ctx>),
    ) -> Vec<PointerValue<'ctx>> {
        let (tq, w_base, w_rows, r0) = stage;
        let stride = TILE + 1;
        let lane = self.lane();
        let warp = self.udiv(self.tid(), self.c(32));
        let is_w = self.eq(warp, self.c(0));
        let k_n = self.ne(0, 0);
        let (wt, xt, wnb, xnb) = (self.ty(0), self.ty(1), self.nb(0, 0), self.nb(1, 0));
        // Where this thread writes its 32 values: its row of sa or of sb.
        let mine_row = self.mul(lane, self.c(stride * 4));
        let acc: Vec<PointerValue> = (0..16).map(|_| self.var_f(0.0)).collect();
        let col0 = self.mul(warp, self.c(16));
        let f4 = self.c(4);
        let is_r = self.lor(self.eq(wt, self.c(T_Q6_K_R)), self.eq(wt, self.c(T_Q4_K_R)));
        self.for_(self.c(0), k_n, self.c(TILE), |k, k0| {
            let len = k.min(k.sub(k_n, k0), k.c(TILE));
            k.if_(k.land(is_r, k.eq(k.urem(k0, k.c(256)), k.c(0))), |k| {
                k.stage_any(wt, tq, w_base, w_rows, r0, k.udiv(k0, k.c(256)), TILE, MM_BLOCK);
                k.barrier();
            });
            let put = |k: &K<'_, 'ctx>, base: PointerValue<'ctx>, vals: &[FloatValue<'ctx>]| {
                let row = k.at(base, mine_row);
                for (l, v) in vals.iter().enumerate() {
                    k.st_f(row, k.c(l as i64 * 4), *v);
                }
            };
            k.if_else(
                have,
                |k| {
                    k.if_else(
                        is_w,
                        |k| {
                            k.if_else(
                                is_r,
                                |k| {
                                    let v = k.staged32(wt, tq, lane, k0);
                                    put(k, sa, &v);
                                },
                                |k| {
                                    k.if_else(
                                        k.row_ok(mine, wt),
                                        |k| {
                                            let v = k.decode32(mine, wt, wnb, k0, len);
                                            put(k, sa, &v);
                                        },
                                        |k| {
                                            // A row that does not start where its
                                            // blocks can be read whole: one value at a
                                            // time.
                                            let v: Vec<FloatValue> = (0..32)
                                                .map(|l| {
                                                    let out = k.var_f(0.0);
                                                    let at = k.add(k0, k.c(l));
                                                    k.if_(k.lt(k.c(l), len), |k| {
                                                        k.set(out, k.elem_at(mine, wnb, wt, at))
                                                    });
                                                    k.get_f(out)
                                                })
                                                .collect();
                                            put(k, sa, &v);
                                        },
                                    );
                                },
                            );
                        },
                        |k| {
                            let v = k.load32(mine, xnb, xt, k0, len);
                            put(k, sb, &v);
                        },
                    )
                },
                |k| {
                    let zero = vec![k.cf(0.0); 32];
                    k.if_else(is_w, |k| put(k, sa, &zero), |k| put(k, sb, &zero));
                },
            );
            k.barrier();
            k.for_(k.c(0), k.c(TILE), k.c(1), |k, kk| {
                let a = k.f(sa, k.mul(k.add(k.mul(lane, k.c(stride)), kk), f4));
                for (j, v) in acc.iter().enumerate() {
                    let col = k.add(col0, k.c(j as i64));
                    let bv = k.f(sb, k.mul(k.add(k.mul(col, k.c(stride)), kk), f4));
                    k.set(*v, k.fma(a, bv, k.get_f(*v)));
                }
            });
            k.barrier();
        });
        acc
    }
}

/// Purpose: This function tells NVIDIA's compiler the most threads a block of
/// kernel `f` has (`maxntid`), so it keeps the kernel's registers few enough
/// for a block that large to launch.
fn max_threads<'ctx>(ctx: &'ctx Context, m: &Module<'ctx>, f: FunctionValue<'ctx>, n: i64) {
    let node = ctx.metadata_node(&[
        f.as_global_value().as_pointer_value().into(),
        ctx.metadata_string("maxntidx").into(),
        ctx.i32_type().const_int(n as u64, false).into(),
    ]);
    m.add_global_metadata("nvvm.annotations", &node).expect("named metadata");
}

/// Purpose: This function tells NVIDIA's compiler how many blocks of kernel
/// `f` should fit on a multiprocessor at once (`minctasm`), so it keeps the
/// kernel's registers few enough for that many.
fn min_blocks<'ctx>(ctx: &'ctx Context, m: &Module<'ctx>, f: FunctionValue<'ctx>, n: i64) {
    let node = ctx.metadata_node(&[
        f.as_global_value().as_pointer_value().into(),
        ctx.metadata_string("minctasm").into(),
        ctx.i32_type().const_int(n as u64, false).into(),
    ]);
    m.add_global_metadata("nvvm.annotations", &node).expect("named metadata");
}

/// Purpose: This function adds a shared array of `n` values of type `ty` to
/// the module, for one kernel's blocks.
fn shared_array<'ctx>(
    m: &Module<'ctx>,
    ty: impl BasicType<'ctx>,
    n: i64,
    name: &str,
) -> PointerValue<'ctx> {
    let ty = ty.array_type(n as u32);
    let g = m.add_global(ty, Some(AddressSpace::from(SHARED)), name);
    g.set_linkage(Linkage::Internal);
    g.set_initializer(&ty.get_undef());
    g.set_alignment(16);
    g.as_pointer_value()
}

/// Purpose: This function defines `k_mul_mm`, `mul_mat` for a step of more
/// than one token. One block of two warps computes a tile of 32 rows of src0
/// by 32 columns of src1, as [`K::mm_tile`] says.
fn k_mul_mm<'ctx>(ctx: &'ctx Context, m: &Module<'ctx>) {
    device_fns(ctx, m);
    let sa = shared_array(m, ctx.f32_type(), TILE * (TILE + 1), "mm_a");
    let sb = shared_array(m, ctx.f32_type(), TILE * (TILE + 1), "mm_b");
    let tq = shared_array(m, ctx.i32_type(), TILE * TC_Q_ROW / 4, "mm_q");
    let k = K::kernel(ctx, m, "k_mul_mm");
    let item = k.block_id();
    // A whole block has the same tile, so it leaves together.
    k.if_(k.ge(item, k.count()), |k| k.ret());
    let lane = k.lane();
    let is_w = k.eq(k.udiv(k.tid(), k.c(32)), k.c(0));
    let col0 = k.mul(k.udiv(k.tid(), k.c(32)), k.c(16));
    let rows = k.ne(4, 0);
    let n = k.ne(4, 1);
    let row_tiles = k.udiv(k.add(rows, k.c(TILE - 1)), k.c(TILE));
    let col_tiles = k.udiv(k.add(n, k.c(TILE - 1)), k.c(TILE));
    let r0 = k.mul(k.urem(item, row_tiles), k.c(TILE));
    let rest = k.udiv(item, row_tiles);
    let c0 = k.mul(k.urem(rest, col_tiles), k.c(TILE));
    let rest = k.udiv(rest, col_tiles);
    let i2 = k.urem(rest, k.ne(4, 2));
    let i3 = k.udiv(rest, k.ne(4, 2));
    let b2 = k.udiv(i2, k.udiv(k.ne(4, 2), k.ne(0, 2)));
    let b3 = k.udiv(i3, k.udiv(k.ne(4, 3), k.ne(0, 3)));
    // This thread's row of weights, or its column, when the tile has it.
    let mine = k.add(k.sel_i(is_w, r0, c0), lane);
    let have = k.lt(mine, k.sel_i(is_w, rows, n));
    let w = k.at(
        k.tp(0),
        k.add(k.mul(mine, k.nb(0, 1)), k.add(k.mul(b2, k.nb(0, 2)), k.mul(b3, k.nb(0, 3)))),
    );
    let x = k.at(
        k.tp(1),
        k.add(k.mul(mine, k.nb(1, 1)), k.add(k.mul(i2, k.nb(1, 2)), k.mul(i3, k.nb(1, 3)))),
    );
    let p = k.b.build_select(is_w, w, x, "").unwrap().into_pointer_value();
    let w0 = k.at(
        k.tp(0),
        k.add(k.mul(r0, k.nb(0, 1)), k.add(k.mul(b2, k.nb(0, 2)), k.mul(b3, k.nb(0, 3)))),
    );
    let acc = k.mm_tile(sa, sb, p, have, (tq, w0, rows, r0));
    // Neighboring threads write neighboring rows, which sit side by side in dst.
    let r = k.add(r0, lane);
    k.if_(k.lt(r, rows), |k| {
        for (j, v) in acc.iter().enumerate() {
            let c = k.add(c0, k.add(col0, k.c(j as i64)));
            k.if_(k.lt(c, n), |k| k.store_t([r, c, i2, i3], k.get_f(*v)));
        }
    });
    k.finish();
}

/// The rows of weights and the tokens one block of [`k_mul_mm_tc`] multiplies,
/// and its threads.
pub const TC_TILE: i64 = 64;
/// A row of a q6_K_r tile's raw bytes in shared memory, for 256 values: 128
/// of low nibbles, 64 of high bits, 16 of scales and 2 of the factor, and
/// enough more that eight rows' same words are in eight different banks.
const TC_Q_ROW: i64 = 240;
pub const TC_THREADS: i64 = 128;
/// A tile's rows in shared memory are this many f16 values apart: 32 for K
/// and 8 more, so a row starts on 16 bytes and the eight rows a fragment load
/// reads start in eight different groups of banks.
const TC_ROW: i64 = 40;

/// A tile of [`TC_TILE`] rows of weights by as many columns that
/// [`K::tc_tile`] multiplies, as one thread of its block sees it.
struct TcTile<'ctx> {
    /// The block's rows and columns in f16, in shared memory.
    shared: (PointerValue<'ctx>, PointerValue<'ctx>),
    /// The tile's first row, and its number.
    w_base: PointerValue<'ctx>,
    r0: IntValue<'ctx>,
    /// The column this thread reads, where [`K::tc_column`] gives it one.
    x: PointerValue<'ctx>,
    /// The columns the tile has; more than [`TC_TILE`] is all of them.
    cols: IntValue<'ctx>,
}

impl<'ctx> K<'_, 'ctx> {
    /// The first row and the first column, in a [`TcTile`], of the 32 by 32
    /// this thread's warp multiplies.
    fn tc_corner(&self) -> (IntValue<'ctx>, IntValue<'ctx>) {
        let warp = self.lshr(self.tid(), self.c(5));
        let half = self.c(TC_TILE / 32);
        (self.mul(self.urem(warp, half), self.c(32)), self.mul(self.udiv(warp, half), self.c(32)))
    }
    /// The column of a [`TcTile`] this thread reads: the block's second half
    /// reads one each, and for the first, which reads rows, it is below 0.
    fn tc_column(&self) -> IntValue<'ctx> {
        self.sub(self.tid(), self.c(TC_TILE))
    }
    /// Purpose: This function multiplies one tile on the tensor cores, over all
    /// `ne(0, 0)` values of K, by a block of [`TC_THREADS`]. For every 32
    /// values of K, the block's first threads each decode one row of weights, of
    /// any type `k_mul_mm` reads, and its last each read one column, into shared
    /// memory as f16; then each warp multiplies its 32 by 32 of the tile with
    /// `mma.sync.m16n8k16`, two by four of them per 16 values of K, leaving out
    /// each 8 columns the tile has none of.
    ///
    /// Outputs: the thread's 32 sums, as locals: for each 16 rows of the warp's
    /// and each 8 columns, rows `lane / 4` and `lane / 4 + 8` by columns
    /// `2 * (lane % 4)` and the one after it.
    fn tc_tile(&self, tile: &TcTile<'ctx>) -> Vec<PointerValue<'ctx>> {
        let k = self;
        let TcTile { shared: (sa, sb), w_base, r0, x, cols } = *tile;
        let h16 = k.ctx.f16_type();
        let (tid, lane, rows) = (k.tid(), k.lane(), k.ne(4, 0));
        let w = k.at(w_base, k.mul(tid, k.nb(0, 1)));
        let has_row = k.land(k.lt(tid, k.c(TC_TILE)), k.lt(k.add(r0, tid), rows));
        let column = k.tc_column();
        let has_column = k.land(k.ge(column, k.c(0)), k.lt(column, cols));
        let k_n = k.ne(0, 0);
        let (wt, xt, wnb, xnb) = (k.ty(0), k.ty(1), k.nb(0, 0), k.nb(1, 0));
        let row_b = TC_ROW * 2;
        let (wm, wn) = k.tc_corner();
        let g = k.lshr(lane, k.c(2));
        let tg = k.and(lane, k.c(3));
        let acc: Vec<PointerValue> = (0..32).map(|_| k.var_f(0.0)).collect();
        let half2 = h16.vec_type(2);
        let half8 = h16.vec_type(8);
        let f32t = k.f32t();
        let mma_ty = k.ctx.struct_type(&[f32t.into(); 4], false).fn_type(
            &[
                half2.into(),
                half2.into(),
                half2.into(),
                half2.into(),
                half2.into(),
                half2.into(),
                f32t.into(),
                f32t.into(),
                f32t.into(),
                f32t.into(),
            ],
            false,
        );
        let mma = k.intrinsic("llvm.nvvm.mma.m16n8k16.row.col.f32.f32", mma_ty);
        // Two f16 values of a shared tile: row `row`, from value `kk` of K.
        let ld2 =
            |k: &K<'_, 'ctx>, base: PointerValue<'ctx>, row: IntValue<'ctx>, kk: IntValue<'ctx>| {
                let off = k.add(k.mul(row, k.c(row_b)), k.mul(kk, k.c(2)));
                k.load(half2, k.at(base, off), 4)
            };
        // Writes a thread's 32 values to its row of a shared tile, as f16, eight
        // to a 16-byte store.
        let put = |k: &K<'_, 'ctx>,
                   base: PointerValue<'ctx>,
                   row: IntValue<'ctx>,
                   vals: &[FloatValue<'ctx>]| {
            let at = k.at(base, k.mul(row, k.c(row_b)));
            for (q, eight) in vals.chunks(8).enumerate() {
                let mut v = half8.get_undef();
                for (x, f) in eight.iter().enumerate() {
                    let h = k.b.build_float_trunc(*f, h16, "").unwrap();
                    v = k.b.build_insert_element(v, h, k.c32(x as i64), "").unwrap();
                }
                let st = k.b.build_store(k.at(at, k.c(q as i64 * 16)), v).unwrap();
                st.set_alignment(16).unwrap();
            }
        };
        k.for_(k.c(0), k_n, k.c(32), |k, k0| {
            let len = k.min(k.sub(k_n, k0), k.c(32));
            k.if_(has_row, |k| {
                let vals: Vec<PointerValue> = (0..32).map(|_| k.var_f(0.0)).collect();
                k.if_else(
                    k.row_ok(w, wt),
                    |k| {
                        for (v, d) in vals.iter().zip(k.decode32(w, wt, wnb, k0, len)) {
                            k.set(*v, d);
                        }
                    },
                    |k| {
                        for (l, v) in vals.iter().enumerate() {
                            let l = k.c(l as i64);
                            k.if_(k.lt(l, len), |k| k.set(*v, k.elem_at(w, wnb, wt, k.add(k0, l))));
                        }
                    },
                );
                let vals: Vec<FloatValue> = vals.iter().map(|v| k.get_f(*v)).collect();
                put(k, sa, tid, &vals);
            });
            k.if_(has_column, |k| put(k, sb, column, &k.load32(x, xnb, xt, k0, len)));
            k.barrier();
            for kk in [0i64, 16] {
                let lo = k.add(k.c(kk), k.mul(tg, k.c(2)));
                let hi = k.add(lo, k.c(8));
                let a: Vec<[BasicValueEnum; 4]> = (0..2i64)
                    .map(|mt| {
                        let r = k.add(k.add(wm, k.c(mt * 16)), g);
                        let r8 = k.add(r, k.c(8));
                        [
                            ld2(k, sa, r, lo),
                            ld2(k, sa, r8, lo),
                            ld2(k, sa, r, hi),
                            ld2(k, sa, r8, hi),
                        ]
                    })
                    .collect();
                for nt in 0..4i64 {
                    let first = k.add(wn, k.c(nt * 8));
                    k.if_(k.lt(first, cols), |k| {
                        let c = k.add(first, g);
                        let b = [ld2(k, sb, c, lo), ld2(k, sb, c, hi)];
                        for mt in 0..2usize {
                            let cs = &acc[(mt * 4 + nt as usize) * 4..][..4];
                            let mut args: Vec<BasicMetadataValueEnum> =
                                a[mt].iter().map(|v| (*v).into()).collect();
                            args.extend(b.iter().map(|v| BasicMetadataValueEnum::from(*v)));
                            args.extend(
                                cs.iter().map(|p| BasicMetadataValueEnum::from(k.get_f(*p))),
                            );
                            let r = k.b.build_call(mma, &args, "").unwrap();
                            let r = match r.try_as_basic_value() {
                                inkwell::values::ValueKind::Basic(v) => v.into_struct_value(),
                                inkwell::values::ValueKind::Instruction(_) => {
                                    unreachable!("mma returns four floats")
                                }
                            };
                            for (x, p) in cs.iter().enumerate() {
                                let v =
                                    k.b.build_extract_value(r, x as u32, "")
                                        .unwrap()
                                        .into_float_value();
                                k.set(*p, v);
                            }
                        }
                    });
                }
            }
            k.barrier();
        });
        acc
    }
}

/// The weights [`K::block_tile`] multiplies: ggml's types whose block is 32
/// values with one scale, and what each adds to a value to keep it unsigned.
pub const BLOCKS_OF_32: [(i64, i64); 4] = [(T_Q4_0, 8), (T_Q4_1, 0), (T_Q5_0, 16), (T_Q8_0, 128)];

/// A row or a column of [`K::block_tile`] in shared memory, for 32 values of K:
/// the values as bytes; then a row's scale and the amount its values are
/// lowered by, or a column's scale, its bytes' sum and its values'. 48 bytes put
/// eight rows' same words in different banks.
const BLOCK_ROW: i64 = 48;

/// A tile of [`TC_TILE`] rows of [`BLOCKS_OF_32`] by as many rounded columns that
/// [`K::block_tile`] multiplies, as one thread of its block sees it.
struct BlockTile<'ctx> {
    /// The block's rows and columns, in shared memory.
    shared: (PointerValue<'ctx>, PointerValue<'ctx>),
    /// The tile's first row, and its number.
    w_base: PointerValue<'ctx>,
    r0: IntValue<'ctx>,
    /// Which column `k_mul_mv_q8` rounded this thread reads, where
    /// [`K::tc_column`] gives it one.
    column: IntValue<'ctx>,
    /// The columns the tile has; more than [`TC_TILE`] is all of them.
    cols: IntValue<'ctx>,
}

impl<'ctx> K<'_, 'ctx> {
    /// Purpose: This function unpacks a block of 32 values of one of
    /// [`BLOCKS_OF_32`].
    ///
    /// Inputs:
    /// - `row`: the row's first byte.
    /// - `t`: the type.
    /// - `chunk`: the block's place in the row.
    ///
    /// Outputs: the values, unsigned, four to a word; their scale, and the
    /// amount each is lowered by once scaled.
    fn block_bytes(
        &self,
        row: PointerValue<'ctx>,
        t: i64,
        chunk: IntValue<'ctx>,
    ) -> ([IntValue<'ctx>; 8], FloatValue<'ctx>, FloatValue<'ctx>) {
        // A block's bytes, and where its values start.
        let (size, values) = match t {
            T_Q4_0 => (18, 2),
            T_Q4_1 => (20, 4),
            T_Q5_0 => (22, 6),
            T_Q8_0 => (34, 2),
            _ => unreachable!("not a block of 32"),
        };
        let block = self.at(row, self.mul(chunk, self.c(size)));
        // Blocks start on 2 bytes.
        let half = |at: i64| {
            let v = self.load(self.ctx.i16_type(), self.at(block, self.c(at)), 2);
            self.b.build_int_z_extend(v.into_int_value(), self.i32t(), "").unwrap()
        };
        let word = |at: i64| self.or(half(at), self.shl(half(at + 2), self.c32(16)));
        let scale = self.h(block, self.c(0));
        let zero = self.cf(0.0);
        if t == T_Q8_0 {
            // Flipping a signed byte's top bit adds 128.
            let flip =
                |i: i64| self.b.build_xor(word(values + i * 4), self.c32(0x8080_8080), "").unwrap();
            return ([0, 1, 2, 3, 4, 5, 6, 7].map(flip), scale, zero);
        }
        // The low nibbles are the first 16 values, the high the rest.
        let packed = [0, 1, 2, 3].map(|i| word(values + i * 4));
        let mut out = [0, 1, 2, 3, 4, 5, 6, 7].map(|i: usize| {
            let nibbles = self.lshr(packed[i % 4], self.c32(i as i64 / 4 * 4));
            self.and(nibbles, self.c32(0x0F0F_0F0F))
        });
        if t == T_Q4_1 {
            return (out, scale, self.fsub(zero, self.h(block, self.c(2))));
        }
        if t == T_Q5_0 {
            // Each value's fifth bit, in order: four at a time, spread to bytes.
            let bits = word(2);
            for (i, v) in out.iter_mut().enumerate() {
                let four = self.and(self.lshr(bits, self.c32(i as i64 * 4)), self.c32(0xF));
                let spread = self.and(self.mul(four, self.c32(0x0020_4081)), self.c32(0x0101_0101));
                *v = self.or(*v, self.shl(spread, self.c32(4)));
            }
        }
        (out, scale, zero)
    }
    /// Purpose: This function multiplies one tile of [`BLOCKS_OF_32`] in bytes on the
    /// tensor cores, over all `ne(0, 0)` values of K, a multiple of 32, by a
    /// block of [`TC_THREADS`]; the columns are those `k_mul_mv_q8` rounded, at
    /// int 5. It goes 32 values of K at a time, one block of a row, as
    /// [`K::tc_tile`] does: half the threads each unpack a row's, the others
    /// each copy a column's, then each warp multiplies its 32 by 32 with
    /// `mma.sync.m16n8k32`, whose whole sums take one scale for the block.
    /// Nothing is loaded ahead, as [`k_mul_mm_q8`] does, so it takes half its
    /// registers and more blocks run at once.
    ///
    /// Outputs: the thread's 32 sums, as [`K::tc_tile`] gives them.
    fn block_tile(&self, tile: &BlockTile<'ctx>) -> Vec<PointerValue<'ctx>> {
        let k = self;
        let BlockTile { shared: (sa, sb), w_base, r0, column, cols } = *tile;
        let (i32t, tid) = (k.i32t(), k.tid());
        let row = k.at(w_base, k.mul(tid, k.nb(0, 1)));
        let has_row = k.land(k.lt(tid, k.c(TC_TILE)), k.lt(k.add(r0, tid), k.ne(4, 0)));
        let place = k.tc_column();
        let has_column = k.land(k.ge(place, k.c(0)), k.lt(place, cols));
        let (wm, wn) = k.tc_corner();
        let g = k.lshr(k.lane(), k.c(2));
        let tg = k.and(k.lane(), k.c(3));
        let acc: Vec<PointerValue> = (0..32).map(|_| k.var_f(0.0)).collect();
        let ps = [BasicMetadataTypeEnum::from(i32t); 10];
        let ty = k.ctx.struct_type(&[i32t.into(); 4], false).fn_type(&ps, false);
        let mma = k.intrinsic("llvm.nvvm.mma.m16n8k32.row.col.u8.s8", ty);
        let store4 =
            |k: &K<'_, 'ctx>, to: PointerValue<'ctx>, at: i64, words: &[IntValue<'ctx>]| {
                let mut v = i32t.vec_type(4).get_undef();
                for (i, w) in words.iter().enumerate() {
                    v = k.b.build_insert_element(v, *w, k.c32(i as i64), "").unwrap();
                }
                k.b.build_store(k.at(to, k.c(at)), v).unwrap().set_alignment(16).unwrap();
            };
        let a_row = |k: &K<'_, 'ctx>, r: IntValue<'ctx>| k.at(sa, k.mul(r, k.c(BLOCK_ROW)));
        let a_column = |k: &K<'_, 'ctx>, c: IntValue<'ctx>| k.at(sb, k.mul(c, k.c(BLOCK_ROW)));
        let word = |k: &K<'_, 'ctx>, p: PointerValue<'ctx>, at: i64| {
            k.ld_i32(p, k.add(k.mul(tg, k.c(4)), k.c(at)))
        };
        let multiply = |k: &K<'_, 'ctx>, t: i64, bias: i64| {
            k.for_(k.c(0), k.ne(0, 0), k.c(32), |k, k0| {
                let chunk = k.lshr(k0, k.c(5));
                k.if_(has_row, |k| {
                    let to = a_row(k, tid);
                    let (values, scale, low) = k.block_bytes(row, t, chunk);
                    store4(k, to, 0, &values[..4]);
                    store4(k, to, 16, &values[4..]);
                    k.st_f(to, k.c(32), scale);
                    if t == T_Q4_1 {
                        k.st_f(to, k.c(36), low);
                    }
                });
                k.if_(has_column, |k| {
                    let from = k.iptr(5, mvc_entry_at(k, column, chunk));
                    let to = a_column(k, place);
                    let [first, second, sums] =
                        [0, 512, 1024].map(|plane| k.words4(from, k.c(plane)));
                    store4(k, to, 0, &first);
                    store4(k, to, 16, &second);
                    let sum = k.add(sums[2], sums[3]);
                    store4(k, to, 32, &[sums[0], sum, sums[1]]);
                });
                k.barrier();
                let rows: Vec<_> =
                    (0..4i64).map(|i| a_row(k, k.add(k.add(wm, k.c(i * 8)), g))).collect();
                let quants: Vec<_> =
                    rows.iter().map(|r| [word(k, *r, 0), word(k, *r, 16)]).collect();
                let scales: Vec<_> =
                    rows.iter().map(|r| (k.f(*r, k.c(32)), k.f(*r, k.c(36)))).collect();
                for nt in 0..4i64 {
                    let first = k.add(wn, k.c(nt * 8));
                    k.if_(k.lt(first, cols), |k| {
                        let held = a_column(k, k.add(first, g));
                        let x = [word(k, held, 0), word(k, held, 16)];
                        let heads = [0, 1].map(|right| {
                            let c = a_column(k, k.add(k.add(first, k.c(right)), k.mul(tg, k.c(2))));
                            let added = k.mul(k.ld_i32(c, k.c(36)), k.c32(bias));
                            (k.f(c, k.c(32)), added, k.f(c, k.c(40)))
                        });
                        for mt in 0..2usize {
                            let (a, b) = (quants[mt * 2], quants[mt * 2 + 1]);
                            let zero = k.c32(0);
                            let parts =
                                [a[0], b[0], a[1], b[1], x[0], x[1], zero, zero, zero, zero];
                            let args = parts.map(BasicMetadataValueEnum::from);
                            let r = match k
                                .b
                                .build_call(mma, &args, "")
                                .unwrap()
                                .try_as_basic_value()
                            {
                                inkwell::values::ValueKind::Basic(v) => v.into_struct_value(),
                                inkwell::values::ValueKind::Instruction(_) => {
                                    unreachable!("mma returns four sums")
                                }
                            };
                            for i in 0..4usize {
                                let sum = k.b.build_extract_value(r, i as u32, "").unwrap();
                                let (d, added, total) = heads[i % 2];
                                let (scale, low) = scales[mt * 2 + i / 2];
                                let v = k.itof(k.sub(sum.into_int_value(), added));
                                let at = acc[(mt * 4 + nt as usize) * 4 + i];
                                let mut value = k.fma(v, k.fmul(scale, d), k.get_f(at));
                                if t == T_Q4_1 {
                                    value = k.fma(k.fmul(low, k.cf(-1.0)), total, value);
                                }
                                k.set(at, value);
                            }
                        }
                    });
                }
                k.barrier();
            });
        };
        // A loop for each type, so that none asks the type as it goes.
        for (t, bias) in BLOCKS_OF_32 {
            k.if_(k.eq(k.ty(0), k.c(t)), |k| multiply(k, t, bias));
        }
        acc
    }
}

/// Purpose: This function adds the shared rows and columns of a kernel whose
/// blocks multiply a [`TcTile`], or with `bytes` a [`BlockTile`].
fn tc_shared<'ctx>(
    ctx: &'ctx Context,
    m: &Module<'ctx>,
    name: &str,
    bytes: bool,
) -> (PointerValue<'ctx>, PointerValue<'ctx>) {
    let row_bytes = if bytes { BLOCK_ROW } else { TC_ROW * 2 };
    let words = TC_TILE * row_bytes / 4;
    let array = |part: &str| shared_array(m, ctx.i32_type(), words, &format!("{name}_{part}"));
    (array("rows"), array("columns"))
}

/// Purpose: This function defines `k_mul_mm_tc`, `mul_mat` for a step of many
/// tokens on the tensor cores: `k_mul_mm`'s op, as cuBLAS computes a prompt's
/// matmuls, in f16 with f32 sums. One block of four warps per tile of
/// [`TC_TILE`] rows of src0 by [`TC_TILE`] columns of src1, multiplied as
/// [`K::tc_tile`] says. `k_mul_mm_blocks`, with `bytes`, does it as
/// [`K::block_tile`] says instead, for [`BLOCKS_OF_32`] of two dimensions.
fn k_mul_mm_tc<'ctx>(ctx: &'ctx Context, m: &Module<'ctx>, name: &str, bytes: bool) {
    device_fns(ctx, m);
    let (sa, sb) = tc_shared(ctx, m, name, bytes);
    let k = K::kernel(ctx, m, name);
    let item = k.block_id();
    k.if_(k.ge(item, k.count()), |k| k.ret());
    let lane = k.lane();
    let rows = k.ne(4, 0);
    let n = k.ne(4, 1);
    let tile = k.c(TC_TILE);
    let row_tiles = k.udiv(k.add(rows, k.c(TC_TILE - 1)), tile);
    let col_tiles = k.udiv(k.add(n, k.c(TC_TILE - 1)), tile);
    let r0 = k.mul(k.urem(item, row_tiles), tile);
    let rest = k.udiv(item, row_tiles);
    let c0 = k.mul(k.urem(rest, col_tiles), tile);
    let rest = k.udiv(rest, col_tiles);
    let i2 = k.urem(rest, k.ne(4, 2));
    let i3 = k.udiv(rest, k.ne(4, 2));
    let b2 = k.udiv(i2, k.udiv(k.ne(4, 2), k.ne(0, 2)));
    let b3 = k.udiv(i3, k.udiv(k.ne(4, 3), k.ne(0, 3)));
    let mine = k.add(c0, k.tc_column());
    let x = k.at(
        k.tp(1),
        k.add(k.mul(mine, k.nb(1, 1)), k.add(k.mul(i2, k.nb(1, 2)), k.mul(i3, k.nb(1, 3)))),
    );
    let w_base = k.at(
        k.tp(0),
        k.add(k.mul(r0, k.nb(0, 1)), k.add(k.mul(b2, k.nb(0, 2)), k.mul(b3, k.nb(0, 3)))),
    );
    let (wm, wn) = k.tc_corner();
    let g = k.lshr(lane, k.c(2));
    let tg = k.and(lane, k.c(3));
    let cols = k.sub(n, c0);
    let acc = if bytes {
        k.block_tile(&BlockTile { shared: (sa, sb), w_base, r0, column: mine, cols })
    } else {
        k.tc_tile(&TcTile { shared: (sa, sb), w_base, r0, x, cols })
    };
    // Each sum's place: rows g and g + 8 of a 16-row tile, columns 2 tg and
    // 2 tg + 1 of an 8-column one.
    for mt in 0..2i64 {
        for nt in 0..4i64 {
            for x in 0..4i64 {
                let r = k.add(k.add(r0, k.add(wm, k.c(mt * 16 + (x / 2) * 8))), g);
                let c = k.add(k.add(c0, k.add(wn, k.c(nt * 8 + x % 2))), k.mul(tg, k.c(2)));
                let v = k.get_f(acc[((mt * 4 + nt) * 4 + x) as usize]);
                k.if_(k.land(k.lt(r, rows), k.lt(c, n)), |k| k.store_t([r, c, i2, i3], v));
            }
        }
    }
    k.finish();
}

/// The rows of weights and the tokens one block of [`k_mul_mm_q8`] multiplies,
/// each a multiple of 32, and its threads, a warp for each 32 by 32.
pub const MMQ_ROWS: i64 = 64;
pub const MMQ_COLS: i64 = 64;
pub const MMQ_THREADS: i64 = MMQ_ROWS / 32 * MMQ_COLS;
/// The blocks of [`k_mul_mm_q8`] a multiprocessor should hold at once.
const MMQ_BLOCKS_PER_SM: i64 = 2;

/// One copy a thread of [`k_mul_mm_q8`] makes for each 256 values of K.
struct Piece<'ctx> {
    /// Whether the tile has it.
    ok: IntValue<'ctx>,
    /// Where it is for the first 256 values, and where it goes.
    from: PointerValue<'ctx>,
    to: PointerValue<'ctx>,
    /// The bytes to the next 256 values' piece, and more to skip every four.
    step: i64,
    jump: i64,
    /// Its 32-bit words, or 0 for 16 bits.
    words: u32,
}

impl<'ctx> Piece<'ctx> {
    fn ty(&self, k: &K<'_, 'ctx>) -> BasicTypeEnum<'ctx> {
        match self.words {
            0 => k.ctx.i16_type().into(),
            n => k.i32t().vec_type(n).into(),
        }
    }
    fn align(&self) -> u32 {
        self.words.max(1) * 4 / if self.words == 0 { 2 } else { 1 }
    }
}

/// The bytes of a column in [`k_mul_mm_q8`]'s shared memory: its entries for
/// 256 values, plane by plane as `k_mul_mv_q8` left them, and 16 more, so eight
/// columns' same words are in eight different banks.
const MMQ_X_ROW: i64 = 400;

/// Purpose: This function defines `k_mul_mm_q8`, `mul_mat` for a step of many
/// tokens on the tensor cores in bytes: a block for every [`MMQ_ROWS`] rows by
/// [`MMQ_COLS`] tokens, for repacked weights and columns `k_mul_mv_q8` rounded,
/// at int 5. `mma` multiplies u8 by
/// s8 at four times the rate it does f16 with f32 sums.
///
/// For every 256 values of K a block copies its tile's raw rows and its
/// columns' entries into shared memory, and each thread unpacks the fragments
/// it multiplies from there: value `j` of 32 and value `j + 16` share a byte,
/// and those are the two halves of a thread's fragment, so one word gives
/// both. Each 32 values' sums are whole numbers, scaled once by the row's scale
/// and the column's; a `q6_K_r` row has a scale for each 16, so it takes two
/// `mma`s of 16. For K a multiple of 256 and a packed f32 destination of two
/// dimensions: the step checks.
fn k_mul_mm_q8<'ctx>(ctx: &'ctx Context, m: &Module<'ctx>) {
    device_fns(ctx, m);
    let i32t = ctx.i32_type();
    let tq = shared_array(m, i32t, MMQ_ROWS * TC_Q_ROW / 4, "mmq_w");
    let tx = shared_array(m, i32t, MMQ_COLS * MMQ_X_ROW / 4, "mmq_x");
    let k = K::kernel(ctx, m, "k_mul_mm_q8");
    max_threads(ctx, m, k.func, MMQ_THREADS);
    min_blocks(ctx, m, k.func, MMQ_BLOCKS_PER_SM);
    let item = k.block_id();
    k.if_(k.ge(item, k.count()), |k| k.ret());
    let (tid, lane) = (k.tid(), k.lane());
    let warp = k.lshr(tid, k.c(5));
    let (rows, n) = (k.ne(4, 0), k.ne(4, 1));
    // Blocks next to each other share rows of weights, so one reads them from
    // VRAM and the rest find them in L2.
    let col_tiles = k.udiv(k.add(n, k.c(MMQ_COLS - 1)), k.c(MMQ_COLS));
    let c0 = k.mul(k.urem(item, col_tiles), k.c(MMQ_COLS));
    let r0 = k.mul(k.udiv(item, col_tiles), k.c(MMQ_ROWS));
    let wt = k.ty(0);
    // The warp's 32 by 32 of the tile, and the thread's place in a fragment.
    let wm = k.mul(k.urem(warp, k.c(MMQ_ROWS / 32)), k.c(32));
    let wn = k.mul(k.udiv(warp, k.c(MMQ_ROWS / 32)), k.c(32));
    let g = k.lshr(lane, k.c(2));
    let tg = k.and(lane, k.c(3));
    let tg4 = k.mul(tg, k.c(4));
    let acc: Vec<PointerValue> = (0..32).map(|_| k.var_f(0.0)).collect();
    // The weights' rows this thread holds, which are also its outputs' rows, and
    // the columns: those it holds, and its outputs'.
    let my_rows: Vec<PointerValue> =
        (0..4).map(|i| k.at(tq, k.mul(k.add(k.add(wm, k.c(i * 8)), g), k.c(TC_Q_ROW)))).collect();
    let column = |c: IntValue<'ctx>| k.at(tx, k.mul(c, k.c(MMQ_X_ROW)));
    let held: Vec<PointerValue> =
        (0..4).map(|nt| column(k.add(k.add(wn, k.c(nt * 8)), g))).collect();
    let mine: Vec<PointerValue> = (0..8)
        .map(|i| column(k.add(k.add(wn, k.c((i / 2) * 8 + i % 2)), k.mul(tg, k.c(2)))))
        .collect();
    let mma = |of: i64| {
        let (a, b) = if of == 32 { (4, 2) } else { (2, 1) };
        let ps = vec![BasicMetadataTypeEnum::from(i32t); a + b + 4];
        let ty = ctx.struct_type(&[i32t.into(); 4], false).fn_type(&ps, false);
        k.intrinsic(&format!("llvm.nvvm.mma.m16n8k{of}.row.col.u8.s8"), ty)
    };
    let (mma32, mma16) = (mma(32), mma(16));
    let multiply = |k: &K<'_, 'ctx>, f: FunctionValue<'ctx>, parts: &[IntValue<'ctx>]| {
        let zero = k.c32(0);
        let args: Vec<BasicMetadataValueEnum> =
            parts.iter().copied().chain([zero; 4]).map(Into::into).collect();
        let r = match k.b.build_call(f, &args, "").unwrap().try_as_basic_value() {
            inkwell::values::ValueKind::Basic(v) => v.into_struct_value(),
            inkwell::values::ValueKind::Instruction(_) => unreachable!("mma returns four sums"),
        };
        [0, 1, 2, 3].map(|x| k.b.build_extract_value(r, x, "").unwrap().into_int_value())
    };
    let f32_of =
        |k: &K<'_, 'ctx>, v| k.b.build_bit_cast(v, k.f32t(), "").unwrap().into_float_value();
    for t in STAGED {
        k.if_(k.eq(wt, k.c(t)), |k| {
            let pieces = k.tile_pieces(t, (tq, tx), (r0, c0));
            let held_pieces: Vec<PointerValue> =
                pieces.iter().map(|p| k.var(p.ty(k).const_zero())).collect();
            let blocks = k.udiv(k.ne(0, 0), k.c(256));
            k.load_pieces(&pieces, k.c(0), &held_pieces);
            k.for_(k.c(0), blocks, k.c(1), |k, blk| {
                k.store_pieces(&pieces, &held_pieces);
                k.barrier();
                // The next 256 values' loads run behind this 256's arithmetic.
                let next = k.min(k.add(blk, k.c(1)), k.sub(blocks, k.c(1)));
                k.load_pieces(&pieces, next, &held_pieces);
                let nibbles = k.c32(0x0F0F_0F0F);
                let heads: Vec<_> = my_rows.iter().map(|r| k.words4(*r, k.c(128))).collect();
                for j in 0..8i64 {
                    let word = |p: PointerValue<'ctx>, at: i64| k.ld_i32(p, k.add(tg4, k.c(at)));
                    // Each row's two words of quants, u8 each.
                    let quants: Vec<[IntValue; 2]> = my_rows
                        .iter()
                        .map(|r| {
                            let lo = word(*r, j * 16);
                            let pair = [k.and(lo, nibbles), k.and(k.lshr(lo, k.c32(4)), nibbles)];
                            if t == T_Q4_K_R {
                                return pair;
                            }
                            let at = k.add(k.c(128 + j * 8), k.mul(k.and(tg, k.c(1)), k.c(4)));
                            let hi = k.ld_i32(*r, at);
                            let shift = k.narrow(k.mul(k.lshr(tg, k.c(1)), k.c(2)));
                            let hi = k.lshr(hi, shift);
                            let top = |v| k.shl(k.and(v, k.c32(0x0303_0303)), k.c32(4));
                            [k.or(pair[0], top(hi)), k.or(pair[1], top(k.lshr(hi, k.c32(4))))]
                        })
                        .collect();
                    let xs: Vec<[IntValue; 2]> =
                        held.iter().map(|c| [word(*c, j * 16), word(*c, 128 + j * 16)]).collect();
                    let cols: Vec<[IntValue; 4]> =
                        mine.iter().map(|c| k.words4(*c, k.c(256 + j * 16))).collect();
                    let scales: Vec<[FloatValue; 2]> = my_rows
                        .iter()
                        .zip(&heads)
                        .map(|(r, h)| {
                            if t == T_Q4_K_R {
                                let first = k.lt(k.c(j), k.c(4));
                                let (s, low) = k.q4kr_scales(*h, k.c32(8 * (j % 4)), first);
                                return [s, low];
                            }
                            let d = k.h(*r, k.c(208));
                            [0, 1].map(|b| k.fmul(d, k.itof(k.s8(*r, k.c(192 + j * 2 + b)))))
                        })
                        .collect();
                    for mt in 0..2usize {
                        let (a, b) = (quants[mt * 2], quants[mt * 2 + 1]);
                        for nt in 0..4usize {
                            let x = xs[nt];
                            let halves = if t == T_Q4_K_R {
                                vec![multiply(k, mma32, &[a[0], b[0], a[1], b[1], x[0], x[1]])]
                            } else {
                                vec![
                                    multiply(k, mma16, &[a[0], b[0], x[0]]),
                                    multiply(k, mma16, &[a[1], b[1], x[1]]),
                                ]
                            };
                            for i in 0..4usize {
                                let [s0, s1] = scales[mt * 2 + i / 2];
                                let col = cols[nt * 2 + i % 2];
                                let d = f32_of(k, col[0]);
                                let at = acc[(mt * 4 + nt) * 4 + i];
                                let mut sum = k.get_f(at);
                                if t == T_Q4_K_R {
                                    sum = k.fma(k.itof(halves[0][i]), k.fmul(s0, d), sum);
                                    let low = k.fmul(s1, k.cf(-1.0));
                                    sum = k.fma(low, f32_of(k, col[1]), sum);
                                } else {
                                    for (h, s) in [s0, s1].into_iter().enumerate() {
                                        let bias = k.shl(col[2 + h], k.c32(5));
                                        let v = k.itof(k.sub(halves[h][i], bias));
                                        sum = k.fma(v, k.fmul(s, d), sum);
                                    }
                                }
                                k.set(at, sum);
                            }
                        }
                    }
                }
                k.barrier();
            });
        });
    }
    for mt in 0..2i64 {
        for nt in 0..4i64 {
            for x in 0..4i64 {
                let r = k.add(k.add(r0, k.add(wm, k.c(mt * 16 + (x / 2) * 8))), g);
                let c = k.add(k.add(c0, k.add(wn, k.c(nt * 8 + x % 2))), k.mul(tg, k.c(2)));
                let v = k.get_f(acc[((mt * 4 + nt) * 4 + x) as usize]);
                k.if_(k.land(k.lt(r, rows), k.lt(c, n)), |k| {
                    let at = k.add(k.mul(c, k.nb(4, 1)), k.mul(r, k.c(4)));
                    k.st_f(k.tp(4), at, v)
                });
            }
        }
    }
    k.finish();
}

/// The query tokens one block of [`k_flash_attn_tc`] attends for, sixteen to
/// each of its four warps, and the cache cells it reads at a time.
pub const FAT_TOKENS: i64 = 64;
/// The most pieces a step cuts the cache into for [`k_flash_attn_tc`].
pub const FAT_PIECES: i64 = 5;
/// The blocks of [`k_flash_attn_tc`] that fit on a multiprocessor, by their
/// registers, and how many cells' work starting a block and joining its piece
/// costs: measured with `time_attention_rounds`.
pub const FAT_BLOCKS_PER_SM: i64 = 2;
pub const FAT_START_CELLS: i64 = 350;
pub const FAT_THREADS: i64 = 128;
const FAT_CELLS: i64 = 64;
/// Its shared rows: a cell's keys, 128 values and 8 more, and a value's 64
/// cells and 8 more, in f16, so rows start on 16 bytes in different banks.
const FAT_K_ROW: i64 = 136;
const FAT_V_ROW: i64 = 72;
/// And every eight value rows are this many f16 values further on. A thread
/// writes eight rows at once, so a warp's writes are eight rows apart, which
/// without it is the same bank for all of them.
const FAT_V_SKEW: i64 = 8;
/// Every value row and its skew.
const FAT_V_SIZE: i64 = FA_MAX_HEAD * FAT_V_ROW + FA_MAX_HEAD / 8 * FAT_V_SKEW;

/// Purpose: This function defines `k_flash_attn_tc`, flash_attn_ext for a step
/// of many tokens on the tensor cores, the way FlashAttention-2 computes it.
/// One block of four warps per query head and [`FAT_TOKENS`] tokens; each warp
/// owns sixteen of them, their queries scaled and held as f16 fragments in
/// registers. For every [`FAT_CELLS`] cells the block loads their keys into
/// shared memory and their values turned on their side, so each value's cells
/// sit together; then each warp works out its sixteen tokens' scores with
/// `mma.sync.m16n8k16`, moves each token's running softmax on by them in
/// registers, and multiplies the weights by the values with `mma.sync` again,
/// the scores' fragments read as the weights' without going through shared
/// memory. For an f16 cache packed along each cell, its rows on 16 bytes, and
/// heads a multiple of 16 values wide, at most 128, keys and values alike;
/// [`k_flash_attn_tile`] runs any other.
///
/// The step may cut the cache into pieces, at most [`FAT_PIECES`], with a block
/// for each of every head and tile, so that the blocks fill the GPU evenly.
/// Each then leaves a partial softmax at int 5, as [`k_attn_part`] does.
///
/// Moving data in and out of shared memory costs as much as the arithmetic, so
/// keys, queries and values are laid out for each thread's pieces to lie side by
/// side: it reads them 16 bytes at a time rather than 4.
///
/// `head` is the width the kernel is built for, or `None` for any.
/// `k_flash_attn_tc_128` takes a tenth less time than the general kernel.
fn k_flash_attn_tc<'ctx>(ctx: &'ctx Context, m: &Module<'ctx>, name: &str, head: Option<i64>) {
    device_fns(ctx, m);
    let h16 = ctx.f16_type();
    let sk = shared_array(m, h16, FAT_CELLS * FAT_K_ROW, &format!("{name}_k"));
    let svt = shared_array(m, h16, FAT_V_SIZE, &format!("{name}_v"));
    let k = K::kernel(ctx, m, name);
    // Where value `e` of the head starts in `svt`, in bytes.
    let value_row = |k: &K<'_, 'ctx>, e: IntValue<'ctx>| {
        let skew = k.mul(k.lshr(e, k.c(3)), k.c(FAT_V_SKEW * 2));
        k.add(k.mul(e, k.c(FAT_V_ROW * 2)), skew)
    };
    let item = k.block_id();
    k.if_(k.ge(item, k.count()), |k| k.ret());
    let tid = k.tid();
    let warp = k.udiv(tid, k.c(32));
    let lane = k.lane();
    let g = k.lshr(lane, k.c(2));
    let tg = k.and(lane, k.c(3));
    let tokens = k.ne(0, 1);
    let tiles = k.udiv(k.add(tokens, k.c(FAT_TOKENS - 1)), k.c(FAT_TOKENS));
    // The count says how many pieces the step cut the cache into.
    let whole = k.mul(k.ne(0, 2), tiles);
    let (cuts, piece) = (k.udiv(k.count(), whole), k.udiv(item, whole));
    let item = k.urem(item, whole);
    let h = k.udiv(item, tiles);
    let t0 = k.add(k.mul(k.urem(item, tiles), k.c(FAT_TOKENS)), k.mul(warp, k.c(16)));
    // This thread's two tokens: rows g and g + 8 of its warp's sixteen.
    let ta = k.add(t0, g);
    let tb = k.add(ta, k.c(8));
    let (live_a, live_b) = (k.lt(ta, tokens), k.lt(tb, tokens));
    let d = head.map_or_else(|| k.ne(0, 0), |d| k.c(d));
    let cells_at =
        k.b.build_int_to_ptr(k.iparam(6), k.ctx.ptr_type(AddressSpace::from(GLOBAL)), "").unwrap();
    let cells = k.load(k.i64t(), cells_at, 8).into_int_value();
    let n_kv = k.min(k.ne(1, 1), cells);
    let hkv = k.udiv(h, k.udiv(k.ne(0, 2), k.ne(1, 2)));
    // This piece's cells, whole passes of them.
    let passes_all = k.udiv(k.add(n_kv, k.c(FAT_CELLS - 1)), k.c(FAT_CELLS));
    let each = k.udiv(k.add(passes_all, k.sub(cuts, k.c(1))), cuts);
    let first_cell = k.mul(k.mul(piece, each), k.c(FAT_CELLS));
    let end_cell = k.min(k.add(first_cell, k.mul(each, k.c(FAT_CELLS))), n_kv);
    let scale = k.fparam(0);
    let half2 = h16.vec_type(2);
    let half8 = h16.vec_type(8);
    let f32t = k.f32t();
    let pack =
        |k: &K<'_, 'ctx>, a: FloatValue<'ctx>, b: FloatValue<'ctx>| -> BasicValueEnum<'ctx> {
            let v = half2.get_undef();
            let v = k
                .b
                .build_insert_element(v, k.b.build_float_trunc(a, h16, "").unwrap(), k.c32(0), "")
                .unwrap();
            k.b.build_insert_element(v, k.b.build_float_trunc(b, h16, "").unwrap(), k.c32(1), "")
                .unwrap()
                .into()
        };
    // The warp's queries, scaled, as A fragments. A dot product may take its
    // values in any order, so thread tg takes the 32 from 32 tg on, four for each
    // `mma`, and reads a key's in wide loads.
    let ksteps = (FA_MAX_HEAD / 16) as usize;
    let qval = |k: &K<'_, 'ctx>, t: IntValue<'ctx>, live: IntValue<'ctx>, e: IntValue<'ctx>| {
        let v = k.var_f(0.0);
        k.if_(k.land(live, k.lt(e, d)), |k| {
            k.set(v, k.fmul(k.load_t(0, [e, t, h, k.c(0)]), scale))
        });
        k.get_f(v)
    };
    let mut qf: Vec<[BasicValueEnum; 4]> = Vec::new();
    for ks in 0..ksteps as i64 {
        let e0 = k.add(k.mul(tg, k.c(32)), k.c(ks * 4));
        let e1 = k.add(e0, k.c(1));
        let e8 = k.add(e0, k.c(2));
        let e9 = k.add(e0, k.c(3));
        qf.push([
            pack(&k, qval(&k, ta, live_a, e0), qval(&k, ta, live_a, e1)),
            pack(&k, qval(&k, tb, live_b, e0), qval(&k, tb, live_b, e1)),
            pack(&k, qval(&k, ta, live_a, e8), qval(&k, ta, live_a, e9)),
            pack(&k, qval(&k, tb, live_b, e8), qval(&k, tb, live_b, e9)),
        ]);
    }
    let mma_ty = ctx.struct_type(&[f32t.into(); 4], false).fn_type(
        &[
            half2.into(),
            half2.into(),
            half2.into(),
            half2.into(),
            half2.into(),
            half2.into(),
            f32t.into(),
            f32t.into(),
            f32t.into(),
            f32t.into(),
        ],
        false,
    );
    let mma = k.intrinsic("llvm.nvvm.mma.m16n8k16.row.col.f32.f32", mma_ty);
    let call_mma = |k: &K<'_, 'ctx>,
                    a: &[BasicValueEnum<'ctx>; 4],
                    b: [BasicValueEnum<'ctx>; 2],
                    c: [FloatValue<'ctx>; 4]|
     -> [FloatValue<'ctx>; 4] {
        let mut args: Vec<BasicMetadataValueEnum> = a.iter().map(|v| (*v).into()).collect();
        args.extend(b.iter().map(|v| BasicMetadataValueEnum::from(*v)));
        args.extend(c.iter().map(|v| BasicMetadataValueEnum::from(*v)));
        let r = k.b.build_call(mma, &args, "").unwrap();
        let r = match r.try_as_basic_value() {
            inkwell::values::ValueKind::Basic(v) => v.into_struct_value(),
            inkwell::values::ValueKind::Instruction(_) => unreachable!("mma returns four floats"),
        };
        [0, 1, 2, 3].map(|x| k.b.build_extract_value(r, x, "").unwrap().into_float_value())
    };
    // The same with sums in f16, two to a register: twice the rate.
    let half_ty = ctx.struct_type(&[half2.into(); 2], false).fn_type(&[half2.into(); 8], false);
    let half_mma = k.intrinsic("llvm.nvvm.mma.m16n8k16.row.col.f16.f16", half_ty);
    let call_half_mma = |k: &K<'_, 'ctx>,
                         a: &[BasicValueEnum<'ctx>; 4],
                         b: &[BasicValueEnum<'ctx>],
                         c: [BasicValueEnum<'ctx>; 2]|
     -> [BasicValueEnum<'ctx>; 2] {
        let args: Vec<BasicMetadataValueEnum> =
            a.iter().chain(b).chain(&c).map(|v| (*v).into()).collect();
        let r = match k.b.build_call(half_mma, &args, "").unwrap().try_as_basic_value() {
            inkwell::values::ValueKind::Basic(v) => v.into_struct_value(),
            inkwell::values::ValueKind::Instruction(_) => unreachable!("mma returns four sums"),
        };
        [0, 1].map(|x| k.b.build_extract_value(r, x, "").unwrap())
    };
    // Two `mma`s' worth of a thread's B fragments, side by side in shared memory.
    let ld8 = |k: &K<'_, 'ctx>, base: PointerValue<'ctx>, off: IntValue<'ctx>| {
        k.words4(base, off).map(|w| k.b.build_bit_cast(w, half2, "").unwrap())
    };
    // The cells each of the thread's tokens sees, none past the last token.
    let sees_a = k.sel_i(live_a, k.min(n_kv, k.seen(k.sel_i(live_a, ta, k.c(0)))), k.c(0));
    let sees_b = k.sel_i(live_b, k.min(n_kv, k.seen(k.sel_i(live_b, tb, k.c(0)))), k.c(0));
    let k_head = k.at(k.tp(1), k.mul(hkv, k.nb(1, 2)));
    let v_head = k.at(k.tp(2), k.mul(hkv, k.nb(2, 2)));
    let (k_nb1, v_nb1) = (k.nb(1, 1), k.nb(2, 1));
    let split = k.iparam(0);
    let k_spill = k.iptr(1, k.mul(hkv, k.nb(1, 2)));
    let v_spill = k.iptr(2, k.mul(hkv, k.nb(2, 2)));
    let neg = f64::NEG_INFINITY;
    // Each of the thread's two tokens' running softmax, and its output: for
    // each 8 values of the head, values 2 tg and 2 tg + 1 of rows g and g + 8.
    let (max_a, max_b, sum_a, sum_b) = (k.var_f(neg), k.var_f(neg), k.var_f(0.0), k.var_f(0.0));
    let dtiles = (FA_MAX_HEAD / 8) as usize;
    let o: Vec<[PointerValue; 4]> = (0..dtiles).map(|_| [0; 4].map(|_| k.var_f(0.0))).collect();
    let (i32t, f32t2) = (k.i32t(), k.f32t());
    let shfl_ty = f32t2.fn_type(&[i32t.into(), f32t2.into(), i32t.into(), i32t.into()], false);
    let shfl = k.intrinsic("llvm.nvvm.shfl.sync.bfly.f32", shfl_ty);
    let quad = |k: &K<'_, 'ctx>, v: FloatValue<'ctx>, max: bool| {
        let mut v = v;
        for s in [1, 2] {
            let o = k.callf(shfl, &[k.c32(-1).into(), v.into(), k.c32(s).into(), k.c32(31).into()]);
            v = if max { k.fmax(v, o) } else { k.fadd(v, o) };
        }
        v
    };
    // The thread's pieces of each FAT_CELLS cells: the same eight f16 values of
    // eight cells in a row, of their keys and of their values.
    let e8 = k.and(tid, k.c(15));
    let cells8 = k.mul(k.lshr(tid, k.c(4)), k.c(8));
    let has_values = k.lt(k.mul(e8, k.c(8)), d);
    let pieces: Vec<IntValue> = (0..8).map(|j| k.add(cells8, k.c(j))).collect();
    // Every token of the block sees the cells its first one does, so whole passes
    // of those need no look at what each token sees.
    let block_first = k.mul(k.urem(item, tiles), k.c(FAT_TOKENS));
    let all_see = k.min(k.seen(block_first), end_cell);
    let all_see = k.mul(k.udiv(all_see, k.c(FAT_CELLS)), k.c(FAT_CELLS));
    let open_end = k.sel_i(k.lt(all_see, first_cell), first_cell, all_see);
    let zero = half8.const_zero();
    let loaded: Vec<[PointerValue; 2]> =
        pieces.iter().map(|_| [0; 2].map(|_| k.var(zero.into()))).collect();
    // Starts the loads of the cells from `c0`; zeros where there is no cell.
    let load_cells = |k: &K<'_, 'ctx>, c0: IntValue<'ctx>, open: bool| {
        // Every page is looked up before any cell is read.
        let found: Vec<(IntValue, IntValue)> = pieces
            .iter()
            .map(|j| {
                let cell = k.add(c0, *j);
                let ok = if open { has_values } else { k.land(has_values, k.lt(cell, n_kv)) };
                // A step of many tokens is one sequence's: any token's table.
                (ok, k.paged(k.sel_i(ok, cell, k.c(0)), k.c(0)))
            })
            .collect();
        for ((ok, pc), [kv, vv]) in found.into_iter().zip(&loaded) {
            k.set(*kv, zero);
            k.set(*vv, zero);
            k.if_(ok, |k| {
                let at = k.mul(e8, k.c(16));
                let kp = k.at(k.cell_at(k_head, k_spill, split, pc, k_nb1), at);
                let vp = k.at(k.cell_at(v_head, v_spill, split, pc, v_nb1), at);
                k.set(*kv, k.load(half8, kp, 16));
                k.set(*vv, k.load(half8, vp, 16));
            });
        }
    };
    for (from, to, open) in [(first_cell, open_end, true), (open_end, end_cell, false)] {
        k.for_(from, to, k.c(FAT_CELLS), |k, c0| {
            load_cells(k, c0, open);
            k.barrier();
            // Keys as they are. Values turned: each of the eight for the eight
            // cells, side by side.
            for (j, [kv, _]) in pieces.iter().zip(&loaded) {
                let key = k.load(half8, *kv, 16);
                let to = k.add(k.mul(*j, k.c(FAT_K_ROW * 2)), k.mul(e8, k.c(16)));
                k.b.build_store(k.at(sk, to), key).unwrap().set_alignment(16).unwrap();
            }
            let cells: Vec<_> =
                loaded.iter().map(|[_, vv]| k.load(half8, *vv, 16).into_vector_value()).collect();
            for x in 0..8 {
                let mut turned = half8.get_undef();
                for (j, cell) in cells.iter().enumerate() {
                    let value = k.b.build_extract_element(*cell, k.c32(x), "").unwrap();
                    turned = k.b.build_insert_element(turned, value, k.c32(j as i64), "").unwrap();
                }
                let e = k.add(k.mul(e8, k.c(8)), k.c(x));
                let to = k.at(svt, k.add(value_row(k, e), k.mul(cells8, k.c(2))));
                k.b.build_store(to, turned).unwrap().set_alignment(16).unwrap();
            }
            k.barrier();
            // Scores: sixteen tokens by 64 cells, eight tiles of eight cells.
            let ntiles = (FAT_CELLS / 8) as usize;
            let mut sc: Vec<[FloatValue; 4]> = Vec::new();
            for nt in 0..ntiles as i64 {
                let mut c = [k.cf(0.0); 4];
                // Column g of tile nt is cell 16 (g / 2) + 2 nt + g % 2, which puts
                // the cells thread tg weighs side by side in a turned value.
                let cell = k.add(k.mul(k.lshr(g, k.c(1)), k.c(16)), k.and(g, k.c(1)));
                let cell = k.add(cell, k.c(nt * 2));
                let key = k.add(k.mul(cell, k.c(FAT_K_ROW * 2)), k.mul(tg, k.c(64)));
                for (two, queries) in qf.chunks(2).enumerate() {
                    let b = ld8(k, sk, k.add(key, k.c(two as i64 * 16)));
                    for (a, b) in queries.iter().zip(b.chunks(2)) {
                        c = call_mma(k, a, [b[0], b[1]], c);
                    }
                }
                // A cell its token does not see scores minus infinity: token a or b,
                // cell 2 tg or 2 tg + 1 of the tile.
                for (x, score) in c.iter_mut().enumerate().filter(|_| !open) {
                    let cell = k.add(k.add(c0, k.c(nt * 2 + (x % 2) as i64)), k.mul(tg, k.c(16)));
                    let sees = if x < 2 { sees_a } else { sees_b };
                    *score = k.sel_f(k.lt(cell, sees), *score, k.cf(neg));
                }
                sc.push(c);
            }
            // Each token's running softmax, moved on by its 64 scores.
            let mut weights: Vec<[FloatValue; 4]> = sc.clone();
            for (tok, (mx, sm)) in [(0usize, (max_a, sum_a)), (2usize, (max_b, sum_b))] {
                let mut top = k.cf(neg);
                for c in &sc {
                    top = k.fmax(top, k.fmax(c[tok], c[tok + 1]));
                }
                let top = quad(k, top, true);
                let old = k.get_f(mx);
                let next = k.fmax(old, top);
                // Where every cell is seen, no score is minus infinity.
                let none = k.fcmp(FloatPredicate::OEQ, next, k.cf(neg));
                let or = |k: &K<'_, 'ctx>, empty: f64, v: FloatValue<'ctx>| {
                    if open { v } else { k.sel_f(none, k.cf(empty), v) }
                };
                let safe = or(k, 0.0, next);
                let alpha = or(k, 1.0, k.exp(k.fsub(old, safe)));
                let mut sum = k.cf(0.0);
                for w in weights.iter_mut() {
                    for x in [tok, tok + 1] {
                        let p = or(k, 0.0, k.exp(k.fsub(w[x], safe)));
                        w[x] = p;
                        sum = k.fadd(sum, p);
                    }
                }
                let sum = quad(k, sum, false);
                k.set(sm, k.fma(k.get_f(sm), alpha, sum));
                k.set(mx, next);
                for od in &o {
                    for x in [tok, tok + 1] {
                        k.set(od[x], k.fmul(k.get_f(od[x]), alpha));
                    }
                }
            }
            // Weights by values: each two score tiles are an A fragment, and each 8
            // values of the head, turned, the B fragments for all four. These 64
            // cells' sums are made in f16, of weights at most 1 divided by 64, so
            // none is larger than the largest value, and then join the f32 ones.
            let a: Vec<[BasicValueEnum; 4]> = weights
                .chunks(2)
                .map(|w| {
                    let w =
                        [w[0], w[1]].map(|t| t.map(|p| k.fmul(p, k.cf(1.0 / FAT_CELLS as f64))));
                    [
                        pack(k, w[0][0], w[0][1]),
                        pack(k, w[0][2], w[0][3]),
                        pack(k, w[1][0], w[1][1]),
                        pack(k, w[1][2], w[1][3]),
                    ]
                })
                .collect();
            for (nd, od) in o.iter().enumerate() {
                let row = k.add(value_row(k, k.add(k.c(nd as i64 * 8), g)), k.mul(tg, k.c(32)));
                k.if_(k.lt(k.c(nd as i64 * 8), d), |k| {
                    let mut c = [half2.const_zero().into(); 2];
                    for (two, weights) in a.chunks(2).enumerate() {
                        let b = ld8(k, svt, k.add(row, k.c(two as i64 * 16)));
                        for (a, b) in weights.iter().zip(b.chunks(2)) {
                            c = call_half_mma(k, a, b, c);
                        }
                    }
                    for (x, p) in od.iter().enumerate() {
                        let pair = c[x / 2].into_vector_value();
                        let v = k.b.build_extract_element(pair, k.c32(x as i64 % 2), "").unwrap();
                        let v = k.b.build_float_ext(v.into_float_value(), k.f32t(), "").unwrap();
                        k.set(*p, k.fma(v, k.cf(FAT_CELLS as f64), k.get_f(*p)));
                    }
                });
            }
        });
    }
    // A piece leaves each token's largest score, its sum and its weighted values
    // for `k_flash_attn_join`.
    k.if_(k.lt(k.c(1), cuts), |k| {
        let heads = k.ne(0, 2);
        let record = |k: &K<'_, 'ctx>, t: IntValue<'ctx>| {
            let at = k.mul(k.add(k.mul(t, heads), h), cuts);
            k.iptr(5, k.mul(k.mul(k.add(at, piece), k.add(d, k.c(2))), k.c(4)))
        };
        for (t, live, mx, sm) in [(ta, live_a, max_a, sum_a), (tb, live_b, max_b, sum_b)] {
            k.if_(k.land(live, k.eq(tg, k.c(0))), |k| {
                let to = record(k, t);
                k.st_f(to, k.c(0), k.get_f(mx));
                k.st_f(to, k.c(4), k.get_f(sm));
            });
        }
        for (nd, od) in o.iter().enumerate() {
            for (x, value) in od.iter().enumerate() {
                let e = k.add(k.c(nd as i64 * 8 + (x % 2) as i64), k.mul(tg, k.c(2)));
                let (t, live) = if x < 2 { (ta, live_a) } else { (tb, live_b) };
                k.if_(k.land(live, k.lt(e, d)), |k| {
                    k.st_f(record(k, t), k.mul(k.add(e, k.c(2)), k.c(4)), k.get_f(*value));
                });
            }
        }
        k.ret();
    });
    // Each output value: token a or b, head value 2 tg or 2 tg + 1 of its tile.
    for (nd, od) in o.iter().enumerate() {
        for x in 0..4usize {
            let e = k.add(k.c(nd as i64 * 8 + (x % 2) as i64), k.mul(tg, k.c(2)));
            let (t, live, sm) = if x < 2 { (ta, live_a, sum_a) } else { (tb, live_b, sum_b) };
            k.if_(k.land(live, k.lt(e, d)), |k| {
                let den = k.get_f(sm);
                let ok = k.fcmp(FloatPredicate::OGT, den, k.cf(0.0));
                k.store_t([e, h, t, k.c(0)], k.sel_f(ok, k.fdiv(k.get_f(od[x]), den), k.cf(0.0)));
            });
        }
    }
    k.finish();
}

/// Purpose: This function defines `k_expert_picks`, which sorts a step's picks
/// by expert for [`k_mul_mm_id`], whose sources it takes, so that none of that
/// kernel's blocks searches for its own. Int 4 has a list for each expert, of
/// `T + 1` 32-bit words, T the step's tokens: how many picked it, then each
/// pick in order, as `u + U * t`. A token picks an expert at most once, so a
/// list has room. One warp per expert reads every pick, 32 at a time: a vote
/// says which are its own, and the matches below a thread's where it goes.
/// Int 7, the count, is the experts.
fn k_expert_picks<'ctx>(ctx: &'ctx Context, m: &Module<'ctx>) {
    device_fns(ctx, m);
    let k = K::kernel(ctx, m, "k_expert_picks");
    let e = k.lshr(k.gid(), k.c(5));
    k.if_(k.ge(e, k.count()), |k| k.ret());
    let lane = k.lane();
    let used = k.ne(2, 0);
    let total = k.mul(used, k.ne(2, 1));
    let list = k.picks_of(e);
    let found = k.var(k.c(0).into());
    k.for_(lane, k.add(total, lane), k.c(32), |k, p| {
        let id = k.var(k.c(-1).into());
        k.if_(k.lt(p, total), |k| k.set(id, k.index_t(2, k.urem(p, used), k.udiv(p, used))));
        let hit = k.eq(k.get_i(id), e);
        let mask = k.ballot(hit);
        k.if_(hit, |k| {
            let below = k.wide(k.popc(k.and(mask, k.lanemask_lt())));
            let place = k.add(k.c(1), k.add(k.get_i(found), below));
            let at = k.at(list, k.mul(place, k.c(4)));
            k.b.build_store(at, k.narrow(p)).unwrap().set_alignment(4).unwrap();
        });
        k.set(found, k.add(k.get_i(found), k.wide(k.popc(mask))));
    });
    k.if_(k.eq(lane, k.c(0)), |k| {
        let n = k.get_i(found);
        k.b.build_store(list, k.narrow(n)).unwrap().set_alignment(4).unwrap();
        k.count_picks(e, n);
    });
    k.finish();
}

/// The threads of a block of `k_expert_swap` and `k_expert_fetch`, and the blocks of
/// `k_expert_fetch`: few enough that their reads from host memory do not wait on each
/// other, and enough for PCIe's whole speed.
pub const POOL_THREADS: i64 = 256;
pub const FETCH_BLOCKS: i64 = 16;

/// The 64-bit words that say where a layer of the expert pool is, int 2 of the two
/// kernels: its experts, its pages, those kept for the best scores, the device addresses
/// of its tables, of its count of pending pages and of its pages, the bytes of a page,
/// its tensors, the words its tables' experts, clocks and scores start at
/// (`dovata::memplan::PoolLayer`), then [`TENSOR_WORDS`] for each tensor: its address in
/// host memory, the bytes of an expert, where they go in a page, and its table of
/// addresses.
pub mod pool {
    pub const EXPERTS: i64 = 0;
    pub const PAGES: i64 = 1;
    pub const POPULAR: i64 = 2;
    pub const TABLES: i64 = 3;
    pub const PENDING: i64 = 4;
    pub const AT: i64 = 5;
    pub const PAGE_BYTES: i64 = 6;
    pub const TENSORS: i64 = 7;
    pub const IN_PAGE: i64 = 8;
    pub const LAST: i64 = 9;
    pub const SCORES: i64 = 10;
    pub const FIRST_TENSOR: i64 = 11;
    pub const TENSOR_WORDS: i64 = 4;
    /// The most expert tensors a layer has: gate, up and down.
    pub const MOST_TENSORS: i64 = 3;
    pub const WORDS: i64 = FIRST_TENSOR + TENSOR_WORDS * MOST_TENSORS;
}

/// The tokens over which an expert's score halves.
const SCORE_HALF_LIFE: f64 = 64.0;

impl<'ctx> K<'_, 'ctx> {
    /// Word `i` of the expert pool's layer, int 2.
    fn pool_word(&self, i: i64) -> IntValue<'ctx> {
        self.load(self.i64t(), self.iptr(2, self.c(8 * i)), 8).into_int_value()
    }

    /// Word `i` of tensor `t` of the pool's layer.
    fn pool_tensor(&self, t: i64, i: i64) -> IntValue<'ctx> {
        self.pool_word(pool::FIRST_TENSOR + t * pool::TENSOR_WORDS + i)
    }

    /// Device address `a` as a pointer.
    fn global(&self, a: IntValue<'ctx>) -> PointerValue<'ctx> {
        let ptr = self.ctx.ptr_type(AddressSpace::from(GLOBAL));
        self.b.build_int_to_ptr(a, ptr, "").unwrap()
    }

    /// Word `i` of a shared or device array of 32-bit words, widened.
    fn word(&self, a: PointerValue<'ctx>, i: IntValue<'ctx>) -> IntValue<'ctx> {
        let v = self.ld_i32(a, self.mul(i, self.c(4)));
        self.b.build_int_s_extend(v, self.i64t(), "").unwrap()
    }

    /// Writes `v` to word `i` of such an array.
    fn set_word(&self, a: PointerValue<'ctx>, i: IntValue<'ctx>, v: IntValue<'ctx>) {
        self.st_i32(a, self.mul(i, self.c(4)), self.narrow(v));
    }

    /// Runs `body` for each of `0..n`, shared out among the block's threads.
    fn each(&self, n: IntValue<'ctx>, body: impl FnOnce(&Self, IntValue<'ctx>)) {
        self.for_(self.tid(), n, self.c(POOL_THREADS), body);
    }

    /// How many `j` of `0..n` `holds` is true for.
    fn how_many(
        &self,
        n: IntValue<'ctx>,
        holds: impl FnOnce(&Self, IntValue<'ctx>) -> IntValue<'ctx>,
    ) -> IntValue<'ctx> {
        let count = self.var(self.c(0).into());
        self.for_(self.c(0), n, self.c(1), |k, j| {
            let one = k.sel_i(holds(k, j), k.c(1), k.c(0));
            k.set(count, k.add(k.get_i(count), one));
        });
        self.get_i(count)
    }
}

/// Purpose: This function defines `k_expert_swap`, which a step of one token runs before a
/// layer's first expert matmul: it gives every expert the token picked, src2, a page of
/// the layer's pool, and points the matmuls' tables at it. One block does it all.
///
/// A page whose expert is among the layer's best scored stays. The others are a buffer: an
/// expert that has no page takes the one whose expert was picked longest ago. An expert's
/// score is its picks, each worth half after [`SCORE_HALF_LIFE`] tokens. Only with more
/// experts missing than the buffer has pages do the lowest scores lose theirs, and with
/// more than the layer has, the rest are read where they are, in host memory.
///
/// The pages to fill are on the layer's pending list before the tables name their new
/// experts, and stay there until the step ends. So a program that ends in between leaves
/// them listed, and the next step's `k_expert_fetch` fills them.
fn k_expert_swap<'ctx>(ctx: &'ctx Context, m: &Module<'ctx>) {
    device_fns(ctx, m);
    let most = dovata::memplan::MOST_EXPERTS as i64;
    let words = |name: &str| shared_array(m, ctx.i32_type(), most, &format!("swap_{name}"));
    let [last, page_of, picked, in_page, order, pending, ids, takes] =
        ["last", "page_of", "picked", "in_page", "order", "pending", "ids", "takes"].map(words);
    let scores = shared_array(m, ctx.f32_type(), most, "swap_scores");
    let keys = shared_array(m, ctx.i64_type(), most, "swap_keys");
    let k = K::kernel(ctx, m, "k_expert_swap");
    max_threads(ctx, m, k.func, POOL_THREADS);
    let (experts, pages) = (k.pool_word(pool::EXPERTS), k.pool_word(pool::PAGES));
    let tables = k.global(k.pool_word(pool::TABLES));
    let count_at = k.global(k.pool_word(pool::PENDING));
    let table = |k: &K<'_, 'ctx>, first: i64| k.at(tables, k.mul(k.pool_word(first), k.c(4)));
    let (d_in_page, d_last, d_scores) =
        (table(&k, pool::IN_PAGE), table(&k, pool::LAST), table(&k, pool::SCORES));
    let list = k.at(tables, k.c(4));
    let used = k.ne(2, 0);
    let clock = k.add(k.word(tables, k.c(0)), k.c(1));
    let decay = 0.5f64.powf(1.0 / SCORE_HALF_LIFE);
    k.each(experts, |k, e| {
        let at = k.mul(e, k.c(4));
        k.st_f(scores, at, k.fmul(k.f(d_scores, at), k.cf(decay)));
        k.set_word(last, e, k.word(d_last, e));
        k.set_word(page_of, e, k.c(-1));
        k.set_word(picked, e, k.c(0));
    });
    k.each(pages, |k, p| {
        k.set_word(in_page, p, k.word(d_in_page, p));
        k.set_word(pending, p, k.c(0));
        k.set_word(order, p, k.c(-1));
    });
    k.each(used, |k, u| k.set_word(ids, u, k.index_t(2, u, k.c(0))));
    k.barrier();
    k.each(pages, |k, p| k.set_word(page_of, k.word(in_page, p), p));
    k.each(used, |k, u| k.set_word(picked, k.word(ids, u), k.c(1)));
    // Pages a step that never ended left to fill.
    k.each(k.min(k.word(count_at, k.c(0)), pages), |k, i| {
        k.set_word(pending, k.word(list, i), k.c(1));
    });
    k.barrier();
    k.each(experts, |k, e| {
        let at = k.mul(e, k.c(4));
        k.if_(k.ne_i(k.word(picked, e), k.c(0)), |k| {
            k.st_f(scores, at, k.fadd(k.f(scores, at), k.cf(1.0)));
            k.set_word(last, e, clock);
            k.set_word(d_last, e, clock);
        });
        k.st_f(d_scores, at, k.f(scores, at));
    });
    k.barrier();
    // When each page goes: the buffer's first, the one picked longest ago before the
    // others, then the best scored, the lowest first, and those picked now never.
    let never = k.c(i64::MAX);
    k.each(pages, |k, p| {
        let e = k.word(in_page, p);
        let score = k.f(scores, k.mul(e, k.c(4)));
        let better = k.how_many(pages, |k, q| {
            let other = k.f(scores, k.mul(k.word(in_page, q), k.c(4)));
            let ties = k.land(k.fcmp(FloatPredicate::OEQ, other, score), k.lt(q, p));
            k.lor(k.fcmp(FloatPredicate::OGT, other, score), ties)
        });
        let popular = k.lt(better, k.pool_word(pool::POPULAR));
        let late = k.add(k.c(1 << 40), k.sub(pages, better));
        let key = k.sel_i(popular, late, k.word(last, e));
        let key = k.sel_i(k.ne_i(k.word(picked, e), k.c(0)), never, key);
        let at = k.at(keys, k.mul(p, k.c(8)));
        k.b.build_store(at, key).unwrap().set_alignment(8).unwrap();
    });
    k.barrier();
    let key_of = |k: &K<'_, 'ctx>, p: IntValue<'ctx>| {
        k.load(k.i64t(), k.at(keys, k.mul(p, k.c(8))), 8).into_int_value()
    };
    k.each(pages, |k, p| {
        let key = key_of(k, p);
        k.if_(k.lt(key, never), |k| {
            let before = k.how_many(pages, |k, q| {
                let other = key_of(k, q);
                k.lor(k.lt(other, key), k.land(k.eq(other, key), k.lt(q, p)))
            });
            k.set_word(order, before, p);
        });
    });
    k.barrier();
    let missing =
        |k: &K<'_, 'ctx>, u: IntValue<'ctx>| k.lt(k.word(page_of, k.word(ids, u)), k.c(0));
    k.each(used, |k, u| {
        k.set_word(takes, u, k.c(-1));
        k.if_(missing(k, u), |k| {
            let nth = k.how_many(u, missing);
            k.if_(k.lt(nth, pages), |k| {
                let p = k.word(order, nth);
                k.set_word(takes, u, p);
                k.if_(k.ge(p, k.c(0)), |k| k.set_word(pending, p, k.c(1)));
            });
        });
    });
    k.barrier();
    let waits = |k: &K<'_, 'ctx>, p: IntValue<'ctx>| k.ne_i(k.word(pending, p), k.c(0));
    k.each(pages, |k, p| {
        k.if_(waits(k, p), |k| k.set_word(list, k.how_many(p, waits), p));
    });
    k.if_(k.eq(k.tid(), k.c(0)), |k| {
        k.set_word(count_at, k.c(0), k.how_many(pages, waits));
        k.set_word(tables, k.c(0), clock);
    });
    k.barrier();
    let (at, page_bytes) = (k.pool_word(pool::AT), k.pool_word(pool::PAGE_BYTES));
    let tensors = k.pool_word(pool::TENSORS);
    k.each(used, |k, u| {
        let e = k.word(ids, u);
        let taken = k.word(takes, u);
        k.if_(k.ge(taken, k.c(0)), |k| k.set_word(d_in_page, taken, e));
        let page = k.sel_i(missing(k, u), taken, k.word(page_of, e));
        for t in 0..pool::MOST_TENSORS {
            k.if_(k.lt(k.c(t), tensors), |k| {
                let [host, stride, part, addrs] = [0, 1, 2, 3].map(|i| k.pool_tensor(t, i));
                let there = k.add(k.add(at, k.mul(page, page_bytes)), part);
                let from = k.add(host, k.mul(e, stride));
                let addr = k.sel_i(k.lt(page, k.c(0)), from, there);
                let to = k.at(k.global(addrs), k.mul(e, k.c(8)));
                k.b.build_store(to, addr).unwrap().set_alignment(8).unwrap();
            });
        }
    });
    k.finish();
}

/// Purpose: This function defines `k_expert_fetch`, which fills the pages on a layer's
/// pending list from host memory: each thread of every block copies 16 bytes at a time, so
/// a warp's loads are whole lines of 128. It reads PCIe at the copy engine's speed, and no
/// program has to wait for the list on the CPU.
fn k_expert_fetch<'ctx>(ctx: &'ctx Context, m: &Module<'ctx>) {
    let k = K::kernel(ctx, m, "k_expert_fetch");
    max_threads(ctx, m, k.func, POOL_THREADS);
    let count = k.word(k.global(k.pool_word(pool::PENDING)), k.c(0));
    k.if_(k.eq(count, k.c(0)), |k| k.ret());
    let tables = k.global(k.pool_word(pool::TABLES));
    let (in_page, list) = (k.pool_word(pool::IN_PAGE), k.at(tables, k.c(4)));
    let (at, page_bytes) = (k.pool_word(pool::AT), k.pool_word(pool::PAGE_BYTES));
    let tensors = k.pool_word(pool::TENSORS);
    let (mine, step) = (k.mul(k.gid(), k.c(16)), k.c(16 * POOL_THREADS * FETCH_BLOCKS));
    let parts: Vec<[IntValue; 3]> =
        (0..pool::MOST_TENSORS).map(|t| [0, 1, 2].map(|i| k.pool_tensor(t, i))).collect();
    k.for_(k.c(0), count, k.c(1), |k, i| {
        let page = k.word(list, i);
        let e = k.word(tables, k.add(in_page, page));
        for (t, [host, stride, part]) in parts.iter().enumerate() {
            k.if_(k.lt(k.c(t as i64), tensors), |k| {
                let from = k.global(k.add(*host, k.mul(e, *stride)));
                let to = k.global(k.add(k.add(at, k.mul(page, page_bytes)), *part));
                k.for_(mine, *stride, step, |k, o| {
                    let v = k.load(k.i32t().vec_type(4), k.at(from, o), 16);
                    k.b.build_store(k.at(to, o), v).unwrap().set_alignment(16).unwrap();
                });
            });
        }
    });
    k.finish();
}

/// Purpose: This function defines `k_mul_mm_id`, `mul_mat_id` for a step of
/// more than one token, as `k_mul_mat_id` computes it, on the tensor cores.
/// One block per expert and [`TC_TILE`] rows of it, which works every column that
/// picked the expert, a tile at a time, as [`K::tc_tile`] says. So each
/// expert's weights are decoded once per tile of tokens that picked it, and an expert no token picked is never read. Int 4 is the picks
/// [`k_expert_picks`] sorted for the same sources.
///
/// `k_mul_mm_id_blocks`, with `bytes`, does it as [`K::block_tile`] says instead,
/// for [`BLOCKS_OF_32`].
fn k_mul_mm_id<'ctx>(ctx: &'ctx Context, m: &Module<'ctx>, name: &str, bytes: bool) {
    device_fns(ctx, m);
    let (sa, sb) = tc_shared(ctx, m, name, bytes);
    let k = K::kernel(ctx, m, name);
    let item = k.block_id();
    k.if_(k.ge(item, k.count()), |k| k.ret());
    let (lane, rows) = (k.lane(), k.ne(4, 0));
    let row_tiles = k.udiv(k.add(rows, k.c(TC_TILE - 1)), k.c(TC_TILE));
    let r0 = k.mul(k.urem(item, row_tiles), k.c(TC_TILE));
    let e = k.udiv(item, row_tiles);
    let list = k.picks_of(e);
    let picks = k.wide(k.load(k.i32t(), list, 4).into_int_value());
    let used = k.ne(2, 0);
    // The slot and the token of pick `j` of the expert's.
    let pick = |k: &K<'_, 'ctx>, j: IntValue<'ctx>| {
        let at = k.at(list, k.mul(k.add(j, k.c(1)), k.c(4)));
        let p = k.wide(k.load(k.i32t(), at, 4).into_int_value());
        (k.urem(p, used), k.udiv(p, used))
    };
    let mine = k.tc_column();
    let w_base = k.expert_row(r0, e);
    let (wm, wn) = k.tc_corner();
    let g = k.lshr(lane, k.c(2));
    let tg = k.and(lane, k.c(3));
    k.for_(k.c(0), picks, k.c(TC_TILE), |k, c0| {
        let cols = k.sub(picks, c0);
        // The column this thread reads, by its place among every token's.
        let column = k.var(k.c(0).into());
        k.if_(k.land(k.ge(mine, k.c(0)), k.lt(mine, cols)), |k| {
            let (u, t) = pick(k, k.add(c0, mine));
            k.set(column, k.add(k.urem(u, k.ne(1, 1)), k.mul(t, k.ne(1, 1))));
        });
        let column = k.get_i(column);
        let acc = if bytes {
            k.block_tile(&BlockTile { shared: (sa, sb), w_base, r0, column, cols })
        } else {
            let (u, t) = (k.urem(column, k.ne(1, 1)), k.udiv(column, k.ne(1, 1)));
            let x = k.at(k.tp(1), k.add(k.mul(u, k.nb(1, 1)), k.mul(t, k.nb(1, 2))));
            k.tc_tile(&TcTile { shared: (sa, sb), w_base, r0, x, cols })
        };
        // Each sum's place, as in k_mul_mm_tc, a column at a time.
        for nt in 0..4i64 {
            for right in 0..2i64 {
                let c = k.add(k.add(wn, k.c(nt * 8 + right)), k.mul(tg, k.c(2)));
                k.if_(k.lt(c, cols), |k| {
                    let (u, t) = pick(k, k.add(c0, c));
                    for half in 0..4i64 {
                        let r = k.add(k.add(r0, k.add(wm, k.c(half * 8))), g);
                        let sum = ((half / 2) * 4 + nt) * 4 + (half % 2) * 2 + right;
                        let v = k.get_f(acc[sum as usize]);
                        k.if_(k.lt(r, rows), |k| k.store_t([r, u, t, k.c(0)], v));
                    }
                });
            }
        }
    });
    k.finish();
}

/// Purpose: This function defines `k_rope`: f[0] freq_base, f[1] freq_scale,
/// f[2] attn_factor, f[3] log2 of freq_base; i[0] n_dims, i[1] mode, 0 normal
/// or 2 neox. The position of token i2 is pos[i2]. One thread per pair of
/// rotated values, and one per value past n_dims, which is copied.
fn k_rope<'ctx>(ctx: &'ctx Context, m: &Module<'ctx>) {
    device_fns(ctx, m);
    let k = K::kernel(ctx, m, "k_rope");
    let g = k.gid();
    k.if_(k.ge(g, k.count()), |k| k.ret());
    let i = k.unflatten(g, 4);
    let n_dims = k.iparam(0);
    let neox = k.eq(k.iparam(1), k.c(2));
    k.if_(k.ge(i[0], n_dims), |k| {
        let v = k.load_t(0, i);
        k.store_t(i, v);
        k.ret();
    });
    let half = k.div(n_dims, k.c(2));
    let pair = k.var(k.c(0).into());
    let second = k.var(k.c(0).into());
    k.if_else(
        neox,
        |k| {
            k.if_(k.ge(i[0], half), |k| k.ret());
            k.set(pair, i[0]);
            k.set(second, k.add(i[0], half));
        },
        |k| {
            k.if_(k.eq(k.rem(i[0], k.c(2)), k.c(1)), |k| k.ret());
            k.set(pair, k.div(i[0], k.c(2)));
            k.set(second, k.add(i[0], k.c(1)));
        },
    );
    let (pair, first, second) = (k.get_i(pair), i[0], k.get_i(second));
    let pos = k.itof(k.index_t(1, i[2], k.c(0)));
    // base^(-2 pair / n_dims), as 2^(-2 pair / n_dims * log2 base).
    let expo = k.fdiv(k.fmul(k.cf(-2.0), k.itof(pair)), k.itof(n_dims));
    let freq = k.ex2(k.fmul(expo, k.fparam(3)));
    let theta = k.fmul(k.fmul(k.fparam(1), pos), freq);
    let (sin, cos) = k.sincos(theta);
    let c = k.fmul(cos, k.fparam(2));
    let s = k.fmul(sin, k.fparam(2));
    let x0 = k.load_t(0, [first, i[1], i[2], i[3]]);
    let x1 = k.load_t(0, [second, i[1], i[2], i[3]]);
    k.store_t([first, i[1], i[2], i[3]], k.fsub(k.fmul(x0, c), k.fmul(x1, s)));
    k.store_t([second, i[1], i[2], i[3]], k.fadd(k.fmul(x0, s), k.fmul(x1, c)));
    k.finish();
}

/// Purpose: This function defines `k_cpy`, for cpy and cont: dst = src0,
/// converting the type, both walked in element order.
fn k_cpy<'ctx>(ctx: &'ctx Context, m: &Module<'ctx>) {
    device_fns(ctx, m);
    let k = K::kernel(ctx, m, "k_cpy");
    let g = k.gid();
    k.if_(k.ge(g, k.count()), |k| k.ret());
    let d = k.unflatten(g, 4);
    let s = k.unflatten(g, 0);
    let v = k.load_t(0, s);
    k.store_t(d, v);
    k.finish();
}

/// Purpose: This function defines `k_set_rows`: dst[:, rows[r]] = src1[:, r].
/// src0 is the destination itself.
fn k_set_rows<'ctx>(ctx: &'ctx Context, m: &Module<'ctx>) {
    device_fns(ctx, m);
    let k = K::kernel(ctx, m, "k_set_rows");
    let g = k.gid();
    k.if_(k.ge(g, k.count()), |k| k.ret());
    let i = k.unflatten(g, 1);
    let r = k.index_t(2, i[1], i[2]);
    // A cache that spills: rows from int 0 on are in host memory, from int 1.
    let split = k.iparam(0);
    let past = k.land(k.lt(k.c(0), split), k.ge(r, split));
    let ty = k.ty(4);
    let quant = k.lor(k.eq(ty, k.c(T_Q8_0)), k.eq(ty, k.c(T_Q4_0)));
    k.if_else(
        quant,
        |k| {
            // A quantized cache: the thread of each 32 values' first one writes
            // their block, as ggml's quantize_row_q8_0 and _q4_0 do.
            k.if_(k.ne_i(k.urem(i[0], k.c(32)), k.c(0)), |k| k.ret());
            let row_off = k.add(
                k.mul(k.sub(r, k.sel_i(past, split, k.c(0))), k.nb(4, 1)),
                k.add(k.mul(i[2], k.nb(4, 2)), k.mul(i[3], k.nb(4, 3))),
            );
            let base =
                k.b.build_select(past, k.iptr(1, k.c(0)), k.tp(4), "")
                    .unwrap()
                    .into_pointer_value();
            let row = k.at(base, row_off);
            let vals: Vec<FloatValue> =
                (0..32).map(|l| k.load_t(1, [k.add(i[0], k.c(l)), i[1], i[2], i[3]])).collect();
            k.if_else(
                k.eq(ty, k.c(T_Q8_0)),
                |k| {
                    let blk = k.at(row, k.mul(k.udiv(i[0], k.c(32)), k.c(34)));
                    let mut amax = k.cf(0.0);
                    for v in &vals {
                        amax = k.fmax(amax, k.fabs(*v));
                    }
                    let d = k.fdiv(amax, k.cf(127.0));
                    let id = k.sel_f(
                        k.fcmp(FloatPredicate::OGT, d, k.cf(0.0)),
                        k.fdiv(k.cf(1.0), d),
                        k.cf(0.0),
                    );
                    k.store_half(blk, d);
                    for (l, v) in vals.iter().enumerate() {
                        let q = k.round_to_int(k.fmul(*v, id));
                        let b = k.b.build_int_truncate(q, k.i8t(), "").unwrap();
                        k.b.build_store(k.at(blk, k.c(2 + l as i64)), b).unwrap();
                    }
                },
                |k| {
                    let blk = k.at(row, k.mul(k.udiv(i[0], k.c(32)), k.c(18)));
                    // The value farthest from zero, sign kept.
                    let mut amax = k.cf(0.0);
                    let mut max = k.cf(0.0);
                    for v in &vals {
                        let bigger = k.fcmp(FloatPredicate::OGT, k.fabs(*v), amax);
                        amax = k.sel_f(bigger, k.fabs(*v), amax);
                        max = k.sel_f(bigger, *v, max);
                    }
                    let d = k.fdiv(max, k.cf(-8.0));
                    let id = k.sel_f(
                        k.fcmp(FloatPredicate::ONE, d, k.cf(0.0)),
                        k.fdiv(k.cf(1.0), d),
                        k.cf(0.0),
                    );
                    k.store_half(blk, d);
                    let q = |k: &K<'_, 'ctx>, v: FloatValue<'ctx>| {
                        let x = k.fadd(k.fmul(v, id), k.cf(8.5));
                        let x = k.fmin(k.fmax(x, k.cf(0.0)), k.cf(15.0));
                        k.b.build_float_to_unsigned_int(x, k.i32t(), "").unwrap()
                    };
                    for j in 0..16usize {
                        let byte = k.or(q(k, vals[j]), k.shl(q(k, vals[j + 16]), k.c32(4)));
                        let b = k.b.build_int_truncate(byte, k.i8t(), "").unwrap();
                        k.b.build_store(k.at(blk, k.c(2 + j as i64)), b).unwrap();
                    }
                },
            );
        },
        |k| {
            let v = k.load_t(1, i);
            k.if_else(
                past,
                |k| k.store_at(k.iptr(1, k.c(0)), [i[0], k.sub(r, split), i[2], i[3]], v),
                |k| k.store_t([i[0], r, i[2], i[3]], v),
            );
        },
    );
    k.finish();
}

/// Purpose: This function defines `k_swiglu`: dst = silu(gate) * up.
fn k_swiglu<'ctx>(ctx: &'ctx Context, m: &Module<'ctx>) {
    device_fns(ctx, m);
    let k = K::kernel(ctx, m, "k_swiglu");
    let g = k.gid();
    k.if_(k.ge(g, k.count()), |k| k.ret());
    let i = k.unflatten(g, 4);
    let gate = k.load_t(0, i);
    let up = k.load_t(1, i);
    let neg = k.fsub(k.cf(0.0), gate);
    let silu = k.fdiv(gate, k.fadd(k.cf(1.0), k.exp(neg)));
    k.store_t(i, k.fmul(silu, up));
    k.finish();
}

/// The warps that share one query head and token in `k_flash_attn`, each
/// taking every 16th cell of the cache.
const ATTN_WARPS: i64 = 16;

/// The threads in a `k_flash_attn` block.
pub const ATTN_BLOCK: i64 = ATTN_WARPS * 32;

/// Purpose: This function defines `k_flash_attn`: flash_attn_ext(q [D, T, H,
/// 1], k [D, KV, Hkv, 1], v [Dv, KV, Hkv, 1], pos [T]) → dst [Dv, H, T,
/// 1], with f[0] the scale. One block per query head and token. Each of its
/// [`ATTN_WARPS`] warps keeps a softmax of its own over every 16th cell, in
/// one pass: thread `lane` holds values `lane`, `lane + 32` and so on of the
/// query and of the output, up to eight each, since a head is at most 256
/// wide. Then the warps' sums meet in shared memory, each scaled by how far
/// its largest score is below the block's. Only the first `i[6]` cells hold
/// tokens, read from the address in `i[6]`, and a token sees those up to its
/// own position. Splitting the cells is what keeps a step of one token from leaving the GPU nearly idle: one warp per
/// head would be 16 warps for Qwen3's 16 heads, each walking the whole cache.
fn k_flash_attn<'ctx>(ctx: &'ctx Context, m: &Module<'ctx>) {
    device_fns(ctx, m);
    let shared = |name: &str, n: i64| {
        let ty = ctx.f32_type().array_type(n as u32);
        let g = m.add_global(ty, Some(AddressSpace::from(SHARED)), name);
        g.set_linkage(Linkage::Internal);
        g.set_initializer(&ty.get_undef());
        g.set_alignment(16);
        g.as_pointer_value()
    };
    let (s_max, s_den, s_acc) = (
        shared("fa_max", ATTN_WARPS),
        shared("fa_den", ATTN_WARPS),
        shared("fa_acc", ATTN_WARPS * 256),
    );
    let k = K::kernel(ctx, m, "k_flash_attn");
    let item = k.block_id();
    // A whole block has the same head and token, so it leaves together.
    k.if_(k.ge(item, k.count()), |k| k.ret());
    let tid = k.tid();
    let warp = k.lshr(tid, k.c(5));
    let lane = k.lane();
    let tokens = k.ne(0, 1);
    let t = k.urem(item, tokens);
    let h = k.udiv(item, tokens);
    let dk = k.ne(0, 0);
    let dv = k.ne(2, 0);
    let cells_at =
        k.b.build_int_to_ptr(k.iparam(6), k.ctx.ptr_type(AddressSpace::from(GLOBAL)), "").unwrap();
    let cells = k.load(k.i64t(), cells_at, 8).into_int_value();
    // A token of a batch step reads its own sequence's cells, and any token
    // only those up to itself.
    let n_kv = k.min(k.own_cells(t, k.min(k.ne(1, 1), cells)), k.seen(t));
    let hkv = k.udiv(h, k.udiv(k.ne(0, 2), k.ne(1, 2)));
    let scale = k.fparam(0);
    let elem = |m: i64| k.add(lane, k.c(m * 32));
    let qv: Vec<PointerValue> = (0..8).map(|_| k.var_f(0.0)).collect();
    let acc: Vec<PointerValue> = (0..8).map(|_| k.var_f(0.0)).collect();
    for (m, q) in qv.iter().enumerate() {
        let e = elem(m as i64);
        k.if_(k.lt(e, dk), |k| k.set(*q, k.load_t(0, [e, t, h, k.c(0)])));
    }
    let qv: Vec<FloatValue> = qv.iter().map(|q| k.get_f(*q)).collect();
    // This head's cache, found once; each cell is then one stride further on.
    let k_head = k.at(k.tp(1), k.mul(hkv, k.nb(1, 2)));
    let v_head = k.at(k.tp(2), k.mul(hkv, k.nb(2, 2)));
    // A cache that spills: cells from int 0 on are in host memory.
    let split = k.iparam(0);
    let k_spill = k.iptr(1, k.mul(hkv, k.nb(1, 2)));
    let v_spill = k.iptr(2, k.mul(hkv, k.nb(2, 2)));
    let (k_nb0, k_nb1, v_nb0, v_nb1) = (k.nb(1, 0), k.nb(1, 1), k.nb(2, 0), k.nb(2, 1));
    let (kt, vt) = (k.ty(1), k.ty(2));
    let running_max = k.var_f(f64::NEG_INFINITY);
    let denom = k.var_f(0.0);
    // One cell: its score, and the running softmax moved on by it. `read`
    // gives value `e` of a K or V cell.
    let cell = |k: &K<'_, 'ctx>,
                j: IntValue<'ctx>,
                read: &dyn Fn(
        &K<'_, 'ctx>,
        bool,
        PointerValue<'ctx>,
        IntValue<'ctx>,
    ) -> FloatValue<'ctx>| {
        let pj = k.paged(j, t);
        let k_cell = k.cell_at(k_head, k_spill, split, pj, k_nb1);
        let s = k.var_f(0.0);
        for (m, q) in qv.iter().enumerate() {
            let e = elem(m as i64);
            k.if_(k.lt(e, dk), |k| k.set(s, k.fma(*q, read(k, true, k_cell, e), k.get_f(s))));
        }
        let s = k.fmul(k.warp_sum(k.get_f(s)), scale);
        let old = k.get_f(running_max);
        let next = k.fmax(old, s);
        let old_scale = k.exp(k.fsub(old, next));
        let wgt = k.exp(k.fsub(s, next));
        k.set(denom, k.fma(k.get_f(denom), old_scale, wgt));
        let v_cell = k.cell_at(v_head, v_spill, split, pj, v_nb1);
        for (m, a) in acc.iter().enumerate() {
            let e = elem(m as i64);
            k.if_(k.lt(e, dv), |k| {
                k.set(*a, k.fma(k.get_f(*a), old_scale, k.fmul(wgt, read(k, false, v_cell, e))));
            });
        }
        k.set(running_max, next);
    };
    // An f16 cache packed along each cell, the usual one, reads its values
    // straight; any other goes through the type check for each value.
    let two = k.c(2);
    let packed = k.land(
        k.land(k.eq(kt, k.c(T_F16)), k.eq(vt, k.c(T_F16))),
        k.land(k.eq(k_nb0, two), k.eq(v_nb0, two)),
    );
    let step = k.c(ATTN_WARPS);
    k.if_else(
        packed,
        |k| {
            k.for_(warp, n_kv, step, |k, j| {
                cell(k, j, &|k, _, at, e| k.h(at, k.mul(e, two)));
            });
        },
        |k| {
            k.for_(warp, n_kv, step, |k, j| {
                cell(k, j, &|k, is_k, at, e| {
                    if is_k { k.elem_at(at, k_nb0, kt, e) } else { k.elem_at(at, v_nb0, vt, e) }
                });
            });
        },
    );
    // Each warp's softmax, into shared memory: its largest score and its sum
    // from lane 0, and its weighted values from every lane.
    let four = k.c(4);
    k.if_(k.eq(lane, k.c(0)), |k| {
        k.st_f(s_max, k.mul(warp, four), k.get_f(running_max));
        k.st_f(s_den, k.mul(warp, four), k.get_f(denom));
    });
    for (m, a) in acc.iter().enumerate() {
        let e = elem(m as i64);
        k.st_f(s_acc, k.mul(k.add(k.mul(warp, k.c(256)), e), four), k.get_f(*a));
    }
    k.barrier();
    // Thread `e` of the block gives output value `e`.
    k.if_(k.lt(tid, dv), |k| {
        let mut top = k.cf(f64::NEG_INFINITY);
        for w in 0..ATTN_WARPS {
            top = k.fmax(top, k.f(s_max, k.c(w * 4)));
        }
        // No cell visible at all: every warp's largest score is minus infinity.
        let none = k.fcmp(FloatPredicate::OEQ, top, k.cf(f64::NEG_INFINITY));
        let (mut num, mut den) = (k.cf(0.0), k.cf(0.0));
        for w in 0..ATTN_WARPS {
            let f = k.exp(k.fsub(k.f(s_max, k.c(w * 4)), top));
            den = k.fma(k.f(s_den, k.c(w * 4)), f, den);
            num = k.fma(k.f(s_acc, k.mul(k.add(k.c(w * 256), tid), four)), f, num);
        }
        let ok =
            k.land(k.b.build_not(none, "").unwrap(), k.fcmp(FloatPredicate::OGT, den, k.cf(0.0)));
        let v = k.sel_f(ok, k.fdiv(num, den), k.cf(0.0));
        k.store_t([tid, h, t, k.c(0)], v);
    });
    k.finish();
}

/// The pieces `k_attn_part` cuts a step of one token's cache into, each a
/// block of its own for every KV head: enough blocks to fill the GPU however
/// few heads a model has, and a fixed number, so a recorded step replays
/// unchanged as the cache grows.
pub const ATTN_PARTS: i64 = 64;

/// The threads in a `k_attn_part` or `k_attn_merge` block.
pub const SPLIT_THREADS: i64 = 128;

/// The query heads one `k_attn_part` block scores each cell it reads against.
/// A KV head shared by more is read once for every four.
pub const SPLIT_GROUP: i64 = 4;

/// The widest head `k_attn_part` takes: 16 threads to a cell, eight values each.
pub const SPLIT_MAX_HEAD: i64 = 128;

/// The cells a `k_attn_part` block reads at once: two to a warp.
const SPLIT_SLOTS: i64 = SPLIT_THREADS / 16;

/// The fewest cells a `k_attn_part` piece takes: a short sequence fills fewer
/// pieces, and the rest leave at once, rather than every block setting up and
/// merging for a handful of cells. A batch step runs a block for every piece
/// of every token, nearly all of them over short sequences.
const SPLIT_MIN_CELLS: i64 = 32;

/// Purpose: This function defines `k_attn_part`, the first half of a step of
/// one token's attention, split along the cache as flash-decoding splits it.
/// Same parameters as `k_flash_attn`, plus int 5, the address of the partial
/// softmaxes `k_attn_merge` adds up. One block per KV head, group of
/// [`SPLIT_GROUP`] query heads that share it, piece of [`ATTN_PARTS`], and
/// token, in that order fastest first. Its threads read the piece's cells 16
/// to a cell, 16 bytes each, so a cell's key and value are read once and
/// scored against every query head of the group. Each 16 keeps a softmax of
/// its own; then the block's meet in shared memory, and the block writes the
/// piece's largest score, its sum and its weighted values for each head:
/// `[m, l, o[0..Dv)]`, at `((t * H + h) * ATTN_PARTS + part) * (Dv + 2)`
/// floats. For an f16 cache packed along each cell, its rows and both its
/// parts on 16 bytes, heads a multiple of 8 and at most [`SPLIT_MAX_HEAD`]
/// wide, keys and values alike: the step checks.
fn k_attn_part<'ctx>(ctx: &'ctx Context, m: &Module<'ctx>) {
    device_fns(ctx, m);
    let g_n = SPLIT_GROUP as usize;
    let s_max = shared_array(m, ctx.f32_type(), SPLIT_SLOTS * SPLIT_GROUP, "ap_max");
    let s_den = shared_array(m, ctx.f32_type(), SPLIT_SLOTS * SPLIT_GROUP, "ap_den");
    let s_acc =
        shared_array(m, ctx.f32_type(), SPLIT_SLOTS * SPLIT_GROUP * SPLIT_MAX_HEAD, "ap_acc");
    let k = K::kernel(ctx, m, "k_attn_part");
    // Left to itself, NVIDIA's compiler takes 157 registers, which fit three
    // blocks and run a long conversation's step 20% slower; asking for
    // five blocks is slower still.
    max_threads(ctx, m, k.func, SPLIT_THREADS);
    min_blocks(ctx, m, k.func, 4);
    let item = k.block_id();
    k.if_(k.ge(item, k.count()), |k| k.ret());
    let tid = k.tid();
    let slot = k.lshr(tid, k.c(4));
    let sl = k.and(tid, k.c(15));
    let d = k.ne(0, 0);
    let heads = k.ne(0, 2);
    let hkvs = k.ne(1, 2);
    let group = k.udiv(heads, hkvs);
    let subs = k.udiv(k.add(group, k.c(SPLIT_GROUP - 1)), k.c(SPLIT_GROUP));
    let part = k.urem(item, k.c(ATTN_PARTS));
    let rest = k.udiv(item, k.c(ATTN_PARTS));
    let sub = k.urem(rest, subs);
    let rest = k.udiv(rest, subs);
    let hkv = k.urem(rest, hkvs);
    let t = k.udiv(rest, hkvs);
    let cells_at =
        k.b.build_int_to_ptr(k.iparam(6), k.ctx.ptr_type(AddressSpace::from(GLOBAL)), "").unwrap();
    let cells = k.load(k.i64t(), cells_at, 8).into_int_value();
    // A token of a batch step reads its own sequence's cells, and any token
    // only those up to itself.
    let n_kv = k.min(k.own_cells(t, k.min(k.ne(1, 1), cells)), k.seen(t));
    // This piece's cells, [c0, c1).
    let per = k.udiv(k.add(n_kv, k.c(ATTN_PARTS - 1)), k.c(ATTN_PARTS));
    let per = k.sel_i(k.lt(per, k.c(SPLIT_MIN_CELLS)), k.c(SPLIT_MIN_CELLS), per);
    let c0 = k.min(k.mul(part, per), n_kv);
    let c1 = k.min(k.add(c0, per), n_kv);
    // A piece past the sequence's end is empty: no score, a sum of zero.
    let rec = k.add(k.ne(0, 0), k.c(2));
    k.if_(k.ge(c0, c1), |k| {
        let first = k.add(k.mul(hkv, group), k.mul(sub, k.c(SPLIT_GROUP)));
        for g in 0..g_n as i64 {
            let ok = k.lt(k.add(k.mul(sub, k.c(SPLIT_GROUP)), k.c(g)), group);
            let h = k.add(first, k.c(g));
            let at = k.mul(k.add(k.mul(t, heads), h), k.c(ATTN_PARTS));
            let out = k.mul(k.mul(k.add(at, part), rec), k.c(4));
            k.for_(tid, rec, k.c(SPLIT_THREADS), |k, e| {
                k.if_(ok, |k| {
                    let v = k.sel_f(k.eq(e, k.c(0)), k.cf(f64::NEG_INFINITY), k.cf(0.0));
                    k.st_f(k.iptr(5, out), k.mul(e, k.c(4)), v);
                });
            });
        }
        k.ret();
    });
    // This thread's eight values of a row, and whether the head has them.
    let e0 = k.mul(sl, k.c(8));
    let mine = k.lt(e0, d);
    let scale = k.fparam(0);
    // The query heads of the group, each scaled once; a head past the group's
    // end scores zeros and is never written.
    let first = k.add(k.mul(hkv, group), k.mul(sub, k.c(SPLIT_GROUP)));
    let live: Vec<IntValue> =
        (0..g_n).map(|g| k.lt(k.add(k.mul(sub, k.c(SPLIT_GROUP)), k.c(g as i64)), group)).collect();
    let mut qv: Vec<[FloatValue; 8]> = Vec::new();
    for (g, ok) in live.iter().enumerate() {
        let vars: Vec<PointerValue> = (0..8).map(|_| k.var_f(0.0)).collect();
        let h = k.add(first, k.c(g as i64));
        k.if_(k.land(*ok, mine), |k| {
            for (i, v) in vars.iter().enumerate() {
                let x = k.load_t(0, [k.add(e0, k.c(i as i64)), t, h, k.c(0)]);
                k.set(*v, k.fmul(x, scale));
            }
        });
        qv.push(std::array::from_fn(|i| k.get_f(vars[i])));
    }
    let k_head = k.at(k.tp(1), k.mul(hkv, k.nb(1, 2)));
    let v_head = k.at(k.tp(2), k.mul(hkv, k.nb(2, 2)));
    let split = k.iparam(0);
    let k_spill = k.iptr(1, k.mul(hkv, k.nb(1, 2)));
    let v_spill = k.iptr(2, k.mul(hkv, k.nb(2, 2)));
    let (k_nb1, v_nb1) = (k.nb(1, 1), k.nb(2, 1));
    let maxes: Vec<PointerValue> = (0..g_n).map(|_| k.var_f(f64::NEG_INFINITY)).collect();
    let dens: Vec<PointerValue> = (0..g_n).map(|_| k.var_f(0.0)).collect();
    let accs: Vec<Vec<PointerValue>> =
        (0..g_n).map(|_| (0..8).map(|_| k.var_f(0.0)).collect()).collect();
    let h8 = ctx.f16_type().vec_type(8);
    let eight = |k: &K<'_, 'ctx>, row: PointerValue<'ctx>| -> [FloatValue<'ctx>; 8] {
        let out: Vec<PointerValue> = (0..8).map(|_| k.var_f(0.0)).collect();
        k.if_(mine, |k| {
            let v = k.load(h8, k.at(row, k.mul(e0, k.c(2))), 16).into_vector_value();
            for (i, o) in out.iter().enumerate() {
                let x = k.b.build_extract_element(v, k.c32(i as i64), "").unwrap();
                k.set(*o, k.b.build_float_ext(x.into_float_value(), k.f32t(), "").unwrap());
            }
        });
        std::array::from_fn(|i| k.get_f(out[i]))
    };
    let (i32t, f32t) = (k.i32t(), k.f32t());
    let shfl = k.intrinsic(
        "llvm.nvvm.shfl.sync.bfly.f32",
        f32t.fn_type(&[i32t.into(), f32t.into(), i32t.into(), i32t.into()], false),
    );
    // Every thread of a warp runs every pass, a cell past the piece's end
    // scored minus infinity, so the shuffles always find all 32.
    k.for_(c0, c1, k.c(SPLIT_SLOTS), |k, j0| {
        let j = k.add(j0, slot);
        let ok = k.lt(j, c1);
        let j = k.sel_i(ok, j, c0);
        let hidden = k.sel_f(ok, k.cf(0.0), k.cf(f64::NEG_INFINITY));
        let pj = k.paged(j, t);
        let kr = eight(k, k.cell_at(k_head, k_spill, split, pj, k_nb1));
        let vr = eight(k, k.cell_at(v_head, v_spill, split, pj, v_nb1));
        for g in 0..g_n {
            let mut s = k.cf(0.0);
            for i in 0..8 {
                s = k.fma(qv[g][i], kr[i], s);
            }
            for w in [8, 4, 2, 1] {
                let o =
                    k.callf(shfl, &[k.c32(-1).into(), s.into(), k.c32(w).into(), k.c32(31).into()]);
                s = k.fadd(s, o);
            }
            let s = k.fadd(s, hidden);
            let old = k.get_f(maxes[g]);
            let next = k.fmax(old, s);
            // Minus infinity on both sides gives zeros, never a NaN.
            let none = k.fcmp(FloatPredicate::OEQ, next, k.cf(f64::NEG_INFINITY));
            let base = k.sel_f(none, k.cf(0.0), next);
            let old_scale = k.exp(k.fsub(old, base));
            let wgt = k.exp(k.fsub(s, base));
            k.set(dens[g], k.fma(k.get_f(dens[g]), old_scale, wgt));
            for (i, a) in accs[g].iter().enumerate() {
                k.set(*a, k.fma(k.get_f(*a), old_scale, k.fmul(wgt, vr[i])));
            }
            k.set(maxes[g], next);
        }
    });
    // Each 16's softmaxes, into shared memory.
    let four = k.c(4);
    for g in 0..g_n {
        let at = k.mul(k.add(k.mul(slot, k.c(SPLIT_GROUP)), k.c(g as i64)), four);
        k.if_(k.eq(sl, k.c(0)), |k| {
            k.st_f(s_max, at, k.get_f(maxes[g]));
            k.st_f(s_den, at, k.get_f(dens[g]));
        });
        let row = k.mul(k.add(k.mul(slot, k.c(SPLIT_GROUP)), k.c(g as i64)), k.c(SPLIT_MAX_HEAD));
        for (i, a) in accs[g].iter().enumerate() {
            k.st_f(s_acc, k.mul(k.add(row, k.add(e0, k.c(i as i64))), four), k.get_f(*a));
        }
    }
    k.barrier();
    // Thread `e` gives value `e` of every head's partial; thread 0 also the
    // largest score and the sum.
    let rec = k.add(d, k.c(2));
    for (g, ok) in live.iter().enumerate() {
        k.if_(k.land(*ok, k.lt(tid, d)), |k| {
            let mut top = k.cf(f64::NEG_INFINITY);
            for s in 0..SPLIT_SLOTS {
                top = k.fmax(top, k.f(s_max, k.c((s * SPLIT_GROUP + g as i64) * 4)));
            }
            let none = k.fcmp(FloatPredicate::OEQ, top, k.cf(f64::NEG_INFINITY));
            let base = k.sel_f(none, k.cf(0.0), top);
            let (mut num, mut den) = (k.cf(0.0), k.cf(0.0));
            for s in 0..SPLIT_SLOTS {
                let at = (s * SPLIT_GROUP + g as i64) * 4;
                let f = k.exp(k.fsub(k.f(s_max, k.c(at)), base));
                den = k.fma(k.f(s_den, k.c(at)), f, den);
                let row = (s * SPLIT_GROUP + g as i64) * SPLIT_MAX_HEAD;
                num = k.fma(k.f(s_acc, k.mul(k.add(k.c(row), tid), four)), f, num);
            }
            let h = k.add(first, k.c(g as i64));
            let at = k.mul(k.add(k.mul(t, heads), h), k.c(ATTN_PARTS));
            let out = k.mul(k.mul(k.add(at, part), rec), four);
            k.st_f(k.iptr(5, out), k.mul(k.add(tid, k.c(2)), four), num);
            k.if_(k.eq(tid, k.c(0)), |k| {
                k.st_f(k.iptr(5, out), k.c(0), top);
                k.st_f(k.iptr(5, out), four, den);
            });
        });
    }
    k.finish();
}

/// Purpose: This function defines `k_attn_merge`, the second half of a step
/// of one token's attention: one block per query head and token adds up the
/// [`ATTN_PARTS`] partial softmaxes `k_attn_part` left at int 5, each scaled
/// by how far its largest score is below theirs, and thread `e` writes value
/// `e` of the head's output. `k_flash_attn_join` does it for the pieces
/// [`k_flash_attn_tc`] left, of which there are int 0, at most `most`.
fn k_attn_merge<'ctx>(ctx: &'ctx Context, m: &Module<'ctx>, name: &str, most: i64) {
    device_fns(ctx, m);
    let k = K::kernel(ctx, m, name);
    let item = k.block_id();
    k.if_(k.ge(item, k.count()), |k| k.ret());
    let tid = k.tid();
    let dv = k.ne(2, 0);
    let heads = k.ne(0, 2);
    let h = k.urem(item, heads);
    let t = k.udiv(item, heads);
    let four = k.c(4);
    let rec = k.mul(k.add(dv, k.c(2)), four);
    let fixed = name == "k_attn_merge";
    let pieces = if fixed { k.c(most) } else { k.iparam(0) };
    let first = k.mul(k.mul(k.add(k.mul(t, heads), h), pieces), rec);
    let base = k.iptr(5, first);
    k.if_(k.lt(tid, dv), |k| {
        // Every piece's score, sum and value first, so their loads are in
        // flight together, then the arithmetic.
        let val = k.mul(k.add(tid, k.c(2)), four);
        let parts: Vec<[FloatValue; 3]> = (0..most)
            .map(|p| {
                // A piece past the last reads the first, and counts for nothing.
                let there = if fixed { k.eq(k.c(0), k.c(0)) } else { k.lt(k.c(p), pieces) };
                let at = k.mul(k.sel_i(there, k.c(p), k.c(0)), rec);
                let score = k.sel_f(there, k.f(base, at), k.cf(f64::NEG_INFINITY));
                [score, k.f(base, k.add(at, four)), k.f(base, k.add(at, val))]
            })
            .collect();
        let mut top = k.cf(f64::NEG_INFINITY);
        for [score, _, _] in &parts {
            top = k.fmax(top, *score);
        }
        let none = k.fcmp(FloatPredicate::OEQ, top, k.cf(f64::NEG_INFINITY));
        let shift = k.sel_f(none, k.cf(0.0), top);
        let (mut num, mut den) = (k.cf(0.0), k.cf(0.0));
        for [score, sum, value] in &parts {
            let f = k.exp(k.fsub(*score, shift));
            den = k.fma(*sum, f, den);
            num = k.fma(*value, f, num);
        }
        let ok = k.fcmp(FloatPredicate::OGT, den, k.cf(0.0));
        let v = k.sel_f(ok, k.fdiv(num, den), k.cf(0.0));
        k.store_t([tid, h, t, k.c(0)], v);
    });
    k.finish();
}

/// The tokens one block of [`k_flash_attn_tile`] attends for, the cache cells
/// it reads at a time, and its threads: [`FA_LANES`] to a token.
pub const FA_TOKENS: i64 = 32;
const FA_CELLS: i64 = 16;
const FA_LANES: i64 = 8;
pub const FA_THREADS: i64 = FA_TOKENS * FA_LANES;
/// The widest head [`k_flash_attn_tile`] takes, which must also be a multiple
/// of 4; another runs [`k_flash_attn`].
pub const FA_MAX_HEAD: i64 = 128;
/// Shared memory rows are this many floats apart: four more than the widest
/// head, so a row starts on 16 bytes and neighboring rows start in different
/// banks.
const FA_ROW: i64 = FA_MAX_HEAD + 4;

/// Purpose: This function defines `k_flash_attn_tile`, flash_attn_ext for a
/// step of many tokens: the same op as [`k_flash_attn`], tiled the way
/// FlashAttention is. One block per query head and [`FA_TOKENS`] tokens, of
/// [`FA_THREADS`] threads, [`FA_LANES`] to a token. The block walks the cache
/// [`FA_CELLS`] cells at a time: it loads their keys and values into shared
/// memory once, every thread scores its token against two of the cells, four
/// values at a time, the threads of a token move its running softmax on by
/// the tile's scores, and each adds the tile's weighted values into its share
/// of the token's output, every eighth value, with the tile's weights held in
/// registers. So each cell is read once per block, not once per query token,
/// and a cell's score is one thread's dot product, not a warp's shuffle tree.
/// The query is scaled once, as it is loaded. Heads no wider than
/// [`FA_MAX_HEAD`] and a multiple of 4, with keys and values of one width.
fn k_flash_attn_tile<'ctx>(ctx: &'ctx Context, m: &Module<'ctx>) {
    device_fns(ctx, m);
    let shared = |name: &str, n: i64| {
        let ty = ctx.f32_type().array_type(n as u32);
        let g = m.add_global(ty, Some(AddressSpace::from(SHARED)), name);
        g.set_linkage(Linkage::Internal);
        g.set_initializer(&ty.get_undef());
        g.set_alignment(16);
        g.as_pointer_value()
    };
    let (sq, sk, sv, sp) = (
        shared("fat_q", FA_TOKENS * FA_ROW),
        shared("fat_k", FA_CELLS * FA_ROW),
        shared("fat_v", FA_CELLS * FA_ROW),
        shared("fat_p", FA_TOKENS * FA_CELLS),
    );
    let k = K::kernel(ctx, m, "k_flash_attn_tile");
    let item = k.block_id();
    k.if_(k.ge(item, k.count()), |k| k.ret());
    let tid = k.tid();
    let r = k.udiv(tid, k.c(FA_LANES));
    let ql = k.urem(tid, k.c(FA_LANES));
    let tokens = k.ne(0, 1);
    let tiles = k.udiv(k.add(tokens, k.c(FA_TOKENS - 1)), k.c(FA_TOKENS));
    let h = k.udiv(item, tiles);
    let t0 = k.mul(k.urem(item, tiles), k.c(FA_TOKENS));
    let t = k.add(t0, r);
    let live = k.lt(t, tokens);
    let d = k.ne(0, 0);
    let dv = k.ne(2, 0);
    let cells_at =
        k.b.build_int_to_ptr(k.iparam(6), k.ctx.ptr_type(AddressSpace::from(GLOBAL)), "").unwrap();
    let cells = k.load(k.i64t(), cells_at, 8).into_int_value();
    let n_kv = k.min(k.ne(1, 1), cells);
    let hkv = k.udiv(h, k.udiv(k.ne(0, 2), k.ne(1, 2)));
    let scale = k.fparam(0);
    let four = k.c(4);
    let row_bytes = k.c(FA_ROW * 4);
    // The block's queries, scaled, into shared memory.
    k.for_(tid, k.mul(k.c(FA_TOKENS), d), k.c(FA_THREADS), |k, i| {
        let (rr, e) = (k.udiv(i, d), k.urem(i, d));
        let tt = k.add(t0, rr);
        let v = k.var_f(0.0);
        k.if_(k.lt(tt, tokens), |k| k.set(v, k.fmul(k.load_t(0, [e, tt, h, k.c(0)]), scale)));
        k.st_f(sq, k.add(k.mul(rr, row_bytes), k.mul(e, four)), k.get_f(v));
    });
    let (kt, vt) = (k.ty(1), k.ty(2));
    let k_head = k.at(k.tp(1), k.mul(hkv, k.nb(1, 2)));
    let v_head = k.at(k.tp(2), k.mul(hkv, k.nb(2, 2)));
    let split = k.iparam(0);
    let k_spill = k.iptr(1, k.mul(hkv, k.nb(1, 2)));
    let v_spill = k.iptr(2, k.mul(hkv, k.nb(2, 2)));
    // The cells this thread's token sees, none past the last token.
    let sees = k.sel_i(live, k.min(n_kv, k.seen(k.sel_i(live, t, k.c(0)))), k.c(0));
    let (k_nb0, k_nb1, v_nb0, v_nb1) = (k.nb(1, 0), k.nb(1, 1), k.nb(2, 0), k.nb(2, 1));
    // An f16 cache packed along each cell, its rows on 16 bytes, as dovata
    // lays the usual one out, loads eight values at a time.
    let half8 = ctx.f16_type().vec_type(8);
    let aligned = |v: IntValue<'ctx>| k.eq(k.urem(v, k.c(16)), k.c(0));
    let packed = k.land(
        k.land(
            k.land(k.eq(kt, k.c(T_F16)), k.eq(vt, k.c(T_F16))),
            k.land(k.eq(k_nb0, k.c(2)), k.eq(v_nb0, k.c(2))),
        ),
        k.land(
            k.land(k.eq(k.urem(d, k.c(8)), k.c(0)), k.land(aligned(k_nb1), aligned(v_nb1))),
            k.land(
                aligned(k.b.build_ptr_to_int(k_head, k.i64t(), "").unwrap()),
                aligned(k.b.build_ptr_to_int(v_head, k.i64t(), "").unwrap()),
            ),
        ),
    );
    let neg = f64::NEG_INFINITY;
    let run_max = k.var_f(neg);
    let run_sum = k.var_f(0.0);
    let per = (FA_MAX_HEAD / FA_LANES) as usize;
    let out: Vec<PointerValue> = (0..per).map(|_| k.var_f(0.0)).collect();
    // Shuffles between the threads of a token.
    let (i32t, f32t) = (k.i32t(), k.f32t());
    let shfl_ty = f32t.fn_type(&[i32t.into(), f32t.into(), i32t.into(), i32t.into()], false);
    let shfl = k.intrinsic("llvm.nvvm.shfl.sync.bfly.f32", shfl_ty);
    let lanes = |k: &K<'_, 'ctx>, v: FloatValue<'ctx>, max: bool| {
        let mut v = v;
        let mut s = 1;
        while s < FA_LANES {
            let o = k.callf(shfl, &[k.c32(-1).into(), v.into(), k.c32(s).into(), k.c32(31).into()]);
            v = if max { k.fmax(v, o) } else { k.fadd(v, o) };
            s *= 2;
        }
        v
    };
    let per_cell = FA_CELLS / FA_LANES;
    k.for_(k.c(0), n_kv, k.c(FA_CELLS), |k, c0| {
        // The last tile's values are read before these are overwritten.
        k.barrier();
        k.if_else(
            packed,
            |k| {
                // Eight f16 values at a time, in one 16-byte load.
                let sixteenths = k.udiv(d, k.c(8));
                k.for_(tid, k.mul(k.c(FA_CELLS), sixteenths), k.c(FA_THREADS), |k, i| {
                    let (j, e8) = (k.udiv(i, sixteenths), k.urem(i, sixteenths));
                    let cell = k.add(c0, j);
                    let at = k.add(k.mul(j, row_bytes), k.mul(e8, k.c(32)));
                    let ok = k.lt(cell, n_kv);
                    for (src, over, nb1, dst) in
                        [(k_head, k_spill, k_nb1, sk), (v_head, v_spill, v_nb1, sv)]
                    {
                        let vals = k.var(half8.const_zero().into());
                        k.if_(ok, |k| {
                            let pc = k.paged(cell, k.c(0));
                            let p = k.at(k.cell_at(src, over, split, pc, nb1), k.mul(e8, k.c(16)));
                            k.b.build_store(vals, k.load(half8, p, 16)).unwrap();
                        });
                        let v = k.load(half8, vals, 16).into_vector_value();
                        for x in 0..8 {
                            let h =
                                k.b.build_extract_element(v, k.c32(x), "")
                                    .unwrap()
                                    .into_float_value();
                            let f = k.b.build_float_ext(h, k.f32t(), "").unwrap();
                            k.st_f(dst, k.add(at, k.c(x * 4)), f);
                        }
                    }
                });
            },
            |k| {
                k.for_(tid, k.mul(k.c(FA_CELLS), d), k.c(FA_THREADS), |k, i| {
                    let (j, e) = (k.udiv(i, d), k.urem(i, d));
                    let cell = k.add(c0, j);
                    let (kv, vv) = (k.var_f(0.0), k.var_f(0.0));
                    k.if_(k.lt(cell, n_kv), |k| {
                        let pc = k.paged(cell, k.c(0));
                        k.set(
                            kv,
                            k.elem_at(k.cell_at(k_head, k_spill, split, pc, k_nb1), k_nb0, kt, e),
                        );
                        k.set(
                            vv,
                            k.elem_at(k.cell_at(v_head, v_spill, split, pc, v_nb1), v_nb0, vt, e),
                        );
                    });
                    let at = k.add(k.mul(j, row_bytes), k.mul(e, four));
                    k.st_f(sk, at, k.get_f(kv));
                    k.st_f(sv, at, k.get_f(vv));
                });
            },
        );
        k.barrier();
        // This thread's scores: its token against cells per_cell ql onward,
        // four values of the head at a time.
        let qrow = k.mul(r, row_bytes);
        let cols: Vec<IntValue> =
            (0..per_cell).map(|c| k.add(k.mul(ql, k.c(per_cell)), k.c(c))).collect();
        let accs: Vec<PointerValue> = cols.iter().map(|_| k.var_f(0.0)).collect();
        k.for_(k.c(0), d, four, |k, e| {
            let off = k.mul(e, four);
            let qv = k.f4(sq, k.add(qrow, off));
            for (col, acc) in cols.iter().zip(&accs) {
                let kv = k.f4(sk, k.add(k.mul(*col, row_bytes), off));
                let mut a = k.get_f(*acc);
                for x in 0..4 {
                    a = k.fma(qv[x], kv[x], a);
                }
                k.set(*acc, a);
            }
        });
        let mut sc = Vec::new();
        for (col, acc) in cols.iter().zip(&accs) {
            let cell = k.add(c0, *col);
            sc.push(k.sel_f(k.lt(cell, sees), k.get_f(*acc), k.cf(neg)));
        }
        let mut top = sc[0];
        for x in &sc[1..] {
            top = k.fmax(top, *x);
        }
        let top = lanes(k, top, true);
        let old = k.get_f(run_max);
        let next = k.fmax(old, top);
        // Nothing seen yet: every weight and the rescale are 0 and 1, not NaN.
        let none = k.fcmp(FloatPredicate::OEQ, next, k.cf(neg));
        let safe = k.sel_f(none, k.cf(0.0), next);
        let alpha = k.sel_f(none, k.cf(1.0), k.exp(k.fsub(old, safe)));
        let mut sum = k.cf(0.0);
        for (col, s) in cols.iter().zip(&sc) {
            let p = k.sel_f(none, k.cf(0.0), k.exp(k.fsub(*s, safe)));
            sum = k.fadd(sum, p);
            k.st_f(sp, k.mul(k.add(k.mul(r, k.c(FA_CELLS)), *col), four), p);
        }
        let sum = lanes(k, sum, false);
        k.set(run_sum, k.fma(k.get_f(run_sum), alpha, sum));
        k.set(run_max, next);
        k.barrier();
        // The tile's weights for this token, in registers, then its share of
        // the token's output, every FA_LANES-th value from ql.
        let p_row = k.mul(r, k.c(FA_CELLS * 4));
        let ps: Vec<FloatValue> =
            (0..FA_CELLS).map(|j| k.f(sp, k.add(p_row, k.c(j * 4)))).collect();
        for (mi, o) in out.iter().enumerate() {
            let e = k.add(ql, k.c(FA_LANES * mi as i64));
            k.if_(k.lt(e, dv), |k| {
                let mut acc = k.cf(0.0);
                for (j, p) in ps.iter().enumerate() {
                    let v = k.f(sv, k.add(k.c(j as i64 * FA_ROW * 4), k.mul(e, four)));
                    acc = k.fma(*p, v, acc);
                }
                k.set(*o, k.fma(k.get_f(*o), alpha, acc));
            });
        }
    });
    k.if_(live, |k| {
        let den = k.get_f(run_sum);
        let ok = k.fcmp(FloatPredicate::OGT, den, k.cf(0.0));
        for (mi, o) in out.iter().enumerate() {
            let e = k.add(ql, k.c(FA_LANES * mi as i64));
            k.if_(k.lt(e, dv), |k| {
                k.store_t([e, h, t, k.c(0)], k.sel_f(ok, k.fdiv(k.get_f(*o), den), k.cf(0.0)));
            });
        }
    });
    k.finish();
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every kernel the plan names is an entry point of the PTX, built for
    /// [`SM`].
    #[test]
    fn every_kernel_is_an_entry_point() {
        let ptx = ptx().unwrap();
        assert!(ptx.contains(&format!(".target {SM}")), "{}", &ptx[..400.min(ptx.len())]);
        for name in KERNELS {
            assert!(ptx.contains(&format!(".entry {name}(")), "no entry point for {name}");
        }
    }

    /// The kernels went through the optimizer: no local stack slots are left
    /// in the hot kernels, which `mem2reg` and SROA turn into registers.
    #[test]
    fn the_kernels_are_optimized() {
        let ptx = ptx().unwrap();
        let body = |name: &str| {
            let start = ptx.find(&format!(".entry {name}(")).unwrap();
            let end = ptx[start..].find("\n}\n").map_or(ptx.len(), |e| start + e);
            ptx[start..end].to_string()
        };
        for name in ["k_mul_mat", "k_rms_norm", "k_flash_attn"] {
            let b = body(name);
            assert!(!b.contains(".local"), "{name} keeps locals on the stack:\n{b}");
        }
    }

    /// NVIDIA's driver compiles the PTX for this machine's GPU and finds every
    /// kernel in it. Skips, saying why, on a machine without the driver.
    #[test]
    fn the_driver_loads_the_ptx() {
        type Init = unsafe extern "C" fn(u32) -> i32;
        type DeviceGet = unsafe extern "C" fn(*mut i32, i32) -> i32;
        type Retain = unsafe extern "C" fn(*mut *mut u8, i32) -> i32;
        type SetCurrent = unsafe extern "C" fn(*mut u8) -> i32;
        type LoadEx =
            unsafe extern "C" fn(*mut *mut u8, *const u8, u32, *const i32, *const *mut u8) -> i32;
        type GetFunction = unsafe extern "C" fn(*mut *mut u8, *mut u8, *const u8) -> i32;
        // SAFETY: NVIDIA's driver library, called with the signatures cuda.h gives.
        unsafe {
            let Ok(lib) = libloading::Library::new("libcuda.so.1") else {
                eprintln!("skipped: no NVIDIA driver on this machine");
                return;
            };
            let init: libloading::Symbol<Init> = lib.get(b"cuInit").unwrap();
            if init(0) != 0 {
                eprintln!("skipped: the NVIDIA driver finds no GPU");
                return;
            }
            let get: libloading::Symbol<DeviceGet> = lib.get(b"cuDeviceGet").unwrap();
            let retain: libloading::Symbol<Retain> = lib.get(b"cuDevicePrimaryCtxRetain").unwrap();
            let set: libloading::Symbol<SetCurrent> = lib.get(b"cuCtxSetCurrent").unwrap();
            let load: libloading::Symbol<LoadEx> = lib.get(b"cuModuleLoadDataEx").unwrap();
            let func: libloading::Symbol<GetFunction> = lib.get(b"cuModuleGetFunction").unwrap();
            let mut dev = 0;
            assert_eq!(get(&mut dev, 0), 0);
            let mut ctx = std::ptr::null_mut();
            assert_eq!(retain(&mut ctx, dev), 0);
            assert_eq!(set(ctx), 0);
            let text = std::ffi::CString::new(ptx().unwrap()).unwrap();
            // CU_JIT_ERROR_LOG_BUFFER and its size, so a failure says why.
            let mut log = vec![0u8; 16384];
            let opts = [5i32, 6];
            let vals = [log.as_mut_ptr(), log.len() as *mut u8];
            let mut module = std::ptr::null_mut();
            let r = load(&mut module, text.as_ptr().cast(), 2, opts.as_ptr(), vals.as_ptr());
            let log = String::from_utf8_lossy(&log);
            assert_eq!(r, 0, "the driver refused the PTX: {}", log.trim_end_matches('\0'));
            for name in KERNELS {
                let c = std::ffi::CString::new(*name).unwrap();
                let mut f = std::ptr::null_mut();
                assert_eq!(func(&mut f, module, c.as_ptr().cast()), 0, "no kernel {name}");
            }
        }
    }
}
