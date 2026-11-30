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

use std::sync::OnceLock;

use inkwell::basic_block::BasicBlock;
use inkwell::builder::Builder;
use inkwell::context::Context;
use inkwell::module::{Linkage, Module};
use inkwell::passes::PassBuilderOptions;
use inkwell::targets::{
    CodeModel, FileType, InitializationConfig, RelocMode, Target, TargetTriple,
};
use inkwell::types::{BasicMetadataTypeEnum, BasicType, BasicTypeEnum};
use inkwell::values::{
    BasicMetadataValueEnum, BasicValue, BasicValueEnum, FloatValue, FunctionValue, IntValue,
    PointerValue,
};
use inkwell::{AddressSpace, FloatPredicate, IntPredicate, OptimizationLevel};

use crate::infer::plan::KERNELS;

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
const T_Q8_0: i64 = 8;
const T_Q4_K: i64 = 12;
const T_Q5_K: i64 = 13;
const T_Q6_K: i64 = 14;
const T_I64: i64 = 27;
const T_BF16: i64 = 30;
const T_I32: i64 = 26;

/// Purpose: This function gives the kernels as PTX, built once per compiler
/// process: every program carries the same text.
///
/// Outputs: the PTX, or LLVM's complaint.
pub fn ptx() -> Result<String, String> {
    static PTX: OnceLock<Result<String, String>> = OnceLock::new();
    PTX.get_or_init(build).clone()
}

/// Purpose: This function writes every kernel into a module, optimizes it,
/// and has LLVM's NVPTX backend write it as PTX.
fn build() -> Result<String, String> {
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
    let ctx = Context::create();
    let m = ctx.create_module("jade_kernels");
    m.set_triple(&triple);
    m.set_data_layout(&tm.get_target_data().get_data_layout());
    for name in KERNELS {
        match *name {
            "k_get_rows" => k_get_rows(&ctx, &m),
            "k_rms_norm" => k_rms_norm(&ctx, &m),
            "k_mul" => k_binary(&ctx, &m, name, Bin::Mul),
            "k_add" => k_binary(&ctx, &m, name, Bin::Add),
            "k_div" => k_binary(&ctx, &m, name, Bin::Div),
            "k_mul_mat" => k_mul_mat(&ctx, &m),
            "k_rope" => k_rope(&ctx, &m),
            "k_cpy" => k_cpy(&ctx, &m),
            "k_set_rows" => k_set_rows(&ctx, &m),
            "k_swiglu" => k_swiglu(&ctx, &m),
            "k_flash_attn" => k_flash_attn(&ctx, &m),
            "k_mul_mm" => k_mul_mm(&ctx, &m),
            "k_soft_max" => k_soft_max(&ctx, &m),
            "k_argsort" => k_argsort(&ctx, &m),
            "k_sum_rows" => k_sum_rows(&ctx, &m),
            "k_clamp" => k_clamp(&ctx, &m),
            "k_mul_mat_id" => k_mul_mat_id(&ctx, &m),
            "k_mul_mm_id" => k_mul_mm_id(&ctx, &m),
            other => return Err(format!("internal compiler error: no NVIDIA kernel {other}")),
        }
    }
    m.verify().map_err(|e| format!("internal compiler error: the NVIDIA kernels: {e}"))?;
    m.run_passes(PIPELINE, &tm, PassBuilderOptions::create())
        .map_err(|e| format!("optimizing the NVIDIA kernels: {e}"))?;
    let buf = tm
        .write_to_memory_buffer(&m, FileType::Assembly)
        .map_err(|e| format!("writing the NVIDIA kernels as PTX: {e}"))?;
    Ok(String::from_utf8_lossy(buf.as_slice()).into_owned())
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
        let wide = self.lor(self.eq(wt, self.c(T_Q4_K)), self.eq(wt, self.c(T_Q5_K)));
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
    /// The place of an i32's lowest set bit, which must have one.
    fn ctz(&self, v: IntValue<'ctx>) -> IntValue<'ctx> {
        let i32t = self.i32t();
        let ty = i32t.fn_type(&[i32t.into(), self.ctx.bool_type().into()], false);
        let f = self.intrinsic("llvm.cttz.i32", ty);
        let t = self.ctx.bool_type().const_int(1, false);
        self.call(f, &[v.into(), t.into()]).expect("a place").into_int_value()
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

    /// `while (cond()) body()`.
    fn while_(&self, cond: impl FnOnce(&Self) -> IntValue<'ctx>, body: impl FnOnce(&Self)) {
        let test = self.ctx.append_basic_block(self.func, "while");
        let inner = self.ctx.append_basic_block(self.func, "body");
        let end = self.ctx.append_basic_block(self.func, "done");
        self.b.build_unconditional_branch(test).unwrap();
        self.b.position_at_end(test);
        let c = cond(self);
        self.b.build_conditional_branch(c, inner, end).unwrap();
        self.b.position_at_end(inner);
        body(self);
        if self.no_terminator() {
            self.b.build_unconditional_branch(test).unwrap();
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

    // ── tensors ─────────────────────────────────────────────────────────

    /// Element `(i0, i1, i2, i3)` of tensor `slot` as an f32.
    fn load_t(&self, slot: usize, i: [IntValue<'ctx>; 4]) -> FloatValue<'ctx> {
        let f = self.m.get_function("load_elem").expect("defined first");
        let mut args: Vec<BasicMetadataValueEnum> =
            vec![self.tp(slot).into(), self.ty(slot).into()];
        args.extend((0..4).map(|d| BasicMetadataValueEnum::from(self.nb(slot, d))));
        args.extend(i.iter().map(|v| BasicMetadataValueEnum::from(*v)));
        self.callf(f, &args)
    }
    /// Writes element `(i0, i1, i2, i3)` of the destination.
    fn store_t(&self, i: [IntValue<'ctx>; 4], v: FloatValue<'ctx>) {
        let f = self.m.get_function("store_elem").expect("defined first");
        let mut args: Vec<BasicMetadataValueEnum> = vec![self.tp(4).into(), self.ty(4).into()];
        args.extend((0..4).map(|d| BasicMetadataValueEnum::from(self.nb(4, d))));
        args.extend(i.iter().map(|v| BasicMetadataValueEnum::from(*v)));
        args.push(v.into());
        self.call(f, &args);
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
                let q = s.m.get_function("quant_at").expect("defined first");
                s.set(out, s.callf(q, &[row.into(), k.into(), ty.into()]));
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
        ],
        false,
    );
    let (row, idx, ty) = (k.pp(0), k.pi(1), k.pi(2));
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
    ps.extend(std::iter::repeat_n(i64t, 9));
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
    let v = k.callf(q, &[row.into(), i[0].into(), ty.into()]);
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
const QUANTS: [i64; 5] = [T_Q8_0, T_Q4_0, T_Q4_K, T_Q5_K, T_Q6_K];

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
        let zero = self.cf(0.0);
        match wt {
            T_Q8_0 => {
                let b = self.at(w, self.mul(self.udiv(k0, self.c(32)), self.c(34)));
                let d = self.h(b, self.c(0));
                // Signed bytes: flipping the top bit adds 128.
                let q = self.bytes32(self.at(b, self.c(2)), 2);
                let q = q
                    .iter()
                    .map(|u| self.small_f(self.b.build_xor(*u, self.c32(0x80), "").unwrap(), 128.0))
                    .collect();
                (q, [d, d], zero)
            }
            T_Q4_0 => {
                let b = self.at(w, self.mul(self.udiv(k0, self.c(32)), self.c(18)));
                let d = self.h(b, self.c(0));
                let bytes = self.bytes32(self.at(b, self.c(2)), 2);
                let mut q = Vec::new();
                for v in &bytes[..16] {
                    q.push(self.small_f(self.and(*v, self.c32(0xF)), 8.0));
                }
                for v in &bytes[..16] {
                    q.push(self.small_f(self.lshr(*v, self.c32(4)), 8.0));
                }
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
                        self.small_f(v, 0.0)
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
                        self.small_f(self.or(lo, self.shl(hi, self.c32(4))), 32.0)
                    })
                    .collect();
                // The first 16 values have one scale and the last 16 the next.
                let d = self.h(b, self.c(208));
                let first = self.fmul(d, self.itof(self.s8(b, sc)));
                let second = self.fmul(d, self.itof(self.s8(b, self.add(sc, self.c(1)))));
                (q, [first, second], zero)
            }
            _ => unreachable!("not a block type"),
        }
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
        let xv = self.load32(x, xnb, xt, k0, len);
        let out = self.var_f(0.0);
        let float_ty = self.lor(
            self.eq(wt, self.c(T_F32)),
            self.lor(self.eq(wt, self.c(T_F16)), self.eq(wt, self.c(T_BF16))),
        );
        self.if_(float_ty, |k| {
            for (l, x) in xv.iter().enumerate() {
                k.if_(k.lt(k.c(l as i64), len), |k| {
                    let wv = k.float_at(w, wnb, wt, k.add(k0, k.c(l as i64)));
                    k.set(out, k.fma(wv, *x, k.get_f(out)));
                });
            }
        });
        for t in QUANTS {
            self.if_(self.eq(wt, self.c(t)), |k| {
                // sum(scale * q * x - low * x): the 32 share each term's factor.
                let (q, scale, low) = k.quants32(w, t, k0);
                let (mut first, mut second, mut xs) = (k.cf(0.0), k.cf(0.0), k.cf(0.0));
                for (l, x) in xv.iter().enumerate() {
                    if l < 16 {
                        first = k.fma(q[l], *x, first);
                    } else {
                        second = k.fma(q[l], *x, second);
                    }
                    if t == T_Q4_K || t == T_Q5_K {
                        xs = k.fadd(xs, *x);
                    }
                }
                let v = k.fadd(k.fmul(scale[0], first), k.fmul(scale[1], second));
                let v = if t == T_Q4_K || t == T_Q5_K { k.fsub(v, k.fmul(low, xs)) } else { v };
                k.set(out, v);
            });
        }
        self.get_f(out)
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

/// Purpose: This function defines `k_rms_norm`: one warp per row, each thread
/// taking every 32nd value.
fn k_rms_norm<'ctx>(ctx: &'ctx Context, m: &Module<'ctx>) {
    device_fns(ctx, m);
    let k = K::kernel(ctx, m, "k_rms_norm");
    let row = k.lshr(k.gid(), k.c(5));
    let lane = k.lane();
    // A whole warp has the same row, so it leaves together.
    k.if_(k.ge(row, k.count()), |k| k.ret());
    let rows = k.ne(4, 1);
    let i1 = k.urem(row, rows);
    let rest = k.udiv(row, rows);
    let i2 = k.urem(rest, k.ne(4, 2));
    let i3 = k.udiv(rest, k.ne(4, 2));
    let n = k.ne(0, 0);
    let sum = k.var_f(0.0);
    k.for_(lane, n, k.c(32), |k, j| {
        let x = k.load_t(0, [j, i1, i2, i3]);
        k.set(sum, k.fma(x, x, k.get_f(sum)));
    });
    let total = k.warp_sum(k.get_f(sum));
    let mean = k.fdiv(total, k.itof(n));
    let scale = k.fdiv(k.cf(1.0), k.sqrt(k.fadd(mean, k.fparam(0))));
    k.for_(lane, n, k.c(32), |k, j| {
        let x = k.load_t(0, [j, i1, i2, i3]);
        k.store_t([j, i1, i2, i3], k.fmul(x, scale));
    });
    k.finish();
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
            let first = k.sel_i(
                desc,
                k.fcmp(FloatPredicate::OGT, u, v),
                k.fcmp(FloatPredicate::OLT, u, v),
            );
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

/// Purpose: This function defines `k_mul_mat` for a step of one token: each
/// output is the dot product of a row of src0 and a column of src1, src0's
/// batch dimensions broadcast over src1's. One warp per output: thread `lane`
/// takes the row's 32-value chunks `lane`, `lane + 32` and so on.
fn k_mul_mat<'ctx>(ctx: &'ctx Context, m: &Module<'ctx>) {
    device_fns(ctx, m);
    let k = K::kernel(ctx, m, "k_mul_mat");
    let out = k.lshr(k.gid(), k.c(5));
    k.if_(k.ge(out, k.count()), |k| k.ret());
    let i = k.unflatten(out, 4);
    let b2 = k.udiv(i[2], k.udiv(k.ne(4, 2), k.ne(0, 2)));
    let b3 = k.udiv(i[3], k.udiv(k.ne(4, 3), k.ne(0, 3)));
    let w = k.at(
        k.tp(0),
        k.add(k.mul(i[0], k.nb(0, 1)), k.add(k.mul(b2, k.nb(0, 2)), k.mul(b3, k.nb(0, 3)))),
    );
    let x = k.at(
        k.tp(1),
        k.add(k.mul(i[1], k.nb(1, 1)), k.add(k.mul(i[2], k.nb(1, 2)), k.mul(i[3], k.nb(1, 3)))),
    );
    let total = k.warp_dot(w, x);
    k.if_(k.eq(k.lane(), k.c(0)), |k| k.store_t(i, total));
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
    let w = k.at(k.tp(0), k.add(k.mul(i[0], k.nb(0, 1)), k.mul(e, k.nb(0, 2))));
    let col = k.urem(i[1], k.ne(1, 1));
    let x = k.at(k.tp(1), k.add(k.mul(col, k.nb(1, 1)), k.mul(i[2], k.nb(1, 2))));
    let total = k.warp_dot(w, x);
    k.if_(k.eq(k.lane(), k.c(0)), |k| k.store_t(i, total));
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
    ///
    /// Outputs: the sixteen sums, as locals.
    fn mm_tile(
        &self,
        sa: PointerValue<'ctx>,
        sb: PointerValue<'ctx>,
        mine: PointerValue<'ctx>,
        have: IntValue<'ctx>,
    ) -> Vec<PointerValue<'ctx>> {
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
        self.for_(self.c(0), k_n, self.c(TILE), |k, k0| {
            let len = k.min(k.sub(k_n, k0), k.c(TILE));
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
    let acc = k.mm_tile(sa, sb, p, have);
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

/// Purpose: This function defines `k_mul_mm_id`, `mul_mat_id` for a step of
/// more than one token, as `k_mul_mat_id` computes it. One block of two warps
/// per expert and tile of 32 of its rows. The block finds the (expert slot,
/// token) pairs that picked its expert, in order, 32 at a time: warp 0 reads
/// 32 ids at a time and keeps the matches, a vote saying which threads have
/// one and a count of the bits below each saying where it goes. Each 32 pairs
/// are a tile of columns, multiplied as [`K::mm_tile`] says, so each expert's
/// weights are decoded once per 32 tokens that picked it, and an expert no
/// token picked is never read.
fn k_mul_mm_id<'ctx>(ctx: &'ctx Context, m: &Module<'ctx>) {
    device_fns(ctx, m);
    let sa = shared_array(m, ctx.f32_type(), TILE * (TILE + 1), "mmid_a");
    let sb = shared_array(m, ctx.f32_type(), TILE * (TILE + 1), "mmid_b");
    // The tile's pairs, as u + U * t; then how many there are, and where the
    // search for the next tile's starts.
    let list = shared_array(m, ctx.i32_type(), TILE, "mmid_list");
    let state = shared_array(m, ctx.i64_type(), 2, "mmid_state");
    let k = K::kernel(ctx, m, "k_mul_mm_id");
    let item = k.block_id();
    k.if_(k.ge(item, k.count()), |k| k.ret());
    let lane = k.lane();
    let warp = k.udiv(k.tid(), k.c(32));
    let is_w = k.eq(warp, k.c(0));
    let col0 = k.mul(warp, k.c(16));
    let rows = k.ne(4, 0);
    let row_tiles = k.udiv(k.add(rows, k.c(TILE - 1)), k.c(TILE));
    let r0 = k.mul(k.urem(item, row_tiles), k.c(TILE));
    let e = k.udiv(item, row_tiles);
    let n_used = k.ne(2, 0);
    let total = k.mul(n_used, k.ne(2, 1));
    let cursor = k.var(k.c(0).into());
    let st = |k: &K<'_, 'ctx>, i: i64| k.at(state, k.c(i * 8));
    let slot = |k: &K<'_, 'ctx>, j: IntValue<'ctx>| k.at(list, k.mul(j, k.c(4)));
    let pair = |k: &K<'_, 'ctx>, p: IntValue<'ctx>| (k.urem(p, n_used), k.udiv(p, n_used));
    k.while_(
        |k| k.lt(k.get_i(cursor), total),
        |k| {
            // Warp 0 finds the next tile's pairs.
            k.if_(is_w, |k| {
                let cnt = k.var(k.c(0).into());
                let cur = k.var(k.get_i(cursor).into());
                k.while_(
                    |k| k.land(k.lt(k.get_i(cur), total), k.lt(k.get_i(cnt), k.c(TILE))),
                    |k| {
                        let p = k.add(k.get_i(cur), lane);
                        let ok = k.lt(p, total);
                        let id = k.var(k.c(-1).into());
                        k.if_(ok, |k| {
                            let (u, t) = pair(k, p);
                            k.set(id, k.index_t(2, u, t));
                        });
                        let hit = k.land(ok, k.eq(k.get_i(id), e));
                        let mask = k.ballot(hit);
                        let rank = k.wide(k.popc(k.and(mask, k.lanemask_lt())));
                        let room = k.sub(k.c(TILE), k.get_i(cnt));
                        k.if_(k.land(hit, k.lt(rank, room)), |k| {
                            let at = slot(k, k.add(k.get_i(cnt), rank));
                            k.b.build_store(at, k.narrow(p)).unwrap().set_alignment(4).unwrap();
                        });
                        let hits = k.wide(k.popc(mask));
                        // Every thread reaches the second vote, whichever way
                        // the tile fills.
                        let over = k.ballot(k.land(hit, k.ge(rank, room)));
                        k.if_else(
                            k.ge(room, hits),
                            |k| {
                                k.set(cnt, k.add(k.get_i(cnt), hits));
                                k.set(cur, k.add(k.get_i(cur), k.c(32)));
                            },
                            |k| {
                                // The tile is full: the next search starts at
                                // the first match it had no room for.
                                k.set(cnt, k.c(TILE));
                                k.set(cur, k.add(k.get_i(cur), k.wide(k.ctz(over))));
                            },
                        );
                    },
                );
                k.if_(k.eq(lane, k.c(0)), |k| {
                    k.set(st(k, 0), k.get_i(cnt));
                    k.set(st(k, 1), k.min(k.get_i(cur), total));
                });
            });
            k.barrier();
            let cnt = k.load(k.i64t(), st(k, 0), 8).into_int_value();
            k.set(cursor, k.load(k.i64t(), st(k, 1), 8).into_int_value());
            k.if_(k.lt(k.c(0), cnt), |k| {
                // Warp 0's rows of the expert; warp 1's columns, one per pair.
                let r = k.add(r0, lane);
                let w = k.at(k.tp(0), k.add(k.mul(r, k.nb(0, 1)), k.mul(e, k.nb(0, 2))));
                let x = k.var(k.tp(1).into());
                let have_x = k.lt(lane, cnt);
                let is_x = k.b.build_not(is_w, "").unwrap();
                k.if_(k.land(is_x, have_x), |k| {
                    let at = slot(k, lane);
                    let p = k.wide(k.load(k.i32t(), at, 4).into_int_value());
                    let (u, t) = pair(k, p);
                    let col = k.urem(u, k.ne(1, 1));
                    let off = k.add(k.mul(col, k.nb(1, 1)), k.mul(t, k.nb(1, 2)));
                    k.set(x, k.at(k.tp(1), off));
                });
                let xp = k.b.build_load(k.tp(1).get_type(), x, "").unwrap().into_pointer_value();
                let mine = k.b.build_select(is_w, w, xp, "").unwrap().into_pointer_value();
                let have = k.sel_i(is_w, k.lt(r, rows), have_x);
                let acc = k.mm_tile(sa, sb, mine, have);
                k.if_(k.lt(r, rows), |k| {
                    for (j, v) in acc.iter().enumerate() {
                        let c = k.add(col0, k.c(j as i64));
                        k.if_(k.lt(c, cnt), |k| {
                            let at = slot(k, c);
                            let p = k.wide(k.load(k.i32t(), at, 4).into_int_value());
                            let (u, t) = pair(k, p);
                            k.store_t([r, u, t, k.c(0)], k.get_f(*v));
                        });
                    }
                });
            });
            // Every thread is done with the list before warp 0 writes the next.
            k.barrier();
        },
    );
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
    let v = k.load_t(1, i);
    k.store_t([i[0], r, i[2], i[3]], v);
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
/// 1], k [D, KV, Hkv, 1], v [Dv, KV, Hkv, 1], mask [KV, T]) → dst [Dv, H, T,
/// 1], with f[0] the scale. One block per query head and token. Each of its
/// [`ATTN_WARPS`] warps keeps a softmax of its own over every 16th cell, in
/// one pass: thread `lane` holds values `lane`, `lane + 32` and so on of the
/// query and of the output, up to eight each, since a head is at most 256
/// wide. Then the warps' sums meet in shared memory, each scaled by how far
/// its largest score is below the block's. Only the first `i[6]` cells hold
/// tokens, read from the address in `i[6]`; the mask hides every cell past
/// them. Splitting the cells is what
/// keeps a step of one token from leaving the GPU nearly idle: one warp per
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
    let n_kv = k.min(k.ne(1, 1), cells);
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
    // This head's cache and this token's mask row, found once; each cell is
    // then one stride further on.
    let k_head = k.at(k.tp(1), k.mul(hkv, k.nb(1, 2)));
    let v_head = k.at(k.tp(2), k.mul(hkv, k.nb(2, 2)));
    let m_row = k.at(k.tp(3), k.mul(t, k.nb(3, 1)));
    let (k_nb0, k_nb1, v_nb0, v_nb1, m_nb0) =
        (k.nb(1, 0), k.nb(1, 1), k.nb(2, 0), k.nb(2, 1), k.nb(3, 0));
    let (kt, vt, mt) = (k.ty(1), k.ty(2), k.ty(3));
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
        let mk = k.float_at(m_row, m_nb0, mt, j);
        k.if_(k.fcmp(FloatPredicate::OGT, mk, k.cf(f64::NEG_INFINITY)), |k| {
            let k_cell = k.at(k_head, k.mul(j, k_nb1));
            let s = k.var_f(0.0);
            for (m, q) in qv.iter().enumerate() {
                let e = elem(m as i64);
                k.if_(k.lt(e, dk), |k| k.set(s, k.fma(*q, read(k, true, k_cell, e), k.get_f(s))));
            }
            let s = k.fadd(k.fmul(k.warp_sum(k.get_f(s)), scale), mk);
            let old = k.get_f(running_max);
            let next = k.fmax(old, s);
            let old_scale = k.exp(k.fsub(old, next));
            let wgt = k.exp(k.fsub(s, next));
            k.set(denom, k.fma(k.get_f(denom), old_scale, wgt));
            let v_cell = k.at(v_head, k.mul(j, v_nb1));
            for (m, a) in acc.iter().enumerate() {
                let e = elem(m as i64);
                k.if_(k.lt(e, dv), |k| {
                    k.set(
                        *a,
                        k.fma(k.get_f(*a), old_scale, k.fmul(wgt, read(k, false, v_cell, e))),
                    );
                });
            }
            k.set(running_max, next);
        });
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
                    if is_k { k.float_at(at, k_nb0, kt, e) } else { k.float_at(at, v_nb0, vt, e) }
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
