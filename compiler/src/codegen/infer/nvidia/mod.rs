//! The NVIDIA GPU: kernels built through LLVM's NVPTX backend, in
//! `kernels.rs`, and the host code that runs them, here.
//!
//! - *`map`* opens NVIDIA's driver, `libcuda.so.1`, with `dlopen`, so a
//!   program that never runs a model, or runs on a machine without the driver,
//!   links nothing more. It writes the program's lease in the model's clients
//!   directory and reads dovata's record again, so either dovata sees the
//!   lease before it frees the model's VRAM, or the program sees the record
//!   gone and opens nothing. Then it opens each region with
//!   `cuIpcOpenMemHandle`, from the handle dovata's record gave at build time,
//!   on the GPU at the record's PCI bus id, in that GPU's primary context.
//!   The weights that did not fit in VRAM are in a shared memory object
//!   instead: it maps that with `shm_open` and `mmap`, and registers the
//!   mapping with `cuMemHostRegister` so the kernels read it over PCIe.
//! - *`setup`* loads the PTX, which the driver compiles for the card, finds
//!   each kernel, and allocates the page-locked staging buffer the step's
//!   inputs and the logits cross PCIe through.
//! - *`step`* copies the inputs up, launches one kernel per op in the plan's
//!   table, and copies the logits down, which waits for the last kernel.
//!
//! The current context is a thread's, and a program's tasks run on threads of
//! their own, so every entry point makes the model's context current first.

mod experts;
mod grow;
pub(crate) mod kernels;
#[cfg(test)]
mod tests;

use inkwell::attributes::{Attribute, AttributeLoc};
use inkwell::module::Linkage;
use inkwell::types::{BasicMetadataTypeEnum, FunctionType};
use inkwell::values::{BasicMetadataValueEnum, FunctionValue, IntValue, PointerValue};

use crate::codegen::libcache::shared::Slot;
use crate::codegen::{Cx, F};
use crate::infer::plan::{
    Addr, KERNELS, MUL_MM, MUL_MM_ID, NORM, OP_WORDS, SSM_CONV, SSM_SCAN, threads,
};
use crate::mir::Ty;
use kernels::abi;

/// The words of a row of [`Cx::cu_cache_table`].
const CACHE_COLS: usize = 6;

/// The driver functions a program calls, each looked up once with `dlsym`.
const DRIVER: &[&str] = &[
    "cuInit",
    "cuDeviceGetByPCIBusId",
    "cuDeviceGetAttribute",
    "cuDevicePrimaryCtxRetain",
    "cuDevicePrimaryCtxSetFlags_v2",
    "cuCtxSetCurrent",
    "cuIpcOpenMemHandle_v2",
    "cuModuleLoadData",
    "cuModuleGetFunction",
    "cuMemAllocHost_v2",
    "cuMemcpyHtoD_v2",
    "cuMemcpyDtoH_v2",
    "cuLaunchKernel",
    "cuGetErrorString",
    "cuMemAlloc_v2",
    "cuStreamCreate",
    "cuStreamSynchronize",
    "cuMemcpyHtoDAsync_v2",
    "cuMemcpyDtoHAsync_v2",
    "cuStreamBeginCapture_v2",
    "cuStreamEndCapture",
    "cuGraphInstantiateWithFlags",
    "cuGraphUpload",
    "cuGraphLaunch",
    "cuMemHostRegister_v2",
    "cuMemAddressReserve",
    "cuMemImportFromShareableHandle",
    "cuMemMap",
    "cuMemSetAccess",
    "cuMemHostGetDevicePointer_v2",
    "cuMemcpyDtoDAsync_v2",
    "cuMemsetD32_v2",
    "cuMemsetD32Async",
    "cuEventCreate",
    "cuEventRecord",
    "cuStreamWaitEvent",
];

/// `CU_STREAM_NON_BLOCKING`: the step's stream does not wait on the legacy
/// default stream.
const STREAM_NON_BLOCKING: i64 = 1;

/// `CU_CTX_SCHED_BLOCKING_SYNC`: a wait for the GPU blocks the thread.
const SCHED_BLOCKING_SYNC: i64 = 4;
/// `cuDeviceGetAttribute`'s number for the GPU's multiprocessors.
const MULTIPROCESSOR_COUNT: i64 = 16;

/// `CU_STREAM_CAPTURE_MODE_THREAD_LOCAL`: capturing the step's stream stops
/// no other thread from calling the driver.
const CAPTURE_THREAD_LOCAL: i64 = 1;

/// `CU_IPC_MEM_LAZY_ENABLE_PEER_ACCESS`, the one flag `cuIpcOpenMemHandle`
/// takes.
const LAZY_ENABLE_PEER_ACCESS: i64 = 1;

/// Linux's `RTLD_NOW`.
const RTLD_NOW: i64 = 2;

/// `CU_MEMHOSTREGISTER_DEVICEMAP` and `CU_MEMHOSTREGISTER_READ_ONLY`: host
/// memory registered with the driver gets a device address, and the GPU only
/// reads it.
const HOST_REGISTER_DEVICEMAP: i64 = 0x02;
const HOST_REGISTER_READ_ONLY: i64 = 0x08;

/// Where Linux's `struct stat` keeps a file's mode, its owner and its size,
/// which differ between x86-64 and aarch64.
const STAT_MODE: i64 = if cfg!(target_arch = "aarch64") { 16 } else { 24 };
const STAT_UID: i64 = if cfg!(target_arch = "aarch64") { 24 } else { 28 };
const STAT_SIZE: i64 = 48;

/// Linux's open flags: read-only, write-only, read-write, create, truncate,
/// close-on-exec.
const O_RDONLY: i64 = 0;
const O_WRONLY: i64 = 1;
const O_RDWR: i64 = 2;
const O_CREAT: i64 = 0o100;
const O_TRUNC: i64 = 0o1000;
const O_CLOEXEC: i64 = 0o2000000;

/// Purpose: This function formats a byte count in GiB with one decimal, for a
/// message.
fn gib_text(bytes: i64) -> String {
    format!("{:.1} GiB", bytes as f64 / f64::from(1u32 << 30))
}

/// The most of dovata's record a program reads back to check it.
const RECORD_BYTES: i64 = 1 << 20;

/// Purpose: This struct holds where each input and the picked tokens sit in
/// the staging buffer, in bytes.
struct Stage {
    tokens: i64,
    positions: i64,
    k_cells: i64,
    v_cells: i64,
    out_ids: i64,
    cells: i64,
    /// Each row's grammar state, an i64, -1 for none, which `k_pick` reads.
    states: i64,
    /// The token `k_pick` picked for each row, an i32.
    picks: i64,
    /// A quantized cache's rotations, after the picks.
    rot: Vec<i64>,
    /// The step's page tables, which attention reads its cells through:
    /// two i32s a token, then each sequence's pages (see
    /// [`Cx::cu_table_words`]).
    pages: i64,
    /// Each token's rows of recurrent state, two i32s, for a model with Mamba
    /// layers.
    state_rows: i64,
    bytes: i64,
}

impl<'ctx> Cx<'ctx> {
    /// Purpose: This function gives the most i32 words of a step's page
    /// tables: for each of the plan's most tokens, where its sequence's pages
    /// start and how many cells it holds, then the pages of one sequence for
    /// each member of the largest batch. See design/dovata-batching.md.
    fn cu_table_words(&self) -> i64 {
        let p = self.plan();
        2 * p.n_tokens + self.batch_max() * (p.n_ctx / p.page)
    }

    /// Purpose: This function lays out the staging buffer: room for a step of
    /// the plan's most tokens, then a row's grammar state and picked token for
    /// each member of the largest batch.
    fn cu_stage_layout(&self) -> Stage {
        let p = self.plan();
        let n = p.n_tokens;
        let up = |x: i64| (x + 15) / 16 * 16;
        let tokens = 0;
        let positions = up(tokens + n * 4);
        let k_cells = up(positions + n * 4);
        let v_cells = up(k_cells + n * 8);
        let out_ids = up(v_cells + n * 8);
        let cells = up(out_ids + n * 4);
        let states = up(cells + 8);
        let picks = up(states + 8 * self.batch_max());
        let mut at = up(picks + 4 * self.batch_max());
        let mut rot = Vec::new();
        for (_, n) in &p.rot {
            rot.push(at);
            at = up(at + n * n * 4);
        }
        let pages = at;
        let state_rows = up(pages + self.cu_table_words() * 4);
        let at = match p.states {
            Some(_) => up(state_rows + n * 8),
            None => state_rows,
        };
        Stage {
            tokens,
            positions,
            k_cells,
            v_cells,
            out_ids,
            cells,
            states,
            picks,
            rot,
            pages,
            state_rows,
            bytes: at,
        }
    }

    /// Purpose: This function returns where the step writes input `a` before
    /// it copies the inputs up: its place in the staging buffer.
    pub(super) fn cu_input(&self, f: &F<'_, 'ctx>, a: Addr) -> PointerValue<'ctx> {
        let p = self.plan();
        let s = self.cu_stage_layout();
        let off = [
            (p.tokens, s.tokens),
            (p.positions, s.positions),
            (p.k_cells, s.k_cells),
            (p.v_cells, s.v_cells),
            (p.out_ids, s.out_ids),
        ]
        .iter()
        .copied()
        .chain(p.states.map(|r| (r.input, s.state_rows)))
        .chain(p.rot.iter().zip(&s.rot).map(|((at, _), o)| (*at, *o)))
        .find(|(at, _)| *at == a)
        .map(|(_, o)| o)
        .expect("one of the step's inputs");
        f.at_c(f.load_ptr(self.infer_global("jade.cu.stage", Slot::Ptr)), off)
    }

    /// Purpose: This function gives the words of one of `k_pick`'s mask rows:
    /// `n_vocab` bits rounded up to 32, as the grammars' tables have.
    fn pick_words(&self) -> i64 {
        (self.plan().n_vocab + 31) / 32
    }

    /// Purpose: This function returns where the host writes each row's
    /// grammar state, i64s, before a step.
    pub(super) fn cu_states(&self, f: &F<'_, 'ctx>) -> PointerValue<'ctx> {
        let s = self.cu_stage_layout();
        f.at_c(f.load_ptr(self.infer_global("jade.cu.stage", Slot::Ptr)), s.states)
    }

    /// Purpose: This function returns where the host reads each row's picked
    /// token, i32s, once a step is done.
    pub(super) fn cu_picks(&self, f: &F<'_, 'ctx>) -> PointerValue<'ctx> {
        let s = self.cu_stage_layout();
        f.at_c(f.load_ptr(self.infer_global("jade.cu.stage", Slot::Ptr)), s.picks)
    }

    /// Purpose: This function gives a driver function's C signature, from
    /// `cuda.h`. Handles and device addresses are pointers and `i64`s; every
    /// function returns a `CUresult`.
    fn cu_type(&self, name: &str) -> FunctionType<'ctx> {
        let (i32t, i64t, ptr) = (self.i32t(), self.i64t(), self.ptrt());
        let ps: Vec<BasicMetadataTypeEnum> = match name {
            "cuInit" => vec![i32t.into()],
            "cuDeviceGetByPCIBusId" => vec![ptr.into(), ptr.into()],
            "cuDeviceGetAttribute" => vec![ptr.into(), i32t.into(), i32t.into()],
            "cuDevicePrimaryCtxRetain" => vec![ptr.into(), i32t.into()],
            "cuDevicePrimaryCtxSetFlags_v2" => vec![i32t.into(), i32t.into()],
            "cuCtxSetCurrent" => vec![ptr.into()],
            // The handle, 64 bytes, goes by value: on the stack, as `byval`.
            "cuIpcOpenMemHandle_v2" => vec![ptr.into(), ptr.into(), i32t.into()],
            "cuModuleLoadData" => vec![ptr.into(), ptr.into()],
            "cuModuleGetFunction" => vec![ptr.into(), ptr.into(), ptr.into()],
            "cuMemAllocHost_v2" => vec![ptr.into(), i64t.into()],
            "cuMemcpyHtoD_v2" => vec![i64t.into(), ptr.into(), i64t.into()],
            "cuMemcpyDtoH_v2" => vec![ptr.into(), i64t.into(), i64t.into()],
            "cuLaunchKernel" => {
                let mut v: Vec<BasicMetadataTypeEnum> = vec![ptr.into()];
                v.extend(std::iter::repeat_n(BasicMetadataTypeEnum::from(i32t), 7));
                v.extend(std::iter::repeat_n(BasicMetadataTypeEnum::from(ptr), 3));
                v
            }
            "cuGetErrorString" => vec![i32t.into(), ptr.into()],
            "cuMemAlloc_v2" => vec![ptr.into(), i64t.into()],
            "cuMemsetD32_v2" => vec![i64t.into(), i32t.into(), i64t.into()],
            "cuMemsetD32Async" => vec![i64t.into(), i32t.into(), i64t.into(), ptr.into()],
            "cuEventCreate" => vec![ptr.into(), i32t.into()],
            "cuEventRecord" => vec![ptr.into(), ptr.into()],
            "cuStreamWaitEvent" => vec![ptr.into(), ptr.into(), i32t.into()],
            "cuStreamCreate" => vec![ptr.into(), i32t.into()],
            "cuStreamSynchronize" => vec![ptr.into()],
            "cuMemcpyHtoDAsync_v2" => vec![i64t.into(), ptr.into(), i64t.into(), ptr.into()],
            "cuMemcpyDtoHAsync_v2" => vec![ptr.into(), i64t.into(), i64t.into(), ptr.into()],
            "cuStreamBeginCapture_v2" => vec![ptr.into(), i32t.into()],
            "cuStreamEndCapture" => vec![ptr.into(), ptr.into()],
            "cuGraphInstantiateWithFlags" => vec![ptr.into(), ptr.into(), i64t.into()],
            "cuGraphLaunch" | "cuGraphUpload" => vec![ptr.into(), ptr.into()],
            "cuMemHostRegister_v2" => vec![ptr.into(), i64t.into(), i32t.into()],
            "cuMemAddressReserve" => {
                vec![ptr.into(), i64t.into(), i64t.into(), i64t.into(), i64t.into()]
            }
            "cuMemImportFromShareableHandle" => vec![ptr.into(), ptr.into(), i32t.into()],
            "cuMemMap" => vec![i64t.into(), i64t.into(), i64t.into(), i64t.into(), i64t.into()],
            "cuMemSetAccess" => vec![i64t.into(), i64t.into(), ptr.into(), i64t.into()],
            "cuMemHostGetDevicePointer_v2" => vec![ptr.into(), ptr.into(), i32t.into()],
            "cuMemcpyDtoDAsync_v2" => vec![i64t.into(), i64t.into(), i64t.into(), ptr.into()],
            other => panic!("inference calls no driver function named {other}"),
        };
        i32t.fn_type(&ps, false)
    }

    /// Purpose: This function calls a driver function through the pointer
    /// `dlsym` gave.
    ///
    /// Outputs: its `CUresult`, 0 for success.
    fn cu_call(
        &self,
        f: &F<'_, 'ctx>,
        name: &str,
        args: &[BasicMetadataValueEnum<'ctx>],
    ) -> IntValue<'ctx> {
        let fp = f.load_ptr(self.infer_global(&format!("jade.cu.fn.{name}"), Slot::Ptr));
        let cs = f.b.build_indirect_call(self.cu_type(name), fp, args, "").expect("positioned");
        if name == "cuIpcOpenMemHandle_v2" {
            let kind = Attribute::get_named_enum_kind_id("byval");
            let ty = self.i8t().array_type(64);
            let attr = self.ctx.create_type_attribute(kind, inkwell::types::AnyTypeEnum::from(ty));
            cs.add_attribute(AttributeLoc::Param(1), attr);
        }
        match cs.try_as_basic_value() {
            inkwell::values::ValueKind::Basic(v) => v.into_int_value(),
            inkwell::values::ValueKind::Instruction(_) => unreachable!("a CUresult"),
        }
    }

    /// Purpose: This function calls a driver function and fails, naming it and
    /// the driver's reason, when it does not succeed.
    fn cu_check(
        &self,
        f: &F<'_, 'ctx>,
        name: &str,
        args: &[BasicMetadataValueEnum<'ctx>],
        what: &str,
    ) {
        let r = self.cu_call(f, name, args);
        f.if_(f.ne(r, f.i32(0)), |f| self.cu_fail(f, what, r));
    }

    /// Purpose: This function fails with a message and the driver's name for a
    /// `CUresult`.
    fn cu_fail(&self, f: &F<'_, 'ctx>, what: &str, code: IntValue<'ctx>) {
        let text = f.var(self.cstr("no reason given"));
        self.cu_call(f, "cuGetErrorString", &[code.into(), text.into()]);
        let c = f.load_ptr(text);
        let n = f.call_int(self.libc("strlen"), &[c.into()]);
        let reason = f.call_ptr(self.str_from_fn(), &[c.into(), n.into()]);
        let msg = f.str_cat(&[self.lit(what), reason]);
        f.release(&Ty::Str, reason.into());
        f.fail_str(msg);
    }

    /// Purpose: This function makes the model's context current on this
    /// thread.
    fn cu_current(&self, f: &F<'_, 'ctx>) {
        let ctx = f.load_ptr(self.infer_global("jade.cu.ctx", Slot::Ptr));
        self.cu_check(
            f,
            "cuCtxSetCurrent",
            &[ctx.into()],
            "the GPU's context could not be made current: ",
        );
    }

    /// Purpose: This function returns the body of `__infer.map()` on an
    /// NVIDIA GPU, called with the lock held: the driver, the lease, the record
    /// read again, every VRAM region opened by its IPC handle, and the shared
    /// memory holding the weights that did not fit in VRAM mapped and
    /// registered with the driver.
    pub(super) fn cu_map_fn(&self) -> FunctionValue<'ctx> {
        self.support("jade.infer.map.body", None, &[], |f| {
            let cx = f.cx;
            let (i64t, i8t, ptr) = (cx.i64t(), cx.i8t(), cx.ptrt());
            let plan = cx.plan().clone();
            let model = &plan.model;
            let mapped = cx.infer_global("jade.cu.mapped", Slot::Word(0));
            f.if_(f.ne(f.load_i64(mapped), f.i64(0)), |f| f.ret_void());

            // The driver, once.
            let lib = cx.infer_global("jade.cu.lib", Slot::Ptr);
            f.if_(f.is_null(f.load_ptr(lib)), |f| {
                let h = f.call_ptr(cx.libc("dlopen"), &[cx.cstr("libcuda.so.1").into(), f.i32(RTLD_NOW).into()]);
                f.fail_if(
                    f.is_null(h),
                    &format!(
                        "dovata holds {model} on an NVIDIA GPU, and NVIDIA's driver library, \
                         libcuda.so.1, could not be opened"
                    ),
                );
                for name in DRIVER {
                    let p = f.call_ptr(cx.libc("dlsym"), &[h.into(), cx.cstr(name).into()]);
                    f.fail_if(
                        f.is_null(p),
                        &format!("NVIDIA's driver has no {name}; it is older than CUDA 11, which a program needs"),
                    );
                    f.store(cx.infer_global(&format!("jade.cu.fn.{name}"), Slot::Ptr), p);
                }
                f.store(lib, h);
            });

            // The lease: a file named for this process in the model's clients
            // directory. The directory goes when dovata removes the model, so
            // a lease that cannot be written means there is nothing to open.
            let gone = format!(
                "dovata no longer holds the VRAM this program was built against for {model}; add \
                 the model to dovata again and build the program again"
            );
            let path = f.alloca(i8t.array_type(1024));
            let pid = f.call_int(cx.libc("getpid"), &[]);
            let n = f.call_int(
                cx.libc("snprintf"),
                &[path.into(), f.i64(1024).into(), cx.cstr("%s/%d").into(), cx.cstr(&plan.clients).into(), pid.into()],
            );
            f.fail_if(f.or(f.sle(n, f.i32(0)), f.sge(n, f.i32(1024))), "the model's clients directory has too long a path");
            let flags = O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC;
            let fd = f.call_int(cx.objc_fn("open"), &[path.into(), f.i32(flags).into(), f.i32(0o600).into()]);
            f.fail_if(f.slt(fd, f.i32(0)), &gone);
            cx.cu_write_start_time(f, fd);
            f.call(cx.libc("close"), &[fd.into()]);

            // The record, read again now that the lease is there: dovata
            // removes a model's record before it reads the leases, so a
            // record that still names every handle means dovata will see this
            // lease before it frees the memory.
            let fd = f.call_int(cx.objc_fn("open"), &[cx.cstr(&plan.record).into(), f.i32(O_RDONLY | O_CLOEXEC).into(), f.i32(0).into()]);
            f.fail_if(f.slt(fd, f.i32(0)), &gone);
            let buf = f.call_ptr(cx.libc("malloc"), &[f.i64(RECORD_BYTES + 1).into()]);
            let got = f.var(f.i64(0));
            f.while_(
                |f| f.slt(f.load_i64(got), f.i64(RECORD_BYTES)),
                |f, brk| {
                    let at = f.load_i64(got);
                    let r = f.call_int(cx.libc("read"), &[fd.into(), f.at(buf, at).into(), f.sub(f.i64(RECORD_BYTES), at).into()]);
                    f.if_(f.sle(r, f.i64(0)), |f| f.br(brk));
                    f.store(got, f.add(at, r));
                },
            );
            f.call(cx.libc("close"), &[fd.into()]);
            f.store(f.at(buf, f.load_i64(got)), f.i8(0));
            let strstr = cx.ext("strstr", ptr.fn_type(&[ptr.into(), ptr.into()], false));
            for r in plan.regions.iter().filter(|r| !r.handle.is_empty()) {
                let hex: String = r.handle.iter().map(|b| format!("{b:02x}")).collect();
                let found = f.call_ptr(strstr, &[buf.into(), cx.cstr(&hex).into()]);
                f.if_(f.is_null(found), |f| {
                    f.call(cx.libc("free"), &[buf.into()]);
                    f.fail(&gone);
                });
            }
            f.call(cx.libc("free"), &[buf.into()]);

            // The GPU, by the PCI bus id that names it in every process.
            let device = plan.regions.iter().find(|r| !r.handle.is_empty()).map_or("", |r| r.device.as_str());
            cx.cu_check(f, "cuInit", &[f.i32(0).into()], "NVIDIA's driver would not start: ");
            let dev = f.var(f.i32(0));
            cx.cu_check(
                f,
                "cuDeviceGetByPCIBusId",
                &[dev.into(), cx.cstr(device).into()],
                &format!("the GPU at {device}, where dovata holds {model}, is not one this program can reach: "),
            );
            let ctx = f.var(f.null());
            let d = f.load_i32(dev);
            // The thread sleeps while the GPU works. By default it spins, which
            // keeps a core busy for the whole reply to save about 0.15 ms a step.
            // A context something else in the program made first may refuse, and
            // then the thread spins.
            cx.cu_call(f, "cuDevicePrimaryCtxSetFlags_v2", &[d.into(), f.i32(SCHED_BLOCKING_SYNC).into()]);
            let sms = f.var(f.i32(0));
            cx.cu_call(f, "cuDeviceGetAttribute", &[sms.into(), f.i32(MULTIPROCESSOR_COUNT).into(), d.into()]);
            f.store(cx.infer_global("jade.cu.sms", Slot::Word(0)), f.sext(f.load_i32(sms), cx.i64t()));
            cx.cu_check(f, "cuDevicePrimaryCtxRetain", &[ctx.into(), d.into()], "the GPU's context could not be made: ");
            f.store(cx.infer_global("jade.cu.ctx", Slot::Ptr), f.load_ptr(ctx));
            cx.cu_current(f);

            // The instance of the model this program runs: its KV cache, spilled
            // cells and scratch are mapped where instance 0's would be.
            let inst = cx.infer_claim_instance(f);
            let copies: Vec<i64> = plan.instances.iter().flatten().map(|(_, c)| *c).collect();

            // Every region, by the handle dovata made for it, or by the name
            // of its shared memory.
            let dptr = f.var(f.i64(0));
            let map_one = |f: &F<'_, 'ctx>, id: usize, r: &crate::infer::plan::RegionOpen, which: usize| {
                if let Some(socket) = &r.pieces {
                    let ordinal = f.sext(f.load_i32(dev), i64t);
                    cx.cu_map_growing(f, id, r, socket, ordinal);
                    return;
                }
                if r.handle.is_empty() {
                    cx.cu_map_host(f, id, r);
                    return;
                }
                let handle = cx.cu_handle(which, &r.handle);
                cx.cu_check(
                    f,
                    "cuIpcOpenMemHandle_v2",
                    &[dptr.into(), handle.into(), f.i32(LAZY_ENABLE_PEER_ACCESS).into()],
                    &format!("the VRAM of {model}'s region {which} could not be opened; add the model to dovata again: "),
                );
                let p = f.b.build_int_to_ptr(f.load_i64(dptr), ptr, "").expect("positioned");
                f.store(f.elem(ptr, cx.infer_regions("base"), f.i64(id as i64)), p);
            };
            for (id, r) in plan.regions.iter().enumerate() {
                if copies.contains(&(id as i64)) {
                    continue;
                }
                let shared = !plan.instances.iter().flatten().any(|(of, _)| *of == id as i64);
                if shared {
                    map_one(f, id, r, id);
                    continue;
                }
                f.if_(f.eq(inst, f.i64(0)), |f| map_one(f, id, r, id));
                // Another instance maps its own copy in this one's place.
                for (n, pairs) in plan.instances.iter().enumerate() {
                    if let Some((_, copy)) = pairs.iter().find(|(of, _)| *of == id as i64) {
                        let c = *copy as usize;
                        f.if_(f.eq(inst, f.i64(n as i64 + 1)), |f| map_one(f, id, &plan.regions[c], c));
                    }
                }
            }
            let _ = i64t;
            f.store(mapped, f.i64(1));
            f.ret_void();
        })
    }

    /// Purpose: This function maps the shared memory object a region is in, having
    /// checked that it is dovata's for this user.
    ///
    /// Inputs:
    /// - `f`: the function being written.
    /// - `r`: where the region is.
    ///
    /// Outputs: the mapping's first byte, its bytes in whole pages, and how far in the
    /// region starts.
    fn cu_open_object(
        &self,
        f: &F<'_, 'ctx>,
        r: &crate::infer::plan::RegionOpen,
    ) -> (PointerValue<'ctx>, IntValue<'ctx>, IntValue<'ctx>) {
        let i64t = self.i64t();
        let model = &self.plan().model;
        let name = self.cstr(&r.name);
        let flags = if r.writable { O_RDWR } else { O_RDONLY };
        let fd = f.call_int(
            self.objc_fn("shm_open"),
            &[name.into(), f.i32(flags | O_CLOEXEC).into(), f.i32(0).into()],
        );
        f.fail_if(
            f.slt(fd, f.i32(0)),
            &format!(
                "dovata does not hold the memory this program was built for ({}): add the model \
                 {model} to dovata again and build the program again",
                r.name
            ),
        );
        // Names are shared by every user of the machine, so another user could
        // have made one before dovata did: the object must be this user's, open
        // to no one else, and as large as the region.
        let st = f.alloca(i64t.array_type(32));
        let stat_ok = f.call_int(self.objc_fn("fstat"), &[fd.into(), st.into()]);
        let me = f.call_int(self.objc_fn("geteuid"), &[]);
        let owner = f.load_i32(f.at_c(st, STAT_UID));
        let others = f.and(f.load_i32(f.at_c(st, STAT_MODE)), f.i32(0o077));
        let theirs = f.or(f.ne(owner, me), f.ne(others, f.i32(0)));
        let short = f.slt(f.load_i64(f.at_c(st, STAT_SIZE)), f.i64(r.offset + r.bytes));
        f.if_(f.or(f.ne(stat_ok, f.i32(0)), f.or(short, theirs)), |f| {
            f.call(self.libc("close"), &[fd.into()]);
            f.fail(&format!(
                "dovata's memory for {model} ({}) is not the size this program was built for, or \
                 does not belong to this user alone; add the model to dovata again and build the \
                 program again",
                r.name
            ));
        });
        // A mapping starts on a page; the region's base is as far past that as
        // its offset is past a page.
        let page = f.sext(f.call_int(self.objc_fn("getpagesize"), &[]), i64t);
        let offset = f.i64(r.offset);
        let start = f.sub(offset, f.srem(offset, page));
        let delta = f.sub(offset, start);
        let len = f.add(delta, f.i64(r.bytes.max(1)));
        let len = f.mul(f.sdiv(f.add(len, f.sub(page, f.i64(1))), page), page);
        let prot = if r.writable { 3 } else { 1 };
        let p = f.call_ptr(
            self.objc_fn("mmap"),
            &[
                f.null().into(),
                len.into(),
                f.i32(prot).into(),
                f.i32(1).into(),
                fd.into(),
                start.into(),
            ],
        );
        let failed = f.eq(f.b.build_ptr_to_int(p, i64t, "").expect("positioned"), f.i64(-1));
        f.fail_if(failed, &format!("could not map the model's memory ({})", r.name));
        f.call(self.libc("close"), &[fd.into()]);
        (p, len, delta)
    }

    /// Purpose: This function maps the object of a region of RAM that grows, and gives
    /// where the region starts. Nothing of it may be touched before dovata says it has
    /// memory (grow.rs).
    fn cu_map_object(
        &self,
        f: &F<'_, 'ctx>,
        r: &crate::infer::plan::RegionOpen,
    ) -> PointerValue<'ctx> {
        let (p, _, delta) = self.cu_open_object(f, r);
        f.at(p, delta)
    }

    /// Purpose: This function maps one region of shared memory dovata holds
    /// weights in, those that did not fit in VRAM, and registers it with the
    /// driver, so a kernel reads it at the device address stored as the
    /// region's base.
    ///
    /// Inputs:
    /// - `f`: the function being written, with the model's context current.
    /// - `id`: the region's id.
    /// - `r`: where the region is.
    fn cu_map_host(&self, f: &F<'_, 'ctx>, id: usize, r: &crate::infer::plan::RegionOpen) {
        let ptr = self.ptrt();
        let model = &self.plan().model;
        let (p, len, delta) = self.cu_open_object(f, r);
        let register =
            HOST_REGISTER_DEVICEMAP | if r.writable { 0 } else { HOST_REGISTER_READ_ONLY };
        self.cu_check(
            f,
            "cuMemHostRegister_v2",
            &[p.into(), len.into(), f.i32(register).into()],
            &format!(
                "the {} of {model}'s weights in host memory could not be made readable by the GPU: ",
                gib_text(r.bytes)
            ),
        );
        let dptr = f.var(f.i64(0));
        self.cu_check(
            f,
            "cuMemHostGetDevicePointer_v2",
            &[dptr.into(), p.into(), f.i32(0).into()],
            &format!("the GPU has no address for {model}'s weights in host memory: "),
        );
        let base =
            f.b.build_int_to_ptr(f.add(f.load_i64(dptr), delta), ptr, "").expect("positioned");
        f.store(f.elem(ptr, self.infer_regions("base"), f.i64(id as i64)), base);
    }

    /// Purpose: This function writes when this process started into its
    /// lease, as dovata's own leases hold it: field 22 of `/proc/self/stat`, in
    /// clock ticks since the machine booted. dovata frees a removed model's
    /// VRAM once no lease's process runs, and a process id the system gives to
    /// a later program does not have the same start time, so the lease is not
    /// taken for it. A lease without one still holds while a process of its id
    /// runs, so a failure to read the time leaves the file empty.
    ///
    /// Inputs:
    /// - `f`: the function being written.
    /// - `fd`: the lease, open for writing.
    fn cu_write_start_time(&self, f: &F<'_, 'ctx>, fd: IntValue<'ctx>) {
        let (i8t, i32t, i64t, ptr) = (self.i8t(), self.i32t(), self.i64t(), self.ptrt());
        let buf = f.alloca(i8t.array_type(1024));
        let stat = f.call_int(
            self.objc_fn("open"),
            &[
                self.cstr("/proc/self/stat").into(),
                f.i32(O_RDONLY | O_CLOEXEC).into(),
                f.i32(0).into(),
            ],
        );
        f.if_(f.sge(stat, f.i32(0)), |f| {
            let n = f.call_int(self.libc("read"), &[stat.into(), buf.into(), f.i64(1023).into()]);
            f.call(self.libc("close"), &[stat.into()]);
            f.if_(f.sgt(n, f.i64(0)), |f| {
                f.store(f.at(buf, n), f.i8(0));
                // The program's name, the second field, may hold spaces and
                // parentheses, so the fields are counted from the last `)`:
                // the start time is the 20th after it.
                let strrchr = self.ext("strrchr", ptr.fn_type(&[ptr.into(), i32t.into()], false));
                let close = f.call_ptr(strrchr, &[buf.into(), f.i32(i64::from(b')')).into()]);
                f.if_(f.not(f.is_null(close)), |f| {
                    let sscanf = self.ext("sscanf", i32t.fn_type(&[ptr.into(), ptr.into()], true));
                    let start = f.var(f.i64(0));
                    let skip = "%*s ".repeat(19);
                    let got = f.call_int(
                        sscanf,
                        &[
                            f.at_c(close, 1).into(),
                            self.cstr(&format!("{skip}%llu")).into(),
                            start.into(),
                        ],
                    );
                    f.if_(f.eq(got, f.i32(1)), |f| {
                        let text = f.alloca(i8t.array_type(32));
                        let len = f.call_int(
                            self.libc("snprintf"),
                            &[
                                text.into(),
                                f.i64(32).into(),
                                self.cstr("%llu").into(),
                                f.load_i64(start).into(),
                            ],
                        );
                        let len = f.sext(len, i64t);
                        f.call(self.libc("write"), &[fd.into(), text.into(), len.into()]);
                    });
                });
            });
        });
    }

    /// Purpose: This function returns region `id`'s IPC handle, a constant of
    /// the program.
    fn cu_handle(&self, id: usize, bytes: &[u8]) -> PointerValue<'ctx> {
        let name = self.scoped(&format!("jade.cu.handle.{id}"));
        if let Some(g) = self.module.get_global(&name) {
            return g.as_pointer_value();
        }
        let vals: Vec<_> =
            bytes.iter().map(|b| self.i8t().const_int(u64::from(*b), false)).collect();
        let arr = self.i8t().const_array(&vals);
        let g = self.module.add_global(arr.get_type(), None, &name);
        g.set_initializer(&arr);
        g.set_constant(true);
        g.set_alignment(8);
        g.set_linkage(Linkage::Private);
        g.as_pointer_value()
    }

    /// Purpose: This function returns the body of `__infer.setup()` on an
    /// NVIDIA GPU, called with the lock held: the kernels and the staging
    /// buffer.
    pub(super) fn cu_setup_fn(&self) -> FunctionValue<'ctx> {
        self.support("jade.infer.setup.body", None, &[], |f| {
            let cx = f.cx;
            let ptr = cx.ptrt();
            f.if_(f.ne(f.load_i64(cx.infer_ready()), f.i64(0)), |f| f.ret_void());
            f.fail_if(
                f.eq(f.load_i64(cx.infer_global("jade.cu.mapped", Slot::Word(0))), f.i64(0)),
                "the model's memory was not opened before setup",
            );
            cx.cu_current(f);
            // The PTX, from the kernels' object the linker adds.
            let ptx = cx.module.get_global(kernels::PTX_SYMBOL).unwrap_or_else(|| {
                let g = cx.module.add_global(cx.ctx.i8_type(), None, kernels::PTX_SYMBOL);
                g.set_linkage(Linkage::External);
                g
            });
            let module = f.var(f.null());
            cx.cu_check(
                f,
                "cuModuleLoadData",
                &[module.into(), ptx.as_pointer_value().into()],
                "NVIDIA's driver could not load the GPU kernels: ",
            );
            let m = f.load_ptr(module);
            let fns = cx.infer_global("jade.cu.kernels", Slot::Ptrs(KERNELS.len() as u32));
            let func = f.var(f.null());
            for (k, name) in KERNELS.iter().enumerate() {
                cx.cu_check(
                    f,
                    "cuModuleGetFunction",
                    &[func.into(), m.into(), cx.cstr(name).into()],
                    &format!("the GPU kernel {name} is missing from the loaded kernels: "),
                );
                f.store(f.elem(ptr, fns, f.i64(k as i64)), f.load_ptr(func));
            }
            // The tiled attention a step of many tokens runs, NVIDIA's alone.
            cx.cu_check(
                f,
                "cuModuleGetFunction",
                &[func.into(), m.into(), cx.cstr("k_flash_attn_tile").into()],
                "the GPU kernel k_flash_attn_tile is missing from the loaded kernels: ",
            );
            f.store(cx.infer_global("jade.cu.fa_tile", Slot::Ptr), f.load_ptr(func));
            // The tensor-core matmul a step of many tokens runs, NVIDIA's alone.
            cx.cu_check(
                f,
                "cuModuleGetFunction",
                &[func.into(), m.into(), cx.cstr("k_mul_mm_tc").into()],
                "the GPU kernel k_mul_mm_tc is missing from the loaded kernels: ",
            );
            f.store(cx.infer_global("jade.cu.mm_tc", Slot::Ptr), f.load_ptr(func));
            // The sort of a step's picks by expert, before each expert matmul.
            cx.cu_check(
                f,
                "cuModuleGetFunction",
                &[func.into(), m.into(), cx.cstr("k_expert_picks").into()],
                "the GPU kernel k_expert_picks is missing from the loaded kernels: ",
            );
            f.store(cx.infer_global("jade.cu.expert_picks", Slot::Ptr), f.load_ptr(func));
            // And the same for repacked weights, in bytes.
            cx.cu_check(
                f,
                "cuModuleGetFunction",
                &[func.into(), m.into(), cx.cstr("k_mul_mm_q8").into()],
                "the GPU kernel k_mul_mm_q8 is missing from the loaded kernels: ",
            );
            f.store(cx.infer_global("jade.cu.mm_q8", Slot::Ptr), f.load_ptr(func));
            cx.cu_check(
                f,
                "cuModuleGetFunction",
                &[func.into(), m.into(), cx.cstr("k_mul_mm_id_blocks").into()],
                "the GPU kernel k_mul_mm_id_blocks is missing from the loaded kernels: ",
            );
            f.store(cx.infer_global("jade.cu.mm_id_blocks", Slot::Ptr), f.load_ptr(func));
            cx.cu_check(
                f,
                "cuModuleGetFunction",
                &[func.into(), m.into(), cx.cstr("k_mul_mm_blocks").into()],
                "the GPU kernel k_mul_mm_blocks is missing from the loaded kernels: ",
            );
            f.store(cx.infer_global("jade.cu.mm_blocks", Slot::Ptr), f.load_ptr(func));
            cx.cu_check(
                f,
                "cuModuleGetFunction",
                &[func.into(), m.into(), cx.cstr("k_flash_attn_tc").into()],
                "the GPU kernel k_flash_attn_tc is missing from the loaded kernels: ",
            );
            f.store(cx.infer_global("jade.cu.fa_tc", Slot::Ptr), f.load_ptr(func));
            // The mul_mat kernels for one token that read several rows at a
            // time, and for a batch step of a few tokens.
            let mvc = kernels::MVC_KERNELS.iter().map(|(name, _)| *name);
            let mvc = mvc.chain(["k_mul_mv_q8", "k_expert_swap", "k_expert_fetch"]);
            for name in kernels::MV_KERNELS.iter().map(|(name, _, _)| *name).chain(mvc) {
                cx.cu_check(
                    f,
                    "cuModuleGetFunction",
                    &[func.into(), m.into(), cx.cstr(name).into()],
                    &format!("the GPU kernel {name} is missing from the loaded kernels: "),
                );
                f.store(cx.infer_global(&format!("jade.cu.{name}"), Slot::Ptr), f.load_ptr(func));
            }
            // A step of one token's attention, split along the cache, and the
            // pass that adds up its pieces.
            for (name, global) in [
                ("k_attn_part", "jade.cu.ap"),
                ("k_attn_merge", "jade.cu.am"),
                ("k_flash_attn_join", "jade.cu.fa_join"),
                ("k_flash_attn_tc_128", "jade.cu.fa_tc_128"),
            ] {
                cx.cu_check(
                    f,
                    "cuModuleGetFunction",
                    &[func.into(), m.into(), cx.cstr(name).into()],
                    &format!("the GPU kernel {name} is missing from the loaded kernels: "),
                );
                f.store(cx.infer_global(global, Slot::Ptr), f.load_ptr(func));
            }
            // Their partial softmaxes: ATTN_PARTS of them for every query head
            // of the widest attention, each its largest score, its sum and its
            // weighted values, for each token of the largest batch.
            let parts = cx
                .plan()
                .ops
                .iter()
                .filter(|r| r[73] == threads::ATTENTION)
                .map(|r| r[1 + 4] * (r[1 + 2 * 12 + 2] + 2))
                .max()
                .unwrap_or(0);
            let scratch = f.var(f.i64(0));
            cx.cu_check(
                f,
                "cuMemAlloc_v2",
                &[
                    scratch.into(),
                    f.i64((parts * kernels::ATTN_PARTS * 4 * cx.batch_max()).max(256)).into(),
                ],
                "VRAM for the step's attention could not be allocated: ",
            );
            f.store(cx.infer_global("jade.cu.scratch", Slot::Word(0)), f.load_i64(scratch));
            // And a prompt's, for the longest step: FAT_PIECES of them.
            let cut = f.var(f.i64(0));
            let bytes = parts * kernels::FAT_PIECES * 4 * cx.plan().n_tokens;
            cx.cu_check(
                f,
                "cuMemAlloc_v2",
                &[cut.into(), f.i64(bytes.max(256)).into()],
                "VRAM for a prompt's attention could not be allocated: ",
            );
            f.store(cx.infer_global("jade.cu.fa_cut", Slot::Word(0)), f.load_i64(cut));
            // A step's columns as k_mul_mv_q8 readies them for k_mul_mv_cols
            // and k_mul_mm_q8: an entry for each 32 values of the widest
            // matmul, for each token of the longest step.
            {
                let widest = cx
                    .plan()
                    .ops
                    .iter()
                    .filter(|r| r[73] == threads::MAT || r[73] == threads::MAT_ID)
                    // Tensor 0's words start at 1: its ne[0], K, is word 3. An
                    // expert matmul may read a column for each expert a token
                    // picked, the ne[1] of tensor 1.
                    .map(|r| match r[73] {
                        threads::MAT_ID => (r[3] + 1023) / 1024 * r[1 + 12 + 3],
                        _ => (r[3] + 1023) / 1024,
                    })
                    .max()
                    .unwrap_or(0);
                let tokens = cx.plan().n_tokens.max(cx.batch_max());
                let bytes = widest * kernels::MVC_GROUP_BYTES * tokens;
                let q8 = f.var(f.i64(0));
                cx.cu_check(
                    f,
                    "cuMemAlloc_v2",
                    &[q8.into(), f.i64(bytes.max(256)).into()],
                    "VRAM for a batch step's matmuls could not be allocated: ",
                );
                f.store(cx.infer_global("jade.cu.q8", Slot::Word(0)), f.load_i64(q8));
            }
            // A step's picks as k_expert_picks sorts them: a list for each
            // expert, of a count and a place for each token of the longest step.
            let most_experts = cx
                .plan()
                .ops
                .iter()
                .filter(|r| r[73] == threads::MAT_ID)
                .map(|r| r[1 + 4])
                .max()
                .unwrap_or(0);
            if most_experts > 0 {
                let lists = f.var(f.i64(0));
                let bytes = most_experts * (cx.plan().n_tokens + 1) * 4;
                cx.cu_check(
                    f,
                    "cuMemAlloc_v2",
                    &[lists.into(), f.i64(bytes).into()],
                    "VRAM for the step's expert picks could not be allocated: ",
                );
                f.store(cx.infer_global("jade.cu.pick_lists", Slot::Word(0)), f.load_i64(lists));
            }
            let stage = f.var(f.null());
            let bytes = cx.cu_stage_layout().bytes;
            cx.cu_check(
                f,
                "cuMemAllocHost_v2",
                &[stage.into(), f.i64(bytes).into()],
                "page-locked memory for the model's inputs could not be allocated: ",
            );
            f.store(cx.infer_global("jade.cu.stage", Slot::Ptr), f.load_ptr(stage));
            let stream = f.var(f.null());
            cx.cu_check(
                f,
                "cuStreamCreate",
                &[stream.into(), f.i32(STREAM_NON_BLOCKING).into()],
                "a stream for the model's steps could not be made: ",
            );
            f.store(cx.infer_global("jade.cu.stream", Slot::Ptr), f.load_ptr(stream));
            if cx.kv_copies_ahead() {
                cx.cu_check(
                    f,
                    "cuStreamCreate",
                    &[stream.into(), f.i32(STREAM_NON_BLOCKING).into()],
                    "a stream for copies of the KV cache could not be made: ",
                );
                f.store(cx.cu_copy_stream(), f.load_ptr(stream));
            }
            // The cache cells in use, on the GPU, where attention reads them.
            let cells = f.var(f.i64(0));
            cx.cu_check(
                f,
                "cuMemAlloc_v2",
                &[cells.into(), f.i64(256).into()],
                "VRAM for the step's state could not be allocated: ",
            );
            f.store(cx.infer_global("jade.cu.cells", Slot::Word(0)), f.load_i64(cells));
            // The step's page table, on the GPU, at one address for every step,
            // so a recorded step reads the next one's.
            let table = f.var(f.i64(0));
            let bytes = (cx.cu_table_words() * 4).max(256);
            cx.cu_check(
                f,
                "cuMemAlloc_v2",
                &[table.into(), f.i64(bytes).into()],
                "VRAM for the step's page table could not be allocated: ",
            );
            f.store(cx.infer_global("jade.cu.pages", Slot::Word(0)), f.load_i64(table));
            // The token pick: its kernel, each row's state and picked token,
            // and the grammars' masks, uploaded once.
            cx.cu_check(
                f,
                "cuModuleGetFunction",
                &[func.into(), m.into(), cx.cstr("k_pick").into()],
                "the GPU kernel k_pick is missing from the loaded kernels: ",
            );
            f.store(cx.infer_global("jade.cu.pick", Slot::Ptr), f.load_ptr(func));
            // The masks are the grammars' rows, then one that allows every
            // token, for a row with no grammar state.
            let g = cx.plan().grammar.clone();
            let (masks, mask_of) = cx.grammar_masks();
            let words = cx.pick_words();
            let rows = cx.batch_max().max(1);
            let mask_bytes = 4 * g.masks.len() as i64;
            for (global, bytes, from) in [
                ("jade.cu.g.states", 8 * rows, None),
                ("jade.cu.g.picks", 4 * rows, None),
                ("jade.cu.g.masks", mask_bytes + 4 * words, Some((masks, mask_bytes))),
                ("jade.cu.g.mask_of", 4 * g.mask_of.len().max(1) as i64, Some((mask_of, 0))),
            ] {
                let dev = f.var(f.i64(0));
                cx.cu_check(
                    f,
                    "cuMemAlloc_v2",
                    &[dev.into(), f.i64(bytes.max(256)).into()],
                    "VRAM for the token pick could not be allocated: ",
                );
                f.store(cx.infer_global(global, Slot::Word(0)), f.load_i64(dev));
                let Some((host, len)) = from else { continue };
                let len = if len == 0 { bytes } else { len };
                // On the steps' stream, so every step's k_pick runs after the
                // copy lands: a plain copy from pageable memory may return
                // before it does, and that stream does not wait for it.
                let stream = f.load_ptr(cx.infer_global("jade.cu.stream", Slot::Ptr));
                if len > 0 {
                    cx.cu_check(
                        f,
                        "cuMemcpyHtoDAsync_v2",
                        &[f.load_i64(dev).into(), host.into(), f.i64(len).into(), stream.into()],
                        "the grammars' masks could not be copied to the GPU: ",
                    );
                }
                if global == "jade.cu.g.masks" {
                    let ones = f.add(f.load_i64(dev), f.i64(mask_bytes));
                    cx.cu_check(
                        f,
                        "cuMemsetD32Async",
                        &[ones.into(), f.i32(-1).into(), f.i64(words).into(), stream.into()],
                        "the token pick's open mask could not be written: ",
                    );
                }
            }
            // A mixture of experts' pick counts, from zero.
            let (layers, experts) = cx.plan().expert_picks;
            let n = (layers * experts).max(1);
            let picks = f.var(f.i64(0));
            cx.cu_check(
                f,
                "cuMemAlloc_v2",
                &[picks.into(), f.i64(n * 4).into()],
                "VRAM for the experts' pick counts could not be allocated: ",
            );
            cx.cu_check(
                f,
                "cuMemsetD32_v2",
                &[f.load_i64(picks).into(), f.i32(0).into(), f.i64(n).into()],
                "the experts' pick counts could not be cleared: ",
            );
            f.store(cx.infer_global("jade.cu.picks", Slot::Word(0)), f.load_i64(picks));
            cx.cu_experts_setup(f);
            cx.cu_record_steps(f);
            cx.infer_take_tables(f);
            f.store(cx.infer_ready(), f.i64(1));
            f.ret_void();
        })
    }

    /// Purpose: This function records the step of one token as the CUDA graph a
    /// reply replays, and in a program that has tasks a batch step of every size,
    /// at the end of the model's setup. The driver takes memory as it builds a
    /// graph, which would otherwise be in the middle of a reply. Nothing of the
    /// steps runs.
    fn cu_record_steps(&self, f: &F<'_, 'ctx>) {
        let recording = self.infer_global("jade.cu.recording", Slot::Word(0));
        f.store(recording, f.i64(1));
        let token = f.var(f.i64(0));
        f.call(self.cu_step_fn(), &[token.into(), f.i64(1).into(), f.i64(0).into()]);
        if self.batch_max() > 1 {
            let has_tasks = f.ne(f.load_i64(self.infer_has_tasks()), f.i64(0));
            f.if_(has_tasks, |f| {
                f.for_range(f.i64(2), f.i64(self.batch_max() + 1), |f, n, _| {
                    let args = [f.null().into(), n.into(), f.i64(0).into()];
                    f.call(self.cu_batch_step_fn(), &args);
                });
            });
        }
        f.store(recording, f.i64(0));
    }

    /// Purpose: This function copies the experts' pick counts from VRAM to
    /// `host`, `layers * experts` i32 values, for `dovata::experts`. Called
    /// with the lock held; copies nothing before the model is set up, and
    /// gives whether it copied.
    pub(super) fn cu_read_picks(
        &self,
        f: &F<'_, 'ctx>,
        host: PointerValue<'ctx>,
    ) -> IntValue<'ctx> {
        let (layers, experts) = self.plan().expert_picks;
        let ready = f.ne(f.load_i64(self.infer_ready()), f.i64(0));
        let done = f.var(f.i64(0));
        f.if_(f.and(ready, f.bool(layers * experts > 0)), |f| {
            self.cu_current(f);
            let picks = f.load_i64(self.infer_global("jade.cu.picks", Slot::Word(0)));
            self.cu_check(
                f,
                "cuMemcpyDtoH_v2",
                &[host.into(), picks.into(), f.i64(layers * experts * 4).into()],
                "the experts' pick counts could not be read from the GPU: ",
            );
            f.store(done, f.i64(1));
        });
        f.load_i64(done)
    }

    /// Purpose: This function reads word `col` of row `i` of a table of
    /// `width` words a row.
    fn cu_cell(
        &self,
        f: &F<'_, 'ctx>,
        table: PointerValue<'ctx>,
        width: usize,
        i: IntValue<'ctx>,
        col: usize,
    ) -> IntValue<'ctx> {
        let at = f.add(f.mul(i, f.i64(width as i64)), f.i64(col as i64));
        f.load_i64(f.elem(self.i64t(), table, at))
    }

    /// Purpose: This function returns `jade.cu.rope(cell, n, delta)`, for
    /// `kv.slide` on pages (codegen/infer/slide.rs): the keys of cells `cell`
    /// to `cell + n` of every layer turn by `delta` positions with `k_rope`,
    /// so they read as if their tokens had been there all along. Called with
    /// the lock held, once the model is set up.
    pub(super) fn cu_rope_fn(&self) -> FunctionValue<'ctx> {
        let (ptr, i64t, i32t) = (self.ptrt(), self.i64t(), self.i32t());
        let params = [i64t.into(), i64t.into(), i64t.into()];
        self.support("jade.cu.rope", None, &params, |f| {
            let cx = f.cx;
            let shift = cx.plan().shift.clone().expect("a model whose cache can shift");
            let (keep, moved, delta) = (f.param_int(0), f.param_int(1), f.param_int(2));
            cx.cu_current(f);
            let stream = f.load_ptr(cx.infer_global("jade.cu.stream", Slot::Ptr));
            let fail = |f: &F<'_, 'ctx>, name: &str, args: &[BasicMetadataValueEnum<'ctx>]| {
                cx.cu_check(f, name, args, "the GPU could not slide the KV cache: ");
            };
            // The distance the keys turn, in VRAM where k_rope reads a
            // position: every cell reads the same one, at stride 0.
            let s = cx.cu_stage_layout();
            let stage = f.load_ptr(cx.infer_global("jade.cu.stage", Slot::Ptr));
            let cells = f.load_i64(cx.infer_global("jade.cu.cells", Slot::Word(0)));
            let delta_at = f.add(cells, f.i64(64));
            f.store(f.at_c(stage, s.cells), delta);
            fail(
                f,
                "cuMemcpyHtoD_v2",
                &[delta_at.into(), f.at_c(stage, s.cells).into(), f.i64(4).into()],
            );
            // A cache that spills keeps its cells from `split` on in host memory.
            let split = f.i64(shift.split);
            let cell_at = |f: &F<'_, 'ctx>,
                           base: IntValue<'ctx>,
                           over: IntValue<'ctx>,
                           c: IntValue<'ctx>,
                           row: IntValue<'ctx>| {
                let past = f.and(f.sgt(split, f.i64(0)), f.sge(c, split));
                f.select_int(
                    past,
                    f.add(over, f.mul(f.sub(c, split), row)),
                    f.add(base, f.mul(c, row)),
                )
            };
            let fns = cx.infer_global("jade.cu.kernels", Slot::Ptrs(KERNELS.len() as u32));
            let rope = KERNELS.iter().position(|k| *k == "k_rope").expect("k_rope is a kernel");
            let func = f.load_ptr(f.elem(ptr, fns, f.i64(rope as i64)));
            let buf = f.alloca(i64t.array_type(abi::WORDS as u32));
            let size = f.var(f.i64((abi::WORDS * 8) as i64));
            let extra = f.alloca(ptr.array_type(5));
            let as_ptr = |f: &F<'_, 'ctx>, v: i64| {
                f.b.build_int_to_ptr(f.i64(v), ptr, "").expect("positioned")
            };
            f.store(f.at_c(extra, 0), as_ptr(f, 1));
            f.store(f.at_c(extra, 8), buf);
            f.store(f.at_c(extra, 16), as_ptr(f, 2));
            f.store(f.at_c(extra, 24), size);
            f.store(f.at_c(extra, 32), f.null());
            let word = |f: &F<'_, 'ctx>, i: usize, v: IntValue<'ctx>| {
                f.store(f.at_c(buf, (i * 8) as i64), v)
            };
            let (d, h) = (shift.head_dim, shift.n_head_kv);
            // Each layer's K: where it is, its spill (-1 for none), its row's
            // bytes, its type and an element's bytes.
            let rows: Vec<Vec<i64>> = shift
                .layers
                .iter()
                .map(|l| {
                    let (sr, so) = l.k_spill.map_or((-1, 0), |a| (a.region, a.offset));
                    let elt = if l.k_type == 0 { 4 } else { 2 };
                    vec![l.k.region, l.k.offset, sr, so, l.k_row, l.k_type, elt]
                })
                .collect();
            let table = cx.cu_table("jade.cu.rope_table", 7, &rows);
            f.for_range(f.i64(0), f.i64(rows.len() as i64), |f, li, _| {
                let col = |f: &F<'_, 'ctx>, c: usize| cx.cu_cell(f, table, 7, li, c);
                let k = cx.cu_dev_of(f, col(f, 0), col(f, 1));
                let ko = cx.cu_dev_of(f, col(f, 2), col(f, 3));
                let (k_row, k_type, elt) = (col(f, 4), col(f, 5), col(f, 6));
                // K's cells, as k_rope reads a step's keys: [D, Hkv, cells],
                // in VRAM up to the split and in host memory after it.
                let end = f.add(keep, moved);
                let mid = f.select_int(
                    f.sgt(split, f.i64(0)),
                    f.select_int(
                        f.slt(split, keep),
                        keep,
                        f.select_int(f.slt(end, split), end, split),
                    ),
                    end,
                );
                for (from, to) in [(keep, mid), (mid, end)] {
                    let moved = f.sub(to, from);
                    let at = cell_at(f, k, ko, from, k_row);
                    f.for_range(f.i64(0), f.i64(abi::WORDS as i64), |f, i, _| {
                        f.store(f.elem(i64t, buf, i), f.i64(0));
                    });
                    word(f, 0, at);
                    word(f, 1, delta_at);
                    word(f, 4, at);
                    for slot in [0usize, 4] {
                        let t = abi::tensor(slot);
                        for (j, ne) in [f.i64(d), f.i64(h), moved, f.i64(1)].into_iter().enumerate()
                        {
                            word(f, t + j, ne);
                        }
                        word(f, t + 4, elt);
                        word(f, t + 5, f.mul(f.i64(d), elt));
                        word(f, t + 6, k_row);
                        word(f, t + 7, f.mul(moved, k_row));
                        word(f, t + 8, k_type);
                    }
                    let t = abi::tensor(1);
                    for j in 0..4 {
                        word(f, t + j, if j == 0 { moved } else { f.i64(1) });
                    }
                    word(f, t + 8, f.i64(26));
                    for (j, w) in shift.floats.iter().enumerate() {
                        word(f, abi::FLOATS + j, f.i64(*w));
                    }
                    word(f, abi::INTS, f.i64(shift.n_dims));
                    word(f, abi::INTS + 1, f.i64(shift.mode));
                    word(f, abi::INTS + 6, cells);
                    let count = f.mul(f.i64(d * h), moved);
                    word(f, abi::INTS + 7, count);
                    let blocks =
                        f.sdiv(f.add(count, f.i64(kernels::BLOCK - 1)), f.i64(kernels::BLOCK));
                    f.if_(f.sgt(count, f.i64(0)), |f| {
                        let one = f.i32(1);
                        fail(
                            f,
                            "cuLaunchKernel",
                            &[
                                func.into(),
                                f.trunc(blocks, i32t).into(),
                                one.into(),
                                one.into(),
                                f.i32(kernels::BLOCK).into(),
                                one.into(),
                                one.into(),
                                f.i32(0).into(),
                                stream.into(),
                                f.null().into(),
                                extra.into(),
                            ],
                        );
                    });
                }
            });
            fail(f, "cuStreamSynchronize", &[stream.into()]);
            f.ret_void();
        })
    }

    /// Purpose: This function returns the stream pages are copied on beside a step.
    fn cu_copy_stream(&self) -> PointerValue<'ctx> {
        self.infer_global("jade.cu.copy_stream", Slot::Ptr)
    }

    /// Purpose: This function waits for the pages being copied beside a step.
    pub(super) fn cu_copies_done(&self, f: &F<'_, 'ctx>) {
        let copying = self.infer_global("jade.cu.copying", Slot::Word(0));
        f.if_(f.ne(f.load_i64(copying), f.i64(0)), |f| {
            f.store(copying, f.i64(0));
            let stream = f.load_ptr(self.cu_copy_stream());
            let what = "a page of the KV cache could not be copied to RAM: ";
            self.cu_check(f, "cuStreamSynchronize", &[stream.into()], what);
        });
    }

    /// Purpose: This function returns `jade.cu.page_copy(src, dst, beside) -> int`:
    /// a page of the KV cache moves between tiers (codegen/infer/tiers.rs),
    /// every cache tensor's rows for its cells: VRAM and the spill to host
    /// memory by the GPU's copy engine, and the swap file through a pinned
    /// staging buffer. Either may be -1 for that buffer itself, which saved
    /// prompts pass through (saved.rs). Called with the lock held, between steps. With
    /// `beside` 1, for pages of the pool, the copy runs beside the next step, until
    /// [`Cx::cu_copies_done`].
    ///
    /// Outputs: 0, or -3 when host memory or the swap file could not take it.
    pub(super) fn cu_page_copy_fn(&self) -> FunctionValue<'ctx> {
        let i64t = self.i64t();
        let params = [i64t.into(), i64t.into(), i64t.into()];
        self.support("jade.cu.page_copy", Some(i64t.into()), &params, |f| {
            let cx = f.cx;
            let plan = cx.plan().clone();
            let (src, dst) = (f.param_int(0), f.param_int(1));
            let page = plan.page;
            let pool = cx.kv_pages();
            let split = plan.spill.as_ref().map_or(0, |s| s.cells);
            let total = cx.kv_page_bytes();
            let beside = f.ne(f.param_int(2), f.i64(0));
            cx.cu_current(f);
            let chosen = f.var(f.load_ptr(cx.infer_global("jade.cu.stream", Slot::Ptr)));
            f.if_(beside, |f| {
                f.store(cx.infer_global("jade.cu.copying", Slot::Word(0)), f.i64(1));
                f.store(chosen, f.load_ptr(cx.cu_copy_stream()));
            });
            let stream = f.load_ptr(chosen);
            let fail = |f: &F<'_, 'ctx>, name: &str, args: &[BasicMetadataValueEnum<'ctx>]| {
                let r = cx.cu_call(f, name, args);
                f.if_(f.ne(r, f.i32(0)), |f| f.ret(f.i64(-3)));
            };
            // The pinned buffer a page passes through on its way to or from disk.
            let swaps_in = f.sge(src, f.i64(pool));
            let swaps_out = f.sge(dst, f.i64(pool));
            let to_disk = f.or(swaps_out, f.slt(dst, f.i64(0)));
            let from_disk = f.or(swaps_in, f.slt(src, f.i64(0)));
            let staged = f.var(f.null());
            f.if_(f.or(to_disk, from_disk), |f| {
                let stage = cx.cu_page_stage(f);
                f.if_(f.is_null(stage), |f| f.ret(f.i64(-3)));
                f.store(staged, stage);
            });
            let stage = f.load_ptr(staged);
            let slot_at =
                |f: &F<'_, 'ctx>, e: IntValue<'ctx>| f.mul(f.sub(e, f.i64(pool)), f.i64(total));
            f.if_(swaps_in, |f| {
                let ok = cx.kv_swap_io(f, false, stage, f.i64(total), slot_at(f, src));
                f.if_(f.not(ok), |f| f.ret(f.i64(-3)));
            });
            let table = cx.cu_cache_table();
            f.for_range(f.i64(0), f.i64(plan.cache.len() as i64), |f, ti, _| {
                let col = |f: &F<'_, 'ctx>, c: usize| cx.cu_cell(f, table, CACHE_COLS, ti, c);
                let row = col(f, 4);
                let base = cx.cu_dev_of(f, col(f, 0), col(f, 1));
                let over = cx.cu_dev_of(f, col(f, 2), col(f, 3));
                let dev = |f: &F<'_, 'ctx>, c: IntValue<'ctx>| {
                    let past = f.and(f.sgt(f.i64(split), f.i64(0)), f.sge(c, f.i64(split)));
                    f.select_int(
                        past,
                        f.add(over, f.mul(f.sub(c, f.i64(split)), row)),
                        f.add(base, f.mul(c, row)),
                    )
                };
                let host = f.at(stage, col(f, 5));
                // The page's cells in pieces, none across the split on either side.
                let done = f.var(f.i64(0));
                f.while_(
                    |f| f.slt(f.load_i64(done), f.i64(page)),
                    |f, _| {
                        let o = f.load_i64(done);
                        let n = f.var(f.sub(f.i64(page), o));
                        if split > 0 {
                            for (e, pooled) in [(src, f.not(from_disk)), (dst, f.not(to_disk))] {
                                let c = f.add(f.mul(e, f.i64(page)), o);
                                f.if_(f.and(pooled, f.slt(c, f.i64(split))), |f| {
                                    let room = f.sub(f.i64(split), c);
                                    let cur = f.load_i64(n);
                                    f.store(n, f.select_int(f.slt(room, cur), room, cur));
                                });
                            }
                        }
                        let n = f.load_i64(n);
                        let bytes = f.mul(n, row);
                        let s_dev = dev(f, f.add(f.mul(src, f.i64(page)), o));
                        let d_dev = dev(f, f.add(f.mul(dst, f.i64(page)), o));
                        let h = f.at(host, f.mul(o, row));
                        f.if_else(
                            to_disk,
                            |f| {
                                fail(
                                    f,
                                    "cuMemcpyDtoHAsync_v2",
                                    &[h.into(), s_dev.into(), bytes.into(), stream.into()],
                                )
                            },
                            |f| {
                                f.if_else(
                                    from_disk,
                                    |f| {
                                        fail(
                                            f,
                                            "cuMemcpyHtoDAsync_v2",
                                            &[d_dev.into(), h.into(), bytes.into(), stream.into()],
                                        )
                                    },
                                    |f| {
                                        fail(
                                            f,
                                            "cuMemcpyDtoDAsync_v2",
                                            &[
                                                d_dev.into(),
                                                s_dev.into(),
                                                bytes.into(),
                                                stream.into(),
                                            ],
                                        )
                                    },
                                );
                            },
                        );
                        f.store(done, f.add(o, n));
                    },
                );
            });
            f.if_(beside, |f| f.ret(f.i64(0)));
            fail(f, "cuStreamSynchronize", &[stream.into()]);
            // From the swap file to the buffer, the bytes are already there.
            f.if_(f.and(swaps_in, f.slt(dst, f.i64(0))), |f| f.ret(f.i64(0)));
            f.if_(swaps_out, |f| {
                let ok = cx.kv_swap_io(f, true, stage, f.i64(total), slot_at(f, dst));
                f.if_(f.not(ok), |f| f.ret(f.i64(-3)));
            });
            f.ret(f.i64(0));
        })
    }

    /// Purpose: This function returns a page-locked buffer kept in global `name`,
    /// of `bytes`, allocated the first time, or null when it could not be.
    fn cu_host_buffer(&self, f: &F<'_, 'ctx>, name: &str, bytes: i64) -> PointerValue<'ctx> {
        let at = self.infer_global(name, Slot::Ptr);
        f.if_(f.is_null(f.load_ptr(at)), |f| {
            self.cu_current(f);
            self.cu_call(f, "cuMemAllocHost_v2", &[at.into(), f.i64(bytes).into()]);
        });
        f.load_ptr(at)
    }

    /// Purpose: This function returns the buffer a page passes through on its way
    /// to or from disk: every cache tensor's rows for its cells.
    pub(super) fn cu_page_stage(&self, f: &F<'_, 'ctx>) -> PointerValue<'ctx> {
        self.cu_host_buffer(f, "jade.cu.kv_stage", self.kv_page_bytes())
    }

    /// Purpose: This function returns the buffer a row of recurrent state passes
    /// through on its way to or from disk.
    pub(super) fn cu_state_stage(&self, f: &F<'_, 'ctx>) -> PointerValue<'ctx> {
        let bytes = self.plan().state_tensors.iter().map(|(_, row)| row).sum();
        let stage = self.cu_host_buffer(f, "jade.cu.state_stage", bytes);
        f.if_(f.is_null(stage), |f| f.fail("page-locked memory to save a prompt's state ran out"));
        stage
    }

    /// Purpose: This function returns `jade.cu.state_copy(row, out)`: a row of
    /// every tensor of recurrent state copies to [`Cx::cu_state_stage`], or with
    /// `out` 0 from it. Called with the lock held, between steps.
    pub(super) fn cu_state_copy_fn(&self) -> FunctionValue<'ctx> {
        let i64t = self.i64t();
        self.support("jade.cu.state_copy", None, &[i64t.into(), i64t.into()], |f| {
            let cx = f.cx;
            let (row, out) = (f.param_int(0), f.param_int(1));
            let stage = cx.cu_state_stage(f);
            cx.cu_current(f);
            let stream = f.load_ptr(cx.infer_global("jade.cu.stream", Slot::Ptr));
            let mut at = 0;
            for (tensor, bytes) in cx.plan().state_tensors.clone() {
                let dev = f.add(cx.cu_dev(f, tensor), f.mul(row, f.i64(bytes)));
                let host = f.at_c(stage, at);
                let what = "a prompt's state could not be copied: ";
                let size = f.i64(bytes);
                f.if_else(
                    f.ne(out, f.i64(0)),
                    |f| {
                        let args = [host.into(), dev.into(), size.into(), stream.into()];
                        cx.cu_check(f, "cuMemcpyDtoHAsync_v2", &args, what);
                    },
                    |f| {
                        let args = [dev.into(), host.into(), size.into(), stream.into()];
                        cx.cu_check(f, "cuMemcpyHtoDAsync_v2", &args, what);
                    },
                );
                at += bytes;
            }
            let what = "a prompt's state could not be copied: ";
            cx.cu_check(f, "cuStreamSynchronize", &[stream.into()], what);
            f.ret_void();
        })
    }

    /// Purpose: This function returns `jade.cu.cells_copy(src, dst, n)`: `n`
    /// cells of the pool, every cache tensor's rows, copy from physical cell
    /// `src` to `dst`, for `kv.slide` on pages (codegen/infer/slide.rs). The
    /// two runs do not overlap. Called with the lock held, between steps.
    pub(super) fn cu_cells_copy_fn(&self) -> FunctionValue<'ctx> {
        let i64t = self.i64t();
        let params = [i64t.into(), i64t.into(), i64t.into()];
        self.support("jade.cu.cells_copy", None, &params, |f| {
            let cx = f.cx;
            let plan = cx.plan().clone();
            let (src, dst, count) = (f.param_int(0), f.param_int(1), f.param_int(2));
            let split = plan.spill.as_ref().map_or(0, |s| s.cells);
            cx.cu_current(f);
            let stream = f.load_ptr(cx.infer_global("jade.cu.stream", Slot::Ptr));
            let table = cx.cu_cache_table();
            f.for_range(f.i64(0), f.i64(plan.cache.len() as i64), |f, ti, _| {
                let col = |f: &F<'_, 'ctx>, c: usize| cx.cu_cell(f, table, CACHE_COLS, ti, c);
                let row = col(f, 4);
                let base = cx.cu_dev_of(f, col(f, 0), col(f, 1));
                let over = cx.cu_dev_of(f, col(f, 2), col(f, 3));
                let dev = |f: &F<'_, 'ctx>, c: IntValue<'ctx>| {
                    let past = f.and(f.sgt(f.i64(split), f.i64(0)), f.sge(c, f.i64(split)));
                    f.select_int(
                        past,
                        f.add(over, f.mul(f.sub(c, f.i64(split)), row)),
                        f.add(base, f.mul(c, row)),
                    )
                };
                let done = f.var(f.i64(0));
                f.while_(
                    |f| f.slt(f.load_i64(done), count),
                    |f, _| {
                        let o = f.load_i64(done);
                        let n = f.var(f.sub(count, o));
                        if split > 0 {
                            for c in [f.add(src, o), f.add(dst, o)] {
                                f.if_(f.slt(c, f.i64(split)), |f| {
                                    let room = f.sub(f.i64(split), c);
                                    let cur = f.load_i64(n);
                                    f.store(n, f.select_int(f.slt(room, cur), room, cur));
                                });
                            }
                        }
                        let n = f.load_i64(n);
                        cx.cu_check(
                            f,
                            "cuMemcpyDtoDAsync_v2",
                            &[
                                dev(f, f.add(dst, o)).into(),
                                dev(f, f.add(src, o)).into(),
                                f.mul(n, row).into(),
                                stream.into(),
                            ],
                            "the GPU could not slide the KV cache: ",
                        );
                        f.store(done, f.add(o, n));
                    },
                );
            });
            cx.cu_check(
                f,
                "cuStreamSynchronize",
                &[stream.into()],
                "the GPU could not slide the KV cache: ",
            );
            f.ret_void();
        })
    }

    /// Purpose: This function returns a tensor's device address, from its
    /// region's opened base.
    fn cu_dev(&self, f: &F<'_, 'ctx>, a: Addr) -> IntValue<'ctx> {
        let base = f.load_ptr(f.elem(self.ptrt(), self.infer_regions("base"), f.i64(a.region)));
        let b = f.b.build_ptr_to_int(base, self.i64t(), "").expect("positioned");
        f.add(b, f.i64(a.offset))
    }

    /// Purpose: This function gives the device address a table row holds as
    /// a region and an offset, read when the program runs, or 0 for a region
    /// of -1, none.
    fn cu_dev_of(
        &self,
        f: &F<'_, 'ctx>,
        region: IntValue<'ctx>,
        offset: IntValue<'ctx>,
    ) -> IntValue<'ctx> {
        let none = f.slt(region, f.i64(0));
        let r = f.select_int(none, f.i64(0), region);
        let base = f.load_ptr(f.elem(self.ptrt(), self.infer_regions("base"), r));
        let b = f.b.build_ptr_to_int(base, self.i64t(), "").expect("positioned");
        f.select_int(none, f.i64(0), f.add(b, offset))
    }

    /// Purpose: This function adds a constant table of `width` words a row to
    /// the module, once, for code that loops over the model's layers or cache
    /// tensors when it runs: written out for each in the compiler, a 40-layer
    /// model's loop was some fifteen thousand lines of IR that LLVM optimized
    /// on every build.
    fn cu_table(&self, name: &str, width: usize, rows: &[Vec<i64>]) -> PointerValue<'ctx> {
        let name = self.scoped(name);
        if let Some(g) = self.module.get_global(&name) {
            return g.as_pointer_value();
        }
        let vals: Vec<_> = rows
            .iter()
            .flat_map(|r| {
                assert_eq!(r.len(), width, "a table row of {width} words");
                r.iter()
            })
            .map(|w| self.i64t().const_int(*w as u64, true))
            .collect();
        let arr = self.i64t().const_array(&vals);
        let g = self.module.add_global(arr.get_type(), None, &name);
        g.set_initializer(&arr);
        g.set_constant(true);
        g.set_linkage(Linkage::Private);
        g.as_pointer_value()
    }

    /// Purpose: This function gives the table of every cache tensor, a row
    /// each: where it is, its spill's region and offset (-1 for none), its
    /// row's bytes, and the bytes of a page of the tensors before it.
    fn cu_cache_table(&self) -> PointerValue<'ctx> {
        let plan = self.plan();
        let mut prefix = 0i64;
        let rows: Vec<Vec<i64>> = plan
            .cache
            .iter()
            .map(|t| {
                let (sr, so) = t.spill.map_or((-1, 0), |a| (a.region, a.offset));
                let row = vec![t.at.region, t.at.offset, sr, so, t.row, prefix];
                prefix += t.row * plan.page;
                row
            })
            .collect();
        self.cu_table("jade.cu.cache_table", CACHE_COLS, &rows)
    }

    /// Purpose: This function gives, for each op, how many of the ops straight
    /// after it are matmuls `k_mul_mv_cols` can work in the same launch: they
    /// read the same columns, and everything else the kernel needs that differs
    /// from the first's is fixed in the plan, so when the first may run on it
    /// they may too.
    fn cu_followers_table(&self) -> PointerValue<'ctx> {
        let ops = &self.plan().ops;
        // A tensor's words: region, offset, ne, nb, type, token dimension.
        let tensor = |r: &[i64; OP_WORDS], slot: usize| -> [i64; 12] {
            std::array::from_fn(|i| r[1 + slot * 12 + i])
        };
        let follows = |first: &[i64; OP_WORDS], r: &[i64; OP_WORDS]| {
            let (w, dst) = (tensor(r, 0), tensor(r, 4));
            let same_columns = tensor(first, 1) == tensor(r, 1) && tensor(first, 0)[2] == w[2];
            let on16 = w[1] % 16 == 0 && w[7] % 16 == 0;
            let per_block = kernels::MVC_ROWS * kernels::MVC_WARPS;
            let whole_blocks = dst[2] % per_block == 0 && dst[4] * dst[5] == 1;
            let types = kernels::MVC_TYPES.contains(&w[10]) && dst[10] == 0;
            r[73] == threads::MAT && same_columns && on16 && whole_blocks && types
        };
        let rows: Vec<Vec<i64>> = ops
            .iter()
            .enumerate()
            .map(|(i, first)| {
                let next = ops[i + 1..].iter().take(kernels::MVC_FOLLOWERS.len());
                let n = next.take_while(|r| first[73] == threads::MAT && follows(first, r)).count();
                vec![n as i64]
            })
            .collect();
        self.cu_table("jade.cu.followers", 1, &rows)
    }

    /// Purpose: This function gives the pieces a prompt step cuts the cache into
    /// for `k_flash_attn_tc`, so its blocks fill the GPU evenly. So many run at
    /// once, and a last round of a few takes as long as a full one. Each piece
    /// count costs its rounds times the cells of a piece and what a block costs
    /// to start, and this is the cheapest.
    ///
    /// Inputs:
    /// - `blocks`: the blocks for a cache in one piece.
    /// - `cells`: the cells the step reads.
    fn cu_attention_pieces(
        &self,
        f: &F<'_, 'ctx>,
        blocks: IntValue<'ctx>,
        cells: IntValue<'ctx>,
    ) -> IntValue<'ctx> {
        let sms = f.load_i64(self.infer_global("jade.cu.sms", Slot::Word(0)));
        let at_once = f.mul(sms, f.i64(kernels::FAT_BLOCKS_PER_SM));
        // A driver that does not say how many leaves the cache whole.
        let known = f.sgt(at_once, f.i64(0));
        let at_once = f.select_int(known, at_once, f.i64(1));
        let (best, least) = (f.var(f.i64(1)), f.var(f.i64(i64::MAX)));
        for pieces in 1..=kernels::FAT_PIECES {
            let all = f.mul(blocks, f.i64(pieces));
            let rounds = f.sdiv(f.add(all, f.sub(at_once, f.i64(1))), at_once);
            let each = f.add(f.sdiv(cells, f.i64(pieces)), f.i64(kernels::FAT_START_CELLS));
            let cost = f.mul(rounds, each);
            let better = f.and(known, f.slt(cost, f.load_i64(least)));
            f.if_(better, |f| {
                f.store(least, cost);
                f.store(best, f.i64(pieces));
            });
        }
        f.load_i64(best)
    }

    /// Purpose: This function returns `jade.infer.step(tokens, n, pos)` on an
    /// NVIDIA GPU: one forward step over `n` tokens, whose ids are `tokens`,
    /// an array of ints, at positions `pos` onward.
    ///
    /// A step of one token, which is every token of a reply after the first,
    /// launches the same kernels with the same parameters at every position:
    /// the position reaches the GPU only through the inputs, and attention
    /// reads the cells in use from VRAM. So the model's setup captures one as a
    /// CUDA graph, the inputs' copies, every kernel and the logits' copy, and
    /// every such step replays it with one call, rather than making some 650
    /// launches. A step of more tokens, reading a prompt, launches each kernel
    /// itself.
    pub(super) fn cu_step_fn(&self) -> FunctionValue<'ctx> {
        self.cu_step_of(false)
    }

    /// Purpose: This function returns `jade.cu.step.batch(_, n, _)`: one batch
    /// step, a token for each of the `n` sequences `jade.infer.batch.*` name
    /// (batch.rs), which leaves row `j` of the logits for member `j`. It runs
    /// the one-token kernels over every token, attention split along each
    /// token's own sequence, and replays a CUDA graph for each size of batch
    /// once it has made one. See design/dovata-batching.md.
    pub(super) fn cu_batch_step_fn(&self) -> FunctionValue<'ctx> {
        self.cu_step_of(true)
    }

    /// Purpose: This function builds the step, a prompt step of one sequence
    /// or, with `batched`, a batch step.
    fn cu_step_of(&self, batched: bool) -> FunctionValue<'ctx> {
        let (ptr, i64t) = (self.ptrt(), self.i64t());
        let name = if batched { "jade.cu.step.batch" } else { "jade.infer.step" };
        self.support(name, None, &[ptr.into(), i64t.into(), i64t.into()], |f| {
            let cx = f.cx;
            let p = cx.plan().clone();
            let (tokens, n, pos) = (f.param_ptr(0), f.param_int(1), f.param_int(2));
            // The rows of logits the step returns: one for each member of a
            // batch, one for a prompt.
            let outs = if batched { n } else { f.i64(1) };
            cx.cu_current(f);
            let hi = if batched {
                cx.infer_fill_batch(f, n)
            } else {
                cx.infer_fill_inputs(f, tokens, n, pos)
            };
            let s = cx.cu_stage_layout();
            let stage = f.load_ptr(cx.infer_global("jade.cu.stage", Slot::Ptr));
            // The cells the longest sequence holds once this step writes its
            // own, which attention reads through its page table.
            f.store(f.at_c(stage, s.cells), hi);
            // The page tables: for each token, where its sequence's pages start
            // and the cells it holds, then each sequence's pages.
            let pages = cx.plan().n_ctx / cx.plan().page;
            let i32t = cx.i32t();
            let table = f.at_c(stage, s.pages);
            let rows = if batched { n } else { f.i64(1) };
            let [_, b_slots, b_pos] = cx.batch_inputs();
            f.for_range(f.i64(0), rows, |f, j, _| {
                let (slot, cells) = if batched {
                    let slot = f.load_i64(f.elem(i64t, b_slots, j));
                    (slot, f.add(f.load_i64(f.elem(i64t, b_pos, j)), f.i64(1)))
                } else {
                    (f.load_i64(cx.kv_slot()), hi)
                };
                let start = f.add(f.mul(n, f.i64(2)), f.mul(j, f.i64(pages)));
                f.for_range(f.i64(0), f.i64(pages), |f, i, _| {
                    let pg = cx.kv_page(f, slot, i);
                    f.store(f.elem(i32t, table, f.add(start, i)), f.trunc(pg, i32t));
                });
                let own = |f: &F<'_, 'ctx>, t: IntValue<'ctx>| {
                    f.store(f.elem(i32t, table, t), f.trunc(start, i32t));
                    f.store(f.elem(i32t, table, f.add(n, t)), f.trunc(cells, i32t));
                };
                if batched {
                    own(f, j);
                } else {
                    f.for_range(f.i64(0), n, |f, t, _| own(f, t));
                }
            });
            let table_bytes = f.mul(f.add(f.mul(n, f.i64(2)), f.mul(rows, f.i64(pages))), f.i64(4));
            let stream = f.load_ptr(cx.infer_global("jade.cu.stream", Slot::Ptr));
            // A graph for each size of batch, the one-token prompt step's as a
            // batch of one.
            let graphs = cx.infer_global("jade.cu.graphs", Slot::Ptrs((cx.batch_max() + 1) as u32));
            let one = if batched { f.bool(true) } else { f.eq(n, f.i64(1)) };
            let graph_at = f.elem(ptr, graphs, if batched { n } else { f.i64(1) });
            let sync = |f: &F<'_, 'ctx>| {
                cx.cu_check(
                    f,
                    "cuStreamSynchronize",
                    &[stream.into()],
                    "the GPU could not run the model's step: ",
                );
            };
            f.if_(f.and(one, f.not(f.is_null(f.load_ptr(graph_at)))), |f| {
                let exec = f.load_ptr(graph_at);
                cx.cu_check(
                    f,
                    "cuGraphLaunch",
                    &[exec.into(), stream.into()],
                    "the GPU would not run the model's step: ",
                );
                sync(f);
                f.ret_void();
            });
            // A step of one token with no graph yet is captured as it is made.
            let capturing = f.var(f.i64(0));
            f.if_(one, |f| {
                cx.cu_check(
                    f,
                    "cuStreamBeginCapture_v2",
                    &[stream.into(), f.i32(CAPTURE_THREAD_LOCAL).into()],
                    "the model's step could not be recorded: ",
                );
                f.store(capturing, f.i64(1));
            });
            // Calls the driver, and on a failure ends a capture under way, so
            // the stream is usable again, before failing.
            let checked =
                |f: &F<'_, 'ctx>, name: &str, args: &[BasicMetadataValueEnum<'ctx>], what: &str| {
                    let r = cx.cu_call(f, name, args);
                    f.if_(f.ne(r, f.i32(0)), |f| {
                        f.if_(f.ne(f.load_i64(capturing), f.i64(0)), |f| {
                            let g = f.var(f.null());
                            cx.cu_call(f, "cuStreamEndCapture", &[stream.into(), g.into()]);
                        });
                        cx.cu_fail(f, what, r);
                    });
                };
            // The inputs, up: only the rows this step fills.
            let up = |f: &F<'_, 'ctx>,
                      dst: IntValue<'ctx>,
                      src: PointerValue<'ctx>,
                      bytes: IntValue<'ctx>| {
                checked(
                    f,
                    "cuMemcpyHtoDAsync_v2",
                    &[dst.into(), src.into(), bytes.into(), stream.into()],
                    "the model's inputs could not be copied to the GPU: ",
                );
            };
            let input = |f: &F<'_, 'ctx>, a: Addr, bytes: IntValue<'ctx>| {
                up(f, cx.cu_dev(f, a), cx.cu_input(f, a), bytes)
            };
            input(f, p.tokens, f.mul(n, f.i64(4)));
            input(f, p.positions, f.mul(n, f.i64(4)));
            input(f, p.k_cells, f.mul(n, f.i64(8)));
            input(f, p.v_cells, f.mul(n, f.i64(8)));
            input(f, p.out_ids, f.mul(outs, f.i64(4)));
            if let Some(states) = p.states {
                input(f, states.input, f.mul(n, f.i64(8)));
            }
            for (a, n) in &p.rot {
                input(f, *a, f.i64(n * n * 4));
            }
            let cells = f.load_i64(cx.infer_global("jade.cu.cells", Slot::Word(0)));
            up(f, cells, f.at_c(stage, s.cells), f.i64(8));
            let table_dev = f.load_i64(cx.infer_global("jade.cu.pages", Slot::Word(0)));
            up(f, table_dev, f.at_c(stage, s.pages), table_bytes);
            let states = f.load_i64(cx.infer_global("jade.cu.g.states", Slot::Word(0)));
            up(f, states, f.at_c(stage, s.states), f.mul(outs, f.i64(8)));

            // One launch per op, in order, each with its parameters packed
            // into one buffer.
            let params = f.alloca(i64t.array_type(abi::WORDS as u32));
            let size = f.var(f.i64((abi::WORDS * 8) as i64));
            let extra = f.alloca(ptr.array_type(5));
            let as_ptr = |f: &F<'_, 'ctx>, v: i64| {
                f.b.build_int_to_ptr(f.i64(v), ptr, "").expect("positioned")
            };
            // CU_LAUNCH_PARAM_BUFFER_POINTER, the buffer, CU_LAUNCH_PARAM_BUFFER_SIZE,
            // its size, CU_LAUNCH_PARAM_END.
            f.store(f.at_c(extra, 0), as_ptr(f, 1));
            f.store(f.at_c(extra, 8), params);
            f.store(f.at_c(extra, 16), as_ptr(f, 2));
            f.store(f.at_c(extra, 24), size);
            f.store(f.at_c(extra, 32), f.null());
            let table = cx.op_table();
            let followers = cx.cu_followers_table();
            let fns = cx.infer_global("jade.cu.kernels", Slot::Ptrs(KERNELS.len() as u32));
            // A step of more tokens stages its first two layers' experts not in
            // pages before it starts; each layer's last expert matmul stages
            // the layer two on.
            if cx.cu_stages() {
                f.if_(f.sgt(n, f.i64(1)), |f| {
                    cx.cu_prompt_experts(f, stream);
                    let copy = f.load_ptr(cx.infer_global("jade.cu.ex.copy", Slot::Ptr));
                    for r in 0..cx.plan().expert_picks.0.min(2) {
                        cx.cu_stage_row(f, f.i64(r));
                        let ready = cx.cu_stage_event(f, f.i64(r));
                        checked(
                            f,
                            "cuEventRecord",
                            &[ready.into(), copy.into()],
                            "the step could not mark its experts staged: ",
                        );
                    }
                });
            }
            let word_at = |i: usize| (i * 8) as i64;
            let i32t = cx.i32t();
            // The ops to come whose matmuls an earlier launch has worked.
            let worked = f.var(f.i64(0));
            f.for_range(f.i64(0), f.i64(p.ops.len() as i64), |f, op, _| {
                let rec = f.elem(i64t, table, f.mul(op, f.i64(OP_WORDS as i64)));
                let word = |f: &F<'_, 'ctx>, i: i64| f.load_i64(f.elem(i64t, rec, f.i64(i)));
                for slot in 0..5usize {
                    let b = 1 + slot as i64 * 12;
                    // The tensor's device address, or 0 for none.
                    let region = word(f, b);
                    let addr = f.var(f.i64(0));
                    f.if_(f.sge(region, f.i64(0)), |f| {
                        let base = f.load_ptr(f.elem(ptr, cx.infer_regions("base"), region));
                        let base = f.b.build_ptr_to_int(base, i64t, "").expect("positioned");
                        f.store(addr, f.add(base, word(f, b + 1)));
                    });
                    f.store(f.at_c(params, word_at(slot)), f.load_i64(addr));
                    // Its shape, with the real token count where the plan has
                    // the step's.
                    let axis = word(f, b + 11);
                    let t = abi::tensor(slot);
                    for d in 0..4usize {
                        let ne = word(f, b + 2 + d as i64);
                        let ne = f.select_int(f.eq(axis, f.i64(d as i64)), n, ne);
                        let ne = f.select_int(f.eq(axis, f.i64(d as i64 + 4)), outs, ne);
                        f.store(f.at_c(params, word_at(t + d)), ne);
                        f.store(f.at_c(params, word_at(t + 4 + d)), word(f, b + 6 + d as i64));
                    }
                    f.store(f.at_c(params, word_at(t + 8)), word(f, b + 10));
                }
                for k in 0..4usize {
                    f.store(f.at_c(params, word_at(abi::FLOATS + k)), word(f, 61 + k as i64));
                }
                for k in 0..8usize {
                    f.store(f.at_c(params, word_at(abi::INTS + k)), word(f, 65 + k as i64));
                }
                f.store(f.at_c(params, word_at(abi::INTS + 6)), cells);
                // Mamba-2's kernels find each token's rows of state at int 1.
                if let Some(states) = p.states {
                    let op = word(f, 0);
                    f.if_(f.or(f.eq(op, f.i64(SSM_CONV)), f.eq(op, f.i64(SSM_SCAN))), |f| {
                        let at = cx.cu_dev(f, states.input);
                        f.store(f.at_c(params, word_at(abi::INTS + 1)), at);
                    });
                }
                // A layer's first mul_mat_id counts its picks: int 0 is where
                // its layer's row of counts is, from the plan's place in the
                // table plus one.
                // A mul_mat_id over experts split between VRAM and host memory
                // finds them through its table: int 1 is where the table starts.
                let table = word(f, 66);
                f.if_(f.and(f.eq(word(f, 0), f.i64(16)), f.sgt(table, f.i64(0))), |f| {
                    let mut all =
                        f.load_i64(cx.infer_global("jade.cu.expert_addrs", Slot::Word(0)));
                    if cx.cu_stages() {
                        // A step of more tokens reads the experts not in pages
                        // from where they are staged.
                        let staged =
                            f.load_i64(cx.infer_global("jade.cu.ex.prompt_addrs", Slot::Word(0)));
                        all = f.select_int(f.sgt(n, f.i64(1)), staged, all);
                        // Wait for this layer's staging before its first.
                        let first = word(f, 67);
                        f.if_(f.and(f.sgt(n, f.i64(1)), f.sgt(first, f.i64(0))), |f| {
                            let ev = cx.cu_stage_event(f, f.srem(f.sub(first, f.i64(1)), f.i64(2)));
                            checked(
                                f,
                                "cuStreamWaitEvent",
                                &[stream.into(), ev.into(), f.i32(0).into()],
                                "the step could not wait for its experts: ",
                            );
                        });
                        // A step of one token pages in the experts it picked
                        // before its layer's first.
                        f.if_(f.and(f.eq(n, f.i64(1)), f.sgt(first, f.i64(0))), |f| {
                            let place = cx.cu_pool_place(f, f.sub(first, f.i64(1)));
                            f.store(f.at_c(params, word_at(abi::INTS + 2)), place);
                            let fetch = kernels::FETCH_BLOCKS;
                            for (name, blocks) in [("k_expert_swap", 1), ("k_expert_fetch", fetch)]
                            {
                                let func = cx.infer_global(&format!("jade.cu.{name}"), Slot::Ptr);
                                let one = f.i32(1);
                                checked(
                                    f,
                                    "cuLaunchKernel",
                                    &[
                                        f.load_ptr(func).into(),
                                        f.i32(blocks).into(),
                                        one.into(),
                                        one.into(),
                                        f.i32(kernels::POOL_THREADS).into(),
                                        one.into(),
                                        one.into(),
                                        f.i32(0).into(),
                                        stream.into(),
                                        f.null().into(),
                                        extra.into(),
                                    ],
                                    "the GPU would not page in the step's experts: ",
                                );
                            }
                        });
                    }
                    let at = f.add(all, f.mul(f.sub(table, f.i64(1)), f.i64(8)));
                    f.store(f.at_c(params, word_at(abi::INTS + 1)), at);
                });
                let row = word(f, 65);
                f.if_(f.and(f.eq(word(f, 0), f.i64(16)), f.sgt(row, f.i64(0))), |f| {
                    let picks = f.load_i64(cx.infer_global("jade.cu.picks", Slot::Word(0)));
                    let at = f.add(picks, f.mul(f.sub(row, f.i64(1)), f.i64(4)));
                    f.store(f.at_c(params, word_at(abi::INTS)), at);
                });
                // A cache that spills: the record gives where its cells past the
                // split are as a region and an offset, ints 1 and 2, and for V 3 and
                // 4; the kernel takes them as addresses, ints 1 and 2.
                let split = word(f, 65);
                let writes = f.eq(word(f, 0), f.i64(7));
                let attends = f.eq(word(f, 73), f.i64(threads::ATTENTION));
                f.if_(f.and(f.sgt(split, f.i64(0)), f.or(writes, attends)), |f| {
                    let addr = |f: &F<'_, 'ctx>, region: IntValue<'ctx>, off: IntValue<'ctx>| {
                        let base = f.load_ptr(f.elem(ptr, cx.infer_regions("base"), region));
                        f.add(f.b.build_ptr_to_int(base, i64t, "").expect("positioned"), off)
                    };
                    f.store(
                        f.at_c(params, word_at(abi::INTS + 1)),
                        addr(f, word(f, 66), word(f, 67)),
                    );
                    f.if_(attends, |f| {
                        f.store(
                            f.at_c(params, word_at(abi::INTS + 2)),
                            addr(f, word(f, 68), word(f, 69)),
                        );
                    });
                });
                // Attention reads the step's sequence through its page table:
                // int 3 its address, int 4 the log2 of a page's cells.
                f.if_(attends, |f| {
                    f.store(f.at_c(params, word_at(abi::INTS + 3)), table_dev);
                    let shift = cx.plan().page.trailing_zeros() as i64;
                    f.store(f.at_c(params, word_at(abi::INTS + 4)), f.i64(shift));
                });
                let ne = |f: &F<'_, 'ctx>, slot: usize, d: usize| {
                    f.load_i64(f.at_c(params, word_at(abi::tensor(slot) + d)))
                };
                let all = |f: &F<'_, 'ctx>, slot: usize| {
                    let a = f.mul(ne(f, slot, 0), ne(f, slot, 1));
                    f.mul(a, f.mul(ne(f, slot, 2), ne(f, slot, 3)))
                };
                let rule = word(f, 73);
                let count = f.var(all(f, 4));
                f.if_(f.eq(rule, f.i64(threads::DST_ROWS)), |f| {
                    f.store(count, f.mul(ne(f, 4, 1), f.mul(ne(f, 4, 2), ne(f, 4, 3))));
                });
                f.if_(f.eq(rule, f.i64(threads::SRC1)), |f| f.store(count, all(f, 1)));
                f.if_(f.eq(rule, f.i64(threads::CHANNELS)), |f| f.store(count, ne(f, 4, 0)));
                f.if_(f.eq(rule, f.i64(threads::ATTENTION)), |f| {
                    f.store(count, f.mul(ne(f, 0, 1), ne(f, 0, 2)));
                });
                // Attention over more than one token runs tiled, one block per
                // head and FA_TOKENS tokens, when its heads are narrow enough.
                // A batch step's tokens are each another sequence's, so they
                // share no cells: never tiled.
                let fa_tile = f.and(
                    f.and(
                        f.eq(rule, f.i64(threads::ATTENTION)),
                        f.and(f.sgt(ne(f, 0, 1), f.i64(1)), f.bool(!batched)),
                    ),
                    f.and(
                        f.and(
                            f.sle(ne(f, 0, 0), f.i64(kernels::FA_MAX_HEAD)),
                            f.eq(f.srem(ne(f, 0, 0), f.i64(4)), f.i64(0)),
                        ),
                        f.eq(ne(f, 0, 0), ne(f, 2, 0)),
                    ),
                );
                f.if_(fa_tile, |f| {
                    let tiles = f.sdiv(
                        f.add(ne(f, 0, 1), f.i64(kernels::FA_TOKENS - 1)),
                        f.i64(kernels::FA_TOKENS),
                    );
                    f.store(count, f.mul(ne(f, 0, 2), tiles));
                });
                // And on the tensor cores, one block per head and FAT_TOKENS
                // tokens, over the usual cache: f16, packed along each cell, its
                // rows and heads on 16 bytes, heads a multiple of 16 wide.
                let on16 =
                    |f: &F<'_, 'ctx>, v: IntValue<'ctx>| f.eq(f.srem(v, f.i64(16)), f.i64(0));
                let mut packed = f.eq(f.srem(ne(f, 0, 0), f.i64(16)), f.i64(0));
                for slot in [1usize, 2] {
                    let addr = f.load_i64(f.at_c(params, word_at(slot)));
                    packed = f.and(
                        packed,
                        f.and(f.eq(ne(f, slot, 8), f.i64(1)), f.eq(ne(f, slot, 4), f.i64(2))),
                    );
                    packed = f.and(
                        packed,
                        f.and(
                            on16(f, ne(f, slot, 5)),
                            f.and(on16(f, ne(f, slot, 6)), on16(f, addr)),
                        ),
                    );
                }
                for i in [1usize, 2] {
                    packed =
                        f.and(packed, on16(f, f.load_i64(f.at_c(params, word_at(abi::INTS + i)))));
                }
                let fa_tc = f.and(fa_tile, packed);
                // The pieces it cuts the cache into.
                let pieces = f.var(f.i64(1));
                // Attention for one token over the same cache, heads at most
                // SPLIT_MAX_HEAD wide, runs split along the cache: k_attn_part,
                // a block for every KV head, group of query heads and piece,
                // then k_attn_merge, below, a block for every query head.
                // And so is each token of a batch step, over its own sequence.
                let split_attn = f.and(
                    f.and(
                        f.eq(rule, f.i64(threads::ATTENTION)),
                        f.or(f.eq(ne(f, 0, 1), f.i64(1)), f.bool(batched)),
                    ),
                    f.and(
                        packed,
                        f.and(
                            f.sle(ne(f, 0, 0), f.i64(kernels::SPLIT_MAX_HEAD)),
                            f.eq(ne(f, 0, 0), ne(f, 2, 0)),
                        ),
                    ),
                );
                f.if_(split_attn, |f| {
                    let group = f.sdiv(ne(f, 0, 2), ne(f, 1, 2));
                    let subs = f.sdiv(
                        f.add(group, f.i64(kernels::SPLIT_GROUP - 1)),
                        f.i64(kernels::SPLIT_GROUP),
                    );
                    let per_token = f.mul(f.mul(ne(f, 1, 2), subs), f.i64(kernels::ATTN_PARTS));
                    f.store(count, f.mul(per_token, ne(f, 0, 1)));
                    let scratch = f.load_i64(cx.infer_global("jade.cu.scratch", Slot::Word(0)));
                    f.store(f.at_c(params, word_at(abi::INTS + 5)), scratch);
                });
                f.if_(fa_tc, |f| {
                    let tiles = f.sdiv(
                        f.add(ne(f, 0, 1), f.i64(kernels::FAT_TOKENS - 1)),
                        f.i64(kernels::FAT_TOKENS),
                    );
                    let blocks = f.mul(ne(f, 0, 2), tiles);
                    f.store(pieces, cx.cu_attention_pieces(f, blocks, hi));
                    f.store(count, f.mul(blocks, f.load_i64(pieces)));
                    let cut = f.load_i64(cx.infer_global("jade.cu.fa_cut", Slot::Word(0)));
                    f.store(f.at_c(params, word_at(abi::INTS + 5)), cut);
                });
                // A mul_mat over more than one token runs on the tensor cores,
                // in tiles of TC_TILE rows by TC_TILE tokens. A batch step's runs
                // what a step of one token does, over each token, so a reply's
                // arithmetic is the same alone and in a batch.
                let many = f.and(f.sgt(ne(f, 4, 1), f.i64(1)), f.bool(!batched));
                let tensor = f.and(f.eq(rule, f.i64(threads::MAT)), many);
                f.if_(tensor, |f| {
                    let tile = f.i64(kernels::TC_TILE);
                    let rows = f.sdiv(f.add(ne(f, 4, 0), f.i64(kernels::TC_TILE - 1)), tile);
                    let cols = f.sdiv(f.add(ne(f, 4, 1), f.i64(kernels::TC_TILE - 1)), tile);
                    f.store(count, f.mul(f.mul(rows, cols), f.mul(ne(f, 4, 2), ne(f, 4, 3))));
                });
                let tiled = f.bool(false);
                // A mul_mat_id over more than one token runs as one block per
                // expert and tile of its rows, but for a batch's, as above.
                let many = f.and(f.sgt(ne(f, 4, 2), f.i64(1)), f.bool(!batched));
                let tiled_id = f.and(f.eq(rule, f.i64(threads::MAT_ID)), many);
                f.if_(tiled_id, |f| {
                    let tile = f.i64(kernels::TC_TILE);
                    let rows = f.sdiv(f.add(ne(f, 4, 0), f.i64(kernels::TC_TILE - 1)), tile);
                    f.store(count, f.mul(rows, ne(f, 0, 2)));
                    // Its picks, sorted by expert first, a warp for each.
                    let lists = f.load_i64(cx.infer_global("jade.cu.pick_lists", Slot::Word(0)));
                    f.store(f.at_c(params, word_at(abi::INTS + 4)), lists);
                    let experts = ne(f, 0, 2);
                    f.store(f.at_c(params, word_at(abi::INTS + 7)), experts);
                    let warps = f.i64(kernels::BLOCK / 32);
                    let blocks = f.sdiv(f.add(experts, f.i64(kernels::BLOCK / 32 - 1)), warps);
                    let one = f.i32(1);
                    checked(
                        f,
                        "cuLaunchKernel",
                        &[
                            f.load_ptr(cx.infer_global("jade.cu.expert_picks", Slot::Ptr)).into(),
                            f.trunc(blocks, i32t).into(),
                            one.into(),
                            one.into(),
                            f.i32(kernels::BLOCK).into(),
                            one.into(),
                            one.into(),
                            f.i32(0).into(),
                            stream.into(),
                            f.null().into(),
                            extra.into(),
                        ],
                        "the GPU would not run a kernel of the model's step: ",
                    );
                });
                let count = f.load_i64(count);
                f.store(f.at_c(params, word_at(abi::INTS + 7)), count);
                // A k_mul_mm or k_mul_mm_id tile and an attention head each have
                // a block of their own; every other op packs its threads into blocks of
                // BLOCK.
                let attention = f.and(
                    f.and(f.eq(rule, f.i64(threads::ATTENTION)), f.not(fa_tile)),
                    f.not(split_attn),
                );
                let kernel = f.select_int(
                    tiled,
                    f.i64(MUL_MM),
                    f.select_int(tiled_id, f.i64(MUL_MM_ID), word(f, 0)),
                );
                let tiled = f.or(tiled, tiled_id);
                // A norm has a block for every row, as wide as the plan says.
                let norm = f.eq(kernel, f.i64(NORM));
                let own = f.or(f.or(f.or(f.or(tiled, attention), fa_tile), tensor), split_attn);
                let own = f.or(own, norm);
                let threads = f.mul(count, word(f, 74));
                let blocks = f.select_int(
                    own,
                    count,
                    f.sdiv(f.add(threads, f.i64(kernels::BLOCK - 1)), f.i64(kernels::BLOCK)),
                );
                // A mul_mat for one token runs a k_mul_mv kernel, a block of
                // MV_WARPS warps for MV_WARPS / slices groups of so many rows,
                // as the plan chose, ints 3 and 4, when its rows all read
                // whole and come in whole blocks: rows that start on 16 bytes
                // for q4_K and q5_K, on 2 for the rest, and M a multiple of the
                // block's rows. Otherwise k_mul_mat, a warp for every output.
                let mul_mat =
                    KERNELS.iter().position(|k| *k == "k_mul_mat").expect("k_mul_mat") as i64;
                // Only a mul_mat's record holds a layout there: attention's
                // ints 3 and 4 are where V spills, when the cache spills, and
                // read as a layout they divided by zero.
                let mv_rows = word(f, 65 + 3);
                let slices = word(f, 65 + 4);
                let chosen = f.and(
                    f.eq(word(f, 0), f.i64(mul_mat)),
                    f.and(
                        f.sgt(mv_rows, f.i64(0)),
                        f.and(f.sgt(slices, f.i64(0)), f.sle(slices, f.i64(kernels::MV_WARPS))),
                    ),
                );
                let mv_rows = f.select_int(chosen, mv_rows, f.i64(1));
                let slices = f.select_int(chosen, slices, f.i64(1));
                let per_block = f.mul(mv_rows, f.sdiv(f.i64(kernels::MV_WARPS), slices));
                let per_block = f.select_int(f.sgt(per_block, f.i64(0)), per_block, f.i64(1));
                let wt = ne(f, 0, 8);
                let wide = f.or(
                    f.or(f.eq(wt, f.i64(12)), f.eq(wt, f.i64(13))),
                    f.or(
                        f.eq(wt, f.i64(dovata::repack::Q6_K_R as i64)),
                        f.eq(wt, f.i64(dovata::repack::Q4_K_R as i64)),
                    ),
                );
                let mask = f.select_int(wide, f.i64(15), f.i64(1));
                let w_addr = f.load_i64(f.at_c(params, word_at(0)));
                let aligned = f.and(
                    f.eq(f.and(w_addr, mask), f.i64(0)),
                    f.eq(f.and(ne(f, 0, 5), mask), f.i64(0)),
                );
                // Only a step of one token: one of more runs on the tensor cores.
                let one = f.and(f.eq(kernel, f.i64(mul_mat)), f.not(tensor));
                // `k_mul_mv` reads float weights; k_mul_mv_cols, below, takes the
                // block types, and k_mul_mat what neither can.
                let floats = [0, 1, 30]
                    .map(|t| f.eq(wt, f.i64(t)))
                    .into_iter()
                    .fold(f.bool(false), |a, t| f.or(a, t));
                let mv = f.and(
                    f.and(f.and(one, chosen), floats),
                    f.and(aligned, f.eq(f.srem(ne(f, 4, 0), per_block), f.i64(0))),
                );
                let blocks = f.select_int(mv, f.sdiv(count, per_block), blocks);
                let width = f.select_int(
                    tiled,
                    f.i64(kernels::TC_THREADS),
                    f.select_int(
                        attention,
                        f.i64(kernels::ATTN_BLOCK),
                        f.select_int(
                            fa_tile,
                            f.select_int(
                                fa_tc,
                                f.i64(kernels::FAT_THREADS),
                                f.i64(kernels::FA_THREADS),
                            ),
                            f.select_int(
                                tensor,
                                f.i64(kernels::TC_THREADS),
                                f.select_int(
                                    split_attn,
                                    f.i64(kernels::SPLIT_THREADS),
                                    f.i64(kernels::BLOCK),
                                ),
                            ),
                        ),
                    ),
                );
                let width = f.select_int(mv, f.i64(kernels::MV_WARPS * 32), width);
                let width = f.select_int(norm, word(f, 74), width);
                // A batch step of a few tokens multiplies them all with one read
                // of the weights, k_mul_mv_cols, when the rows read whole and come
                // in whole blocks; the tensor cores' tiles would be mostly empty.
                // So does every matmul of one token, the columns rounded to bytes
                // the same way, so a reply's token comes out the same whether it
                // ran alone or in a batch: a column's arithmetic in the kernel
                // does not depend on the columns beside it.
                let mvc_rows = kernels::MVC_ROWS * kernels::MVC_WARPS;
                let cnt = ne(f, 4, 1);
                let mvc = {
                    // Columns of f32 on 16 bytes, packed, K a multiple of 32,
                    // and weights of a block type.
                    let x_addr = f.load_i64(f.at_c(params, word_at(1)));
                    let mut quant = f.bool(false);
                    for t in kernels::MVC_TYPES {
                        quant = f.or(quant, f.eq(ne(f, 0, 8), f.i64(t)));
                    }
                    let x_ok = f.and(
                        f.and(f.eq(ne(f, 1, 8), f.i64(0)), f.eq(ne(f, 1, 4), f.i64(4))),
                        f.and(
                            f.eq(f.and(f.or(x_addr, ne(f, 1, 5)), f.i64(15)), f.i64(0)),
                            f.and(f.eq(f.srem(ne(f, 0, 0), f.i64(32)), f.i64(0)), quant),
                        ),
                    );
                    let shape = f.and(
                        f.and(
                            f.eq(f.srem(ne(f, 4, 0), f.i64(mvc_rows)), f.i64(0)),
                            f.eq(f.mul(ne(f, 4, 2), ne(f, 4, 3)), f.i64(1)),
                        ),
                        x_ok,
                    );
                    let fits = f.or(f.bool(batched), f.eq(cnt, f.i64(1)));
                    f.and(f.and(f.eq(rule, f.i64(threads::MAT)), aligned), f.and(shape, fits))
                };
                let cols = f.select_int(
                    f.sle(cnt, f.i64(1)),
                    f.i64(1),
                    f.select_int(
                        f.sle(cnt, f.i64(2)),
                        f.i64(2),
                        f.select_int(f.sle(cnt, f.i64(4)), f.i64(4), f.i64(8)),
                    ),
                );
                let passes = f.sdiv(f.add(cnt, f.sub(cols, f.i64(1))), cols);
                let mvc_blocks = f.mul(f.sdiv(ne(f, 4, 0), f.i64(mvc_rows)), passes);
                let blocks = f.select_int(mvc, mvc_blocks, blocks);
                let width = f.select_int(mvc, f.i64(kernels::MVC_WARPS * 32), width);
                f.if_(mvc, |f| f.store(f.at_c(params, word_at(abi::INTS + 7)), mvc_blocks));
                let func = f.load_ptr(f.elem(ptr, fns, kernel));
                let mut func = func;
                for (name, rows, n_slices) in kernels::MV_KERNELS {
                    let v = f.load_ptr(cx.infer_global(&format!("jade.cu.{name}"), Slot::Ptr));
                    let pick =
                        f.and(mv, f.and(f.eq(mv_rows, f.i64(rows)), f.eq(slices, f.i64(n_slices))));
                    func =
                        f.b.build_select(pick, v, func, "")
                            .expect("positioned")
                            .into_pointer_value();
                }
                let tile_fn = f.load_ptr(cx.infer_global("jade.cu.fa_tile", Slot::Ptr));
                let func =
                    f.b.build_select(fa_tile, tile_fn, func, "")
                        .expect("positioned")
                        .into_pointer_value();
                // Built for heads 128 wide, as most models' are, or for any.
                let any = f.load_ptr(cx.infer_global("jade.cu.fa_tc", Slot::Ptr));
                let wide = f.load_ptr(cx.infer_global("jade.cu.fa_tc_128", Slot::Ptr));
                let is_128 = f.eq(ne(f, 0, 0), f.i64(128));
                let fa_tc_fn = f.b.build_select(is_128, wide, any, "").expect("positioned");
                let fa_tc_fn = fa_tc_fn.into_pointer_value();
                let func =
                    f.b.build_select(fa_tc, fa_tc_fn, func, "")
                        .expect("positioned")
                        .into_pointer_value();
                // Repacked weights, K whole blocks of 256, packed f32 columns and
                // sums: the tensor cores take them as bytes.
                // So do weights in blocks of 32, as the file has them, an expert's too, in
                // the same tiles as any other type.
                let columns = {
                    let x_addr = f.load_i64(f.at_c(params, word_at(1)));
                    f.and(
                        f.and(f.eq(ne(f, 1, 8), f.i64(0)), f.eq(ne(f, 1, 4), f.i64(4))),
                        f.eq(f.and(f.or(x_addr, ne(f, 1, 5)), f.i64(15)), f.i64(0)),
                    )
                };
                let flat = f.eq(f.mul(ne(f, 4, 2), ne(f, 4, 3)), f.i64(1));
                let in_bytes = {
                    let mut repacked = f.bool(false);
                    for t in kernels::STAGED {
                        repacked = f.or(repacked, f.eq(ne(f, 0, 8), f.i64(t)));
                    }
                    let sums = f
                        .and(f.and(f.eq(ne(f, 4, 8), f.i64(0)), f.eq(ne(f, 4, 4), f.i64(4))), flat);
                    let whole = f.eq(f.srem(ne(f, 0, 0), f.i64(256)), f.i64(0));
                    let fits = f.and(f.and(repacked, whole), f.and(columns, sums));
                    f.and(f.and(tensor, f.not(mvc)), fits)
                };
                let blocks_of_32 = {
                    let mut takes = f.bool(false);
                    for (t, _) in kernels::BLOCKS_OF_32 {
                        takes = f.or(takes, f.eq(ne(f, 0, 8), f.i64(t)));
                    }
                    let whole = f.eq(f.srem(ne(f, 0, 0), f.i64(32)), f.i64(0));
                    f.and(f.and(takes, whole), columns)
                };
                let mm_in_blocks = f.and(f.and(tensor, f.not(mvc)), f.and(blocks_of_32, flat));
                let id_in_blocks = {
                    let packed = f.eq(f.mul(ne(f, 1, 1), ne(f, 1, 5)), ne(f, 1, 6));
                    f.and(tiled_id, f.and(blocks_of_32, packed))
                };
                let tiles =
                    |of: IntValue<'ctx>, size: i64| f.sdiv(f.add(of, f.i64(size - 1)), f.i64(size));
                let byte_tiles = f.mul(
                    tiles(ne(f, 4, 0), kernels::MMQ_ROWS),
                    tiles(ne(f, 4, 1), kernels::MMQ_COLS),
                );
                let blocks = f.select_int(in_bytes, byte_tiles, blocks);
                let width = f.select_int(in_bytes, f.i64(kernels::MMQ_THREADS), width);
                let tc_fn = f.load_ptr(cx.infer_global("jade.cu.mm_tc", Slot::Ptr));
                let func =
                    f.b.build_select(tensor, tc_fn, func, "")
                        .expect("positioned")
                        .into_pointer_value();
                let mm_q8 = f.load_ptr(cx.infer_global("jade.cu.mm_q8", Slot::Ptr));
                let func =
                    f.b.build_select(in_bytes, mm_q8, func, "")
                        .expect("positioned")
                        .into_pointer_value();
                let mm_blocks = f.load_ptr(cx.infer_global("jade.cu.mm_blocks", Slot::Ptr));
                let func =
                    f.b.build_select(mm_in_blocks, mm_blocks, func, "")
                        .expect("positioned")
                        .into_pointer_value();
                let mm_id_blocks = f.load_ptr(cx.infer_global("jade.cu.mm_id_blocks", Slot::Ptr));
                let func =
                    f.b.build_select(id_in_blocks, mm_id_blocks, func, "")
                        .expect("positioned")
                        .into_pointer_value();
                let ap_fn = f.load_ptr(cx.infer_global("jade.cu.ap", Slot::Ptr));
                let mut func =
                    f.b.build_select(split_attn, ap_fn, func, "")
                        .expect("positioned")
                        .into_pointer_value();
                for (name, c) in kernels::MVC_KERNELS {
                    let v = f.load_ptr(cx.infer_global(&format!("jade.cu.{name}"), Slot::Ptr));
                    let pick = f.and(mvc, f.eq(cols, f.i64(c)));
                    func =
                        f.b.build_select(pick, v, func, "")
                            .expect("positioned")
                            .into_pointer_value();
                }
                // The matmuls straight after that read the same columns go in the
                // same launch: a layer's q, k and v, and its gate and up.
                let was_worked = f.sgt(f.load_i64(worked), f.i64(0));
                let count = f.select_int(was_worked, f.i64(0), count);
                let reads_columns = f.and(mvc, f.sgt(count, f.i64(0)));
                let total = f.var(blocks);
                f.if_else(
                    was_worked,
                    |f| f.store(worked, f.sub(f.load_i64(worked), f.i64(1))),
                    |f| {
                        let n_after = f.load_i64(f.elem(i64t, followers, op));
                        f.store(worked, f.select_int(reads_columns, n_after, f.i64(0)));
                    },
                );
                f.if_(reads_columns, |f| {
                    for (i, slot) in kernels::MVC_FOLLOWERS.into_iter().enumerate() {
                        let there = f.sgt(f.load_i64(worked), f.i64(i as i64));
                        let next = f.mul(f.i64(i as i64 + 1), f.i64(OP_WORDS as i64));
                        let next = f.elem(i64t, rec, next);
                        let word =
                            |f: &F<'_, 'ctx>, w: i64| f.load_i64(f.elem(i64t, next, f.i64(w)));
                        let put = |f: &F<'_, 'ctx>, w: usize, v: IntValue<'ctx>| {
                            f.store(f.at_c(params, word_at(w)), v);
                        };
                        let address = |f: &F<'_, 'ctx>, b: i64| {
                            let base = f.elem(ptr, cx.infer_regions("base"), word(f, b));
                            f.add(f.ptr_to_int(f.load_ptr(base)), word(f, b + 1))
                        };
                        put(f, slot, f.i64(0));
                        f.if_(there, |f| {
                            // Its weights, then its destination.
                            let (w, dst, t) = (1i64, 49i64, abi::tensor(slot));
                            let rows = word(f, dst + 2);
                            put(f, slot, address(f, w));
                            put(f, t + 1, rows);
                            put(f, t + 2, address(f, dst));
                            put(f, t + 3, word(f, dst + 7));
                            put(f, t + 5, word(f, w + 7));
                            put(f, t + 8, word(f, w + 10));
                            let more = f.mul(f.sdiv(rows, f.i64(mvc_rows)), passes);
                            f.store(total, f.add(f.load_i64(total), more));
                        });
                    }
                });
                let blocks = f.load_i64(total);
                // k_mul_mv_cols and k_mul_mm_q8 read their columns as k_mul_mv_q8
                // readies them.
                let in_bytes = f.or(in_bytes, f.or(mm_in_blocks, id_in_blocks));
                let rounds = f.or(reads_columns, f.and(in_bytes, f.sgt(count, f.i64(0))));
                f.if_(rounds, |f| {
                    let q8 = f.load_i64(cx.infer_global("jade.cu.q8", Slot::Word(0)));
                    f.store(f.at_c(params, word_at(abi::INTS + 5)), q8);
                    let columns = f.select_int(id_in_blocks, f.mul(ne(f, 1, 1), ne(f, 1, 2)), cnt);
                    let threads = f.mul(columns, f.sdiv(ne(f, 0, 0), f.i64(32)));
                    f.store(f.at_c(params, word_at(abi::INTS + 7)), threads);
                    let q8_blocks = f.sdiv(f.add(threads, f.i64(255)), f.i64(256));
                    let one = f.i32(1);
                    checked(
                        f,
                        "cuLaunchKernel",
                        &[
                            f.load_ptr(cx.infer_global("jade.cu.k_mul_mv_q8", Slot::Ptr)).into(),
                            f.trunc(q8_blocks, i32t).into(),
                            one.into(),
                            one.into(),
                            f.i32(256).into(),
                            one.into(),
                            one.into(),
                            f.i32(0).into(),
                            stream.into(),
                            f.null().into(),
                            extra.into(),
                        ],
                        "the GPU would not run a kernel of the model's step: ",
                    );
                    f.store(f.at_c(params, word_at(abi::INTS + 7)), blocks);
                });
                f.if_(f.sgt(count, f.i64(0)), |f| {
                    let one = f.i32(1);
                    checked(
                        f,
                        "cuLaunchKernel",
                        &[
                            func.into(),
                            f.trunc(blocks, i32t).into(),
                            one.into(),
                            one.into(),
                            f.trunc(width, i32t).into(),
                            one.into(),
                            one.into(),
                            f.i32(0).into(),
                            stream.into(),
                            f.null().into(),
                            extra.into(),
                        ],
                        "the GPU would not run a kernel of the model's step: ",
                    );
                });
                // After a layer's last expert matmul its staging buffer is
                // free: stage layer + 2 in it.
                if cx.cu_stages() {
                    let last = word(f, 68);
                    let is_last = f.and(f.eq(word(f, 0), f.i64(16)), f.sgt(last, f.i64(0)));
                    f.if_(f.and(f.sgt(n, f.i64(1)), is_last), |f| {
                        let row = f.sub(last, f.i64(1));
                        let par = f.srem(row, f.i64(2));
                        let done = cx.cu_stage_event(f, f.add(par, f.i64(2)));
                        checked(
                            f,
                            "cuEventRecord",
                            &[done.into(), stream.into()],
                            "the step could not mark its experts used: ",
                        );
                        let next = f.add(row, f.i64(2));
                        f.if_(f.slt(next, f.i64(cx.plan().expert_picks.0)), |f| {
                            let copy = f.load_ptr(cx.infer_global("jade.cu.ex.copy", Slot::Ptr));
                            checked(
                                f,
                                "cuStreamWaitEvent",
                                &[copy.into(), done.into(), f.i32(0).into()],
                                "the experts' copies could not wait for the step: ",
                            );
                            cx.cu_stage_row(f, next);
                            let ready = cx.cu_stage_event(f, par);
                            checked(
                                f,
                                "cuEventRecord",
                                &[ready.into(), copy.into()],
                                "the step could not mark its experts staged: ",
                            );
                        });
                    });
                }
                // The split attention's second half, and a prompt's when its cache
                // was cut: a block for every query head of every token.
                let was_cut = f.sgt(f.load_i64(pieces), f.i64(1));
                f.if_(was_cut, |f| {
                    f.store(f.at_c(params, word_at(abi::INTS)), f.load_i64(pieces));
                });
                f.if_(f.or(split_attn, was_cut), |f| {
                    let join = f.load_ptr(cx.infer_global("jade.cu.fa_join", Slot::Ptr));
                    let merge = f.load_ptr(cx.infer_global("jade.cu.am", Slot::Ptr));
                    let second = f.b.build_select(was_cut, join, merge, "").expect("positioned");
                    let heads = f.mul(ne(f, 0, 2), ne(f, 0, 1));
                    f.store(f.at_c(params, word_at(abi::INTS + 7)), heads);
                    let one = f.i32(1);
                    checked(
                        f,
                        "cuLaunchKernel",
                        &[
                            second.into(),
                            f.trunc(heads, i32t).into(),
                            one.into(),
                            one.into(),
                            f.i32(kernels::SPLIT_THREADS).into(),
                            one.into(),
                            one.into(),
                            f.i32(0).into(),
                            stream.into(),
                            f.null().into(),
                            extra.into(),
                        ],
                        "the GPU would not run a kernel of the model's step: ",
                    );
                });
            });
            // Every page the step gave an expert is full now.
            if cx.cu_pages_experts() {
                f.if_(one, |f| {
                    let r = cx.cu_pool_filled(f, stream);
                    f.if_(f.ne(r, f.i32(0)), |f| {
                        let g = f.var(f.null());
                        cx.cu_call(f, "cuStreamEndCapture", &[stream.into(), g.into()]);
                        cx.cu_fail(f, "the experts' pages could not be marked full: ", r);
                    });
                });
            }
            // Each row's token, picked from its logits under its grammar
            // state, a block a row; then only the tokens come down.
            let word = |i: usize, v: IntValue<'ctx>| f.store(f.at_c(params, word_at(i)), v);
            let picks = f.load_i64(cx.infer_global("jade.cu.g.picks", Slot::Word(0)));
            word(0, cx.cu_dev(f, p.logits));
            word(1, states);
            word(2, f.load_i64(cx.infer_global("jade.cu.g.masks", Slot::Word(0))));
            word(3, f.load_i64(cx.infer_global("jade.cu.g.mask_of", Slot::Word(0))));
            word(4, picks);
            word(abi::tensor(0) + 5, f.i64(p.n_vocab * 4));
            word(abi::INTS, f.i64(p.n_vocab));
            word(abi::INTS + 1, f.i64(cx.pick_words()));
            word(abi::INTS + 2, f.i64(p.grammar.masks.len() as i64 / cx.pick_words()));
            word(abi::INTS + 7, outs);
            let one = f.i32(1);
            checked(
                f,
                "cuLaunchKernel",
                &[
                    f.load_ptr(cx.infer_global("jade.cu.pick", Slot::Ptr)).into(),
                    f.trunc(outs, i32t).into(),
                    one.into(),
                    one.into(),
                    f.i32(kernels::PICK_THREADS).into(),
                    one.into(),
                    one.into(),
                    f.i32(0).into(),
                    stream.into(),
                    f.null().into(),
                    extra.into(),
                ],
                "the GPU would not pick the step's tokens: ",
            );
            checked(
                f,
                "cuMemcpyDtoHAsync_v2",
                &[cx.cu_picks(f).into(), picks.into(), f.mul(outs, f.i64(4)).into(), stream.into()],
                "the step's tokens could not be copied from the GPU: ",
            );
            // A captured step becomes the graph every later one replays, and
            // runs now as that graph: capturing ran nothing.
            f.if_(f.ne(f.load_i64(capturing), f.i64(0)), |f| {
                let graph = f.var(f.null());
                f.store(capturing, f.i64(0));
                cx.cu_check(
                    f,
                    "cuStreamEndCapture",
                    &[stream.into(), graph.into()],
                    "the model's step could not be recorded: ",
                );
                let exec = f.var(f.null());
                let g = f.load_ptr(graph);
                cx.cu_check(
                    f,
                    "cuGraphInstantiateWithFlags",
                    &[exec.into(), g.into(), f.i64(0).into()],
                    "the recorded step could not be prepared to run: ",
                );
                let e = f.load_ptr(exec);
                f.store(graph_at, e);
                let recording = cx.infer_global("jade.cu.recording", Slot::Word(0));
                f.if_(f.ne(f.load_i64(recording), f.i64(0)), |f| {
                    cx.cu_check(
                        f,
                        "cuGraphUpload",
                        &[e.into(), stream.into()],
                        "the recorded step could not be sent to the GPU: ",
                    );
                    sync(f);
                    f.ret_void();
                });
                cx.cu_check(
                    f,
                    "cuGraphLaunch",
                    &[e.into(), stream.into()],
                    "the GPU would not run the model's step: ",
                );
            });
            // Waits for the step, the logits' copy last: a kernel that failed
            // fails it.
            sync(f);
            f.ret_void();
        })
    }
}
