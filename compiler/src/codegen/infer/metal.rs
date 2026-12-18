//! Everything that talks to Metal, Apple's GPU API: `setup` builds a device,
//! compiles `kernels.metal`, makes a pipeline per kernel and a buffer over each
//! region without copying it; `step` fills the step's inputs, walks the op
//! table and encodes one dispatch per op into one command buffer, then waits
//! for it.
//!
//! Metal is an Objective-C API, so every call is `objc_msgSend` with the
//! selector's own signature; on Apple Silicon a struct of more than 16 bytes,
//! such as `MTLSize`, goes by pointer. Apple publishes no instruction set for
//! its GPUs, so the kernels go into the program as Metal source, and Metal
//! compiles them for the GPU the first time the program runs a prompt.

use inkwell::types::{BasicMetadataTypeEnum, BasicType, BasicTypeEnum};
use inkwell::values::{BasicMetadataValueEnum, BasicValueEnum, FunctionValue, PointerValue};

use crate::codegen::libcache::shared::Slot;
use crate::codegen::{Cx, F};
use crate::infer::plan::{Addr, KERNELS, METAL_KERNELS, MUL_MM, MUL_MM_ID, OP_WORDS, threads};
use crate::mir::Ty;

/// The Metal kernels, compiled when the program first runs a prompt.
pub(super) const KERNELS_SOURCE: &str = include_str!("../../infer/kernels.metal");

/// The size of the record each kernel takes as buffer 5: five tensors of twelve
/// words, eight floats and eight ints.
const ARGS_BYTES: i64 = 5 * 96 + 32 + 64;

impl<'ctx> Cx<'ctx> {
    /// Purpose: This function returns a selector, registered once and kept.
    fn sel(&self, f: &F<'_, 'ctx>, name: &str) -> PointerValue<'ctx> {
        let g = self.infer_global(&format!("jade.infer.sel.{name}"), Slot::Ptr);
        let v = f.var(f.load_ptr(g));
        f.if_(f.is_null(f.load_ptr(v)), |f| {
            let s = f.call_ptr(self.objc_fn("sel_registerName"), &[self.cstr(name).into()]);
            f.store(g, s);
            f.store(v, s);
        });
        f.load_ptr(v)
    }

    /// Purpose: This function sends an Objective-C message.
    ///
    /// Inputs:
    /// - `f`: the function being written.
    /// - `ret`: the method's result type, or `None` for void.
    /// - `recv`: the receiver.
    /// - `sel`: the selector's name.
    /// - `args`: the arguments after the receiver and selector.
    ///
    /// Outputs: the result, if the method has one.
    fn send(
        &self,
        f: &F<'_, 'ctx>,
        ret: Option<BasicTypeEnum<'ctx>>,
        recv: PointerValue<'ctx>,
        sel: &str,
        args: &[BasicValueEnum<'ctx>],
    ) -> Option<BasicValueEnum<'ctx>> {
        let s = self.sel(f, sel);
        let mut ps: Vec<BasicMetadataTypeEnum> = vec![self.ptrt().into(), self.ptrt().into()];
        ps.extend(args.iter().map(|a| BasicMetadataTypeEnum::from(a.get_type())));
        let ty = match ret {
            Some(r) => r.fn_type(&ps, false),
            None => self.ctx.void_type().fn_type(&ps, false),
        };
        let mut av: Vec<BasicMetadataValueEnum> = vec![recv.into(), s.into()];
        av.extend(args.iter().map(|a| BasicMetadataValueEnum::from(*a)));
        let target = self.objc_fn("objc_msgSend").as_global_value().as_pointer_value();
        let cs = f.b.build_indirect_call(ty, target, &av, "").expect("positioned");
        match cs.try_as_basic_value() {
            inkwell::values::ValueKind::Basic(v) => Some(v),
            inkwell::values::ValueKind::Instruction(_) => None,
        }
    }

    /// Purpose: This function sends a message whose result is an object.
    fn send_ptr(
        &self,
        f: &F<'_, 'ctx>,
        recv: PointerValue<'ctx>,
        sel: &str,
        args: &[BasicValueEnum<'ctx>],
    ) -> PointerValue<'ctx> {
        self.send(f, Some(self.ptrt().into()), recv, sel, args)
            .expect("an object result")
            .into_pointer_value()
    }

    /// Purpose: This function makes an `NSString` from C text.
    fn nsstring(&self, f: &F<'_, 'ctx>, text: PointerValue<'ctx>) -> PointerValue<'ctx> {
        let class = f.call_ptr(self.objc_fn("objc_getClass"), &[self.cstr("NSString").into()]);
        self.send_ptr(f, class, "stringWithUTF8String:", &[text.into()])
    }

    /// Purpose: This function fails with a message and an `NSError`'s
    /// description.
    fn fail_ns(&self, f: &F<'_, 'ctx>, what: &str, err: PointerValue<'ctx>) {
        let text = f.var(self.cstr("no reason given"));
        f.if_(f.not(f.is_null(err)), |f| {
            let d = self.send_ptr(f, err, "localizedDescription", &[]);
            let c = self.send_ptr(f, d, "UTF8String", &[]);
            f.store(text, c);
        });
        let c = f.load_ptr(text);
        let n = f.call_int(self.libc("strlen"), &[c.into()]);
        let reason = f.call_ptr(self.str_from_fn(), &[c.into(), n.into()]);
        let msg = f.str_cat(&[self.lit(what), reason]);
        f.release(&Ty::Str, reason.into());
        f.fail_str(msg);
    }

    fn infer_obj(&self, name: &str) -> PointerValue<'ctx> {
        self.infer_global(&format!("jade.infer.{name}"), Slot::Ptr)
    }

    fn infer_pipelines(&self) -> PointerValue<'ctx> {
        self.infer_global("jade.infer.pipelines", Slot::Ptrs(METAL_KERNELS as u32))
    }

    /// Purpose: This function returns the body of `__infer.setup()`, called
    /// with the lock held inside an autorelease pool: the device, the queue,
    /// the kernels, and a buffer over each region.
    pub(super) fn infer_setup_fn(&self) -> FunctionValue<'ctx> {
        self.support("jade.infer.setup.body", None, &[], |f| {
            let cx = f.cx;
            let ptr = cx.ptrt();
            let i64t = cx.i64t();
            f.if_(f.ne(f.load_i64(cx.infer_ready()), f.i64(0)), |f| f.ret_void());
            let dev = f.call_ptr(cx.objc_fn("MTLCreateSystemDefaultDevice"), &[]);
            f.fail_if(f.is_null(dev), "this machine has no Metal device to run the model on");
            let queue = cx.send_ptr(f, dev, "newCommandQueue", &[]);
            let err = f.var(f.null());
            let src = cx.nsstring(f, cx.cstr(KERNELS_SOURCE));
            let lib = cx.send_ptr(
                f,
                dev,
                "newLibraryWithSource:options:error:",
                &[src.into(), f.null().into(), err.into()],
            );
            f.if_(f.is_null(lib), |f| {
                let e = f.load_ptr(err);
                cx.fail_ns(f, "the GPU kernels did not compile: ", e);
            });
            let pipes = cx.infer_pipelines();
            for (k, name) in KERNELS[..METAL_KERNELS].iter().enumerate() {
                let n = cx.nsstring(f, cx.cstr(name));
                let func = cx.send_ptr(f, lib, "newFunctionWithName:", &[n.into()]);
                f.fail_if(f.is_null(func), "a GPU kernel is missing from the compiled library");
                let p = cx.send_ptr(
                    f,
                    dev,
                    "newComputePipelineStateWithFunction:error:",
                    &[func.into(), err.into()],
                );
                f.if_(f.is_null(p), |f| {
                    let e = f.load_ptr(err);
                    cx.fail_ns(f, "a GPU kernel could not be prepared: ", e);
                });
                f.store(f.elem(ptr, pipes, f.i64(k as i64)), p);
            }
            let n = cx.plan().regions.len() as i64;
            f.for_range(f.i64(0), f.i64(n), |f, r, _| {
                let map = f.load_ptr(f.elem(ptr, cx.infer_regions("map"), r));
                f.fail_if(f.is_null(map), "a region of the model was not mapped before setup");
                let len = f.load_i64(f.elem(i64t, cx.infer_regions("maplen"), r));
                let buf = cx.send_ptr(
                    f,
                    dev,
                    "newBufferWithBytesNoCopy:length:options:deallocator:",
                    &[map.into(), len.into(), f.i64(0).into(), f.null().into()],
                );
                f.fail_if(f.is_null(buf), "Metal would not take the model's memory as a buffer");
                f.store(f.elem(ptr, cx.infer_regions("buf"), r), buf);
            });
            // The token pick: its pipeline, the grammars' masks with a row
            // after them that allows every token, which mask each state has,
            // and where the picked token lands, all in shared memory.
            let n = cx.nsstring(f, cx.cstr("k_pick"));
            let func = cx.send_ptr(f, lib, "newFunctionWithName:", &[n.into()]);
            f.fail_if(
                f.is_null(func),
                "the GPU kernel k_pick is missing from the compiled library",
            );
            let pick = cx.send_ptr(
                f,
                dev,
                "newComputePipelineStateWithFunction:error:",
                &[func.into(), err.into()],
            );
            f.if_(f.is_null(pick), |f| {
                let e = f.load_ptr(err);
                cx.fail_ns(f, "the GPU kernel k_pick could not be prepared: ", e);
            });
            f.store(cx.infer_obj("mtl_pick"), pick);
            let g = cx.plan().grammar.clone();
            let (masks, mask_of) = cx.grammar_masks();
            let mask_bytes = 4 * g.masks.len() as i64;
            let open_bytes = 4 * ((cx.plan().n_vocab + 31) / 32);
            let of_bytes = 4 * g.mask_of.len().max(1) as i64;
            let mut contents = Vec::new();
            for (global, bytes) in [
                ("mtl_masks", mask_bytes + open_bytes),
                ("mtl_mask_of", of_bytes),
                ("mtl_picks", 16),
            ] {
                let buf = cx.send_ptr(
                    f,
                    dev,
                    "newBufferWithLength:options:",
                    &[f.i64(bytes.max(16)).into(), f.i64(0).into()],
                );
                f.fail_if(f.is_null(buf), "Metal would not make a buffer for the token pick");
                f.store(cx.infer_obj(global), buf);
                contents.push(cx.send_ptr(f, buf, "contents", &[]));
            }
            if mask_bytes > 0 {
                f.b.build_memcpy(contents[0], 4, masks, 4, f.i64(mask_bytes)).expect("positioned");
            }
            let ones = f.at(contents[0], f.i64(mask_bytes));
            let ff = cx.i8t().const_int(0xFF, false);
            f.b.build_memset(ones, 4, ff, f.i64(open_bytes)).expect("positioned");
            f.b.build_memcpy(contents[1], 4, mask_of, 4, f.i64(of_bytes)).expect("positioned");
            f.store(cx.infer_obj("mtl_picks_at"), contents[2]);
            f.store(cx.infer_obj("device"), dev);
            f.store(cx.infer_obj("queue"), queue);
            f.store(cx.infer_ready(), f.i64(1));
            f.ret_void();
        })
    }

    /// Purpose: This function returns where the host writes the grammar state
    /// of the next step's row, an i64, -1 for none, which its `k_pick` reads.
    pub(super) fn mtl_state(&self) -> PointerValue<'ctx> {
        self.infer_global("jade.infer.mtl_state", Slot::Word(0))
    }

    /// Purpose: This function returns the address of a tensor on the host.
    pub(super) fn host_addr(&self, f: &F<'_, 'ctx>, a: Addr) -> PointerValue<'ctx> {
        let base = f.load_ptr(f.elem(self.ptrt(), self.infer_regions("base"), f.i64(a.region)));
        f.at(base, f.i64(a.offset))
    }

    /// Purpose: This function returns `jade.infer.page_copy(src, dst) -> int`
    /// on Apple's GPU: a page of the KV cache moves between unified memory and
    /// the swap file (codegen/infer/tiers.rs), every cache tensor's rows for
    /// its cells, on the CPU. Called with the lock held, between steps, so no
    /// command buffer is reading the cache.
    ///
    /// Outputs: 0, or -3 when the swap file could not take it.
    pub(super) fn host_page_copy_fn(&self) -> FunctionValue<'ctx> {
        let i64t = self.i64t();
        self.support("jade.infer.page_copy", Some(i64t.into()), &[i64t.into(), i64t.into()], |f| {
            let cx = f.cx;
            let plan = cx.plan().clone();
            let (src, dst) = (f.param_int(0), f.param_int(1));
            cx.record_touch(f, dst);
            let page = plan.page;
            let pool = plan.n_ctx / page;
            let total = cx.kv_page_bytes();
            let to_disk = f.sge(dst, f.i64(pool));
            let from_disk = f.sge(src, f.i64(pool));
            let mut prefix = 0i64;
            for t in &plan.cache {
                let bytes = t.row * page;
                let base = cx.host_addr(f, t.at);
                let cell = |f: &F<'_, 'ctx>, e: inkwell::values::IntValue<'ctx>| {
                    f.at(base, f.mul(e, f.i64(bytes)))
                };
                let file = |f: &F<'_, 'ctx>, e: inkwell::values::IntValue<'ctx>| {
                    f.add(f.mul(f.sub(e, f.i64(pool)), f.i64(total)), f.i64(prefix))
                };
                f.if_else(
                    to_disk,
                    |f| {
                        let ok = cx.kv_swap_io(f, true, cell(f, src), f.i64(bytes), file(f, dst));
                        f.if_(f.not(ok), |f| f.ret(f.i64(-3)));
                    },
                    |f| {
                        f.if_else(
                            from_disk,
                            |f| {
                                let ok = cx.kv_swap_io(
                                    f,
                                    false,
                                    cell(f, dst),
                                    f.i64(bytes),
                                    file(f, src),
                                );
                                f.if_(f.not(ok), |f| f.ret(f.i64(-3)));
                            },
                            |f| {
                                f.b.build_memcpy(cell(f, dst), 1, cell(f, src), 1, f.i64(bytes))
                                    .expect("positioned");
                            },
                        );
                    },
                );
                prefix += bytes;
            }
            f.ret(f.i64(0));
        })
    }

    /// Purpose: This function returns `jade.infer.cells_copy(src, dst, n)` on
    /// Apple's GPU: `n` cells, every cache tensor's rows, copy from physical
    /// cell `src` to `dst`, for `kv.slide` on pages, on the CPU. Called with
    /// the lock held, between steps.
    pub(super) fn host_cells_copy_fn(&self) -> FunctionValue<'ctx> {
        let i64t = self.i64t();
        let params = [i64t.into(), i64t.into(), i64t.into()];
        self.support("jade.infer.cells_copy", None, &params, |f| {
            let cx = f.cx;
            let (src, dst, n) = (f.param_int(0), f.param_int(1), f.param_int(2));
            for t in &cx.plan().cache.clone() {
                let base = cx.host_addr(f, t.at);
                let to = f.at(base, f.mul(dst, f.i64(t.row)));
                let from = f.at(base, f.mul(src, f.i64(t.row)));
                f.b.build_memcpy(to, 1, from, 1, f.mul(n, f.i64(t.row))).expect("positioned");
            }
            f.ret_void();
        })
    }

    /// Purpose: This function returns `jade.infer.rope(cell, n, delta)` on
    /// Apple's GPU, for `kv.slide` on pages (codegen/infer/slide.rs): the keys
    /// of cells `cell` to `cell + n` of every layer turn by `delta` positions,
    /// as `k_rope` would turn them, pair by pair, on the CPU, since the cache
    /// is unified memory both read. Called with the lock held, between steps,
    /// so no command buffer is reading the cache.
    pub(super) fn host_rope_fn(&self) -> FunctionValue<'ctx> {
        let i64t = self.i64t();
        let params = [i64t.into(), i64t.into(), i64t.into()];
        self.support("jade.infer.rope", None, &params, |f| {
            let cx = f.cx;
            let sh = cx.plan().shift.clone().expect("a model whose cache can shift");
            let (keep, moved, delta) = (f.param_int(0), f.param_int(1), f.param_int(2));
            // Each pair's angle: delta positions, at the pair's frequency,
            // base^(-2 pair / n_dims), scaled as the rope scales it.
            let base = f32::from_bits((sh.floats[0] & 0xffff_ffff) as u32) as f64;
            let scale = f32::from_bits(((sh.floats[0] >> 32) & 0xffff_ffff) as u32) as f64;
            let pairs = sh.n_dims / 2;
            let f32t = cx.f32t();
            let f64t = cx.f64t();
            let un = |name: &str| cx.ext(name, f64t.fn_type(&[f64t.into()], false));
            let (cos, sin) = (un("cos"), un("sin"));
            let cs = f.alloca(f32t.array_type((pairs * 2).max(1) as u32));
            let back = f.fmul(f.itof(delta), f.f64(scale));
            for p in 0..pairs {
                let freq = base.powf(-2.0 * p as f64 / sh.n_dims as f64);
                let th = f.fmul(back, f.f64(freq));
                for (k, fun) in [(0, cos), (1, sin)] {
                    let v = f.b.build_call(fun, &[th.into()], "").expect("positioned");
                    let v = match v.try_as_basic_value() {
                        inkwell::values::ValueKind::Basic(v) => v.into_float_value(),
                        inkwell::values::ValueKind::Instruction(_) => unreachable!("a double"),
                    };
                    let v = f.b.build_float_trunc(v, f32t, "").expect("positioned");
                    f.b.build_store(f.at_c(cs, (p * 8 + k * 4) as i64), v).expect("positioned");
                }
            }
            let h16 = cx.ctx.f16_type();
            let i16t = cx.ctx.i16_type();
            for l in &sh.layers {
                let ty = l.k_type;
                let elt = if ty == 0 { 4 } else { 2 };
                let load = |f: &F<'_, 'ctx>,
                            at: PointerValue<'ctx>|
                 -> inkwell::values::FloatValue<'ctx> {
                    match ty {
                        0 => f.b.build_load(f32t, at, "").expect("positioned").into_float_value(),
                        1 => {
                            let h =
                                f.b.build_load(h16, at, "").expect("positioned").into_float_value();
                            f.b.build_float_ext(h, f32t, "").expect("positioned")
                        }
                        _ => {
                            let b =
                                f.b.build_load(i16t, at, "").expect("positioned").into_int_value();
                            let w = f.b.build_int_z_extend(b, cx.i32t(), "").expect("positioned");
                            let w =
                                f.b.build_left_shift(w, cx.i32t().const_int(16, false), "")
                                    .expect("positioned");
                            f.b.build_bit_cast(w, f32t, "").expect("positioned").into_float_value()
                        }
                    }
                };
                let store = |f: &F<'_, 'ctx>,
                             at: PointerValue<'ctx>,
                             v: inkwell::values::FloatValue<'ctx>| {
                    match ty {
                        0 => {
                            f.b.build_store(at, v).expect("positioned");
                        }
                        1 => {
                            let h = f.b.build_float_trunc(v, h16, "").expect("positioned");
                            f.b.build_store(at, h).expect("positioned");
                        }
                        _ => {
                            let w =
                                f.b.build_bit_cast(v, cx.i32t(), "")
                                    .expect("positioned")
                                    .into_int_value();
                            let w =
                                f.b.build_right_shift(w, cx.i32t().const_int(16, false), false, "")
                                    .expect("positioned");
                            let b = f.b.build_int_truncate(w, i16t, "").expect("positioned");
                            f.b.build_store(at, b).expect("positioned");
                        }
                    }
                };
                let k = cx.host_addr(f, l.k);
                f.for_range(keep, f.add(keep, moved), |f, c, _| {
                    let row = f.at(k, f.mul(c, f.i64(l.k_row)));
                    f.for_range(f.i64(0), f.i64(sh.n_head_kv), |f, h, _| {
                        let head = f.at(row, f.mul(h, f.i64(sh.head_dim * elt)));
                        f.for_range(f.i64(0), f.i64(pairs), |f, p, _| {
                            let (i0, i1) = if sh.mode == 2 {
                                (p, f.add(p, f.i64(pairs)))
                            } else {
                                (f.mul(p, f.i64(2)), f.add(f.mul(p, f.i64(2)), f.i64(1)))
                            };
                            let a0 = f.at(head, f.mul(i0, f.i64(elt)));
                            let a1 = f.at(head, f.mul(i1, f.i64(elt)));
                            let (x0, x1) = (load(f, a0), load(f, a1));
                            let c_at = f.at(cs, f.mul(p, f.i64(8)));
                            let co =
                                f.b.build_load(f32t, c_at, "")
                                    .expect("positioned")
                                    .into_float_value();
                            let si =
                                f.b.build_load(f32t, f.at_c(c_at, 4), "")
                                    .expect("positioned")
                                    .into_float_value();
                            store(f, a0, f.fsub(f.fmul(x0, co), f.fmul(x1, si)));
                            store(f, a1, f.fadd(f.fmul(x0, si), f.fmul(x1, co)));
                        });
                    });
                });
            }
            f.ret_void();
        })
    }

    /// Purpose: This function returns `jade.infer.step(tokens, n, pos)`: run
    /// one forward step over `n` tokens, whose ids are `tokens`, an array of
    /// ints, at positions `pos` onward.
    pub(super) fn infer_step_fn(&self) -> FunctionValue<'ctx> {
        let (ptr, i64t) = (self.ptrt(), self.i64t());
        self.support("jade.infer.step", None, &[ptr.into(), i64t.into(), i64t.into()], |f| {
            let cx = f.cx;
            let p = cx.plan().clone();
            let (tokens, n, pos) = (f.param_ptr(0), f.param_int(1), f.param_int(2));
            let hi = cx.infer_fill_inputs(f, tokens, n, pos);
            // The step's sequence's page table, an i32 per page, which
            // `setBytes` copies into each attention op as it is encoded.
            let pages = p.n_ctx / p.page;
            // At most 4 KB, as `setBytes` takes: the plan keeps to 1024 pages.
            let table_bytes = (pages * 4).max(4);
            let shift = p.page.trailing_zeros() as i64;
            let page_table =
                cx.infer_global("jade.infer.mtl_pages", Slot::Words(pages.max(1) as u32));
            let slot = f.load_i64(cx.kv_slot());
            f.for_range(f.i64(0), f.i64(pages), |f, i, _| {
                let pg = cx.kv_page(f, slot, i);
                f.store(f.elem(cx.i32t(), page_table, i), f.trunc(pg, cx.i32t()));
            });

            // One command buffer: every op, in order.
            let queue = f.load_ptr(cx.infer_obj("queue"));
            let cb = cx.send_ptr(f, queue, "commandBuffer", &[]);
            let enc = cx.send_ptr(f, cb, "computeCommandEncoder", &[]);
            let args = f.alloca(cx.i8t().array_type(ARGS_BYTES as u32));
            let groups = f.alloca(i64t.array_type(3));
            let width = f.alloca(i64t.array_type(3));
            f.store(width, f.i64(64));
            f.store(f.at_c(width, 8), f.i64(1));
            f.store(f.at_c(width, 16), f.i64(1));
            let table = cx.op_table();
            let pipes = cx.infer_pipelines();
            let bufs = cx.infer_regions("buf");
            let deltas = cx.infer_regions("delta");
            f.for_range(f.i64(0), f.i64(p.ops.len() as i64), |f, op, _| {
                let rec = f.elem(i64t, table, f.mul(op, f.i64(OP_WORDS as i64)));
                let word = |f: &F<'_, 'ctx>, i: i64| f.load_i64(f.elem(i64t, rec, f.i64(i)));
                // Each tensor's shape, with the real token count where the plan
                // has the step's, and one row of logits where it has its outputs:
                // Apple runs no batch steps (design/dovata-batching.md).
                for slot in 0..5i64 {
                    let b = 1 + slot * 12;
                    let axis = word(f, b + 11);
                    for d in 0..4i64 {
                        let ne = word(f, b + 2 + d);
                        let ne = f.select_int(f.eq(axis, f.i64(d)), n, ne);
                        let ne = f.select_int(f.eq(axis, f.i64(d + 4)), f.i64(1), ne);
                        f.store(f.at_c(args, slot * 96 + d * 8), ne);
                        f.store(f.at_c(args, slot * 96 + 32 + d * 8), word(f, b + 6 + d));
                    }
                    f.store(f.at_c(args, slot * 96 + 64), word(f, b + 10));
                }
                for k in 0..4i64 {
                    f.store(f.at_c(args, 480 + k * 8), word(f, 61 + k));
                }
                for k in 0..8i64 {
                    f.store(f.at_c(args, 512 + k * 8), word(f, 65 + k));
                }
                // The cache cells that hold tokens once this step writes its own.
                f.store(f.at_c(args, 512 + 6 * 8), hi);
                let ne = |f: &F<'_, 'ctx>, slot: i64, d: i64| {
                    f.load_i64(f.at_c(args, slot * 96 + d * 8))
                };
                let all = |f: &F<'_, 'ctx>, slot: i64| {
                    let a = f.mul(ne(f, slot, 0), ne(f, slot, 1));
                    f.mul(a, f.mul(ne(f, slot, 2), ne(f, slot, 3)))
                };
                let rule = word(f, 73);
                let count = f.var(all(f, 4));
                f.if_(f.eq(rule, f.i64(threads::DST_ROWS)), |f| {
                    f.store(count, f.mul(ne(f, 4, 1), f.mul(ne(f, 4, 2), ne(f, 4, 3))));
                });
                f.if_(f.eq(rule, f.i64(threads::SRC1)), |f| f.store(count, all(f, 1)));
                f.if_(f.eq(rule, f.i64(threads::ATTENTION)), |f| {
                    f.store(count, f.mul(ne(f, 0, 1), ne(f, 0, 2)));
                });
                // A mul_mat over more than one token runs as tiles.
                let tiled = f.and(f.eq(rule, f.i64(threads::MAT)), f.sgt(ne(f, 4, 1), f.i64(1)));
                f.if_(tiled, |f| {
                    let tile = f.i64(threads::TILE);
                    let rows = f.sdiv(f.add(ne(f, 4, 0), f.i64(threads::TILE - 1)), tile);
                    let cols = f.sdiv(f.add(ne(f, 4, 1), f.i64(threads::TILE - 1)), tile);
                    f.store(count, f.mul(f.mul(rows, cols), f.mul(ne(f, 4, 2), ne(f, 4, 3))));
                });
                // A mul_mat_id over more than one token runs as one tile of rows
                // per expert.
                let tiled_id =
                    f.and(f.eq(rule, f.i64(threads::MAT_ID)), f.sgt(ne(f, 4, 2), f.i64(1)));
                f.if_(tiled_id, |f| {
                    let tile = f.i64(threads::TILE);
                    let rows = f.sdiv(f.add(ne(f, 4, 0), f.i64(threads::TILE - 1)), tile);
                    f.store(count, f.mul(rows, ne(f, 0, 2)));
                });
                let count = f.load_i64(count);
                f.store(f.at_c(args, 512 + 7 * 8), count);
                let kernel = f.select_int(
                    tiled,
                    f.i64(MUL_MM),
                    f.select_int(tiled_id, f.i64(MUL_MM_ID), word(f, 0)),
                );
                let tiled = f.or(tiled, tiled_id);
                let per_item = f.select_int(tiled, f.i64(threads::TILE_THREADS), word(f, 74));
                let threads = f.mul(count, per_item);

                let pipe = f.load_ptr(f.elem(cx.ptrt(), pipes, kernel));
                cx.send(f, None, enc, "setComputePipelineState:", &[pipe.into()]);
                for slot in 0..5i64 {
                    let b = 1 + slot * 12;
                    let region = word(f, b);
                    f.if_(f.sge(region, f.i64(0)), |f| {
                        let buf = f.load_ptr(f.elem(cx.ptrt(), bufs, region));
                        let delta = f.load_i64(f.elem(i64t, deltas, region));
                        let offset = f.add(delta, word(f, b + 1));
                        cx.send(
                            f,
                            None,
                            enc,
                            "setBuffer:offset:atIndex:",
                            &[buf.into(), offset.into(), f.i64(slot).into()],
                        );
                    });
                }
                // Attention reads the step's sequence through its page table,
                // buffer 6: `i[3]` says it is there, `i[4]` is the log2 of a
                // page's cells.
                let attends = f.eq(rule, f.i64(threads::ATTENTION));
                f.if_(attends, |f| {
                    f.store(f.at_c(args, 512 + 3 * 8), f.i64(1));
                    f.store(f.at_c(args, 512 + 4 * 8), f.i64(shift));
                    cx.send(
                        f,
                        None,
                        enc,
                        "setBytes:length:atIndex:",
                        &[page_table.into(), f.i64(table_bytes).into(), f.i64(6).into()],
                    );
                });
                cx.send(
                    f,
                    None,
                    enc,
                    "setBytes:length:atIndex:",
                    &[args.into(), f.i64(ARGS_BYTES).into(), f.i64(5).into()],
                );
                f.if_(f.sgt(threads, f.i64(0)), |f| {
                    f.store(groups, f.sdiv(f.add(threads, f.i64(63)), f.i64(64)));
                    f.store(f.at_c(groups, 8), f.i64(1));
                    f.store(f.at_c(groups, 16), f.i64(1));
                    // MTLSize is 24 bytes, so Apple Silicon passes it by pointer.
                    cx.send(
                        f,
                        None,
                        enc,
                        "dispatchThreadgroups:threadsPerThreadgroup:",
                        &[groups.into(), width.into()],
                    );
                });
            });
            // Last, the token pick over the step's one row of logits, under
            // the state the caller wrote in `jade.infer.mtl_state`.
            let pick = f.load_ptr(cx.infer_obj("mtl_pick"));
            cx.send(f, None, enc, "setComputePipelineState:", &[pick.into()]);
            let region = f.i64(p.logits.region);
            let buf = f.load_ptr(f.elem(cx.ptrt(), bufs, region));
            let offset = f.add(f.load_i64(f.elem(i64t, deltas, region)), f.i64(p.logits.offset));
            let bound = [
                (buf, offset, 0),
                (f.load_ptr(cx.infer_obj("mtl_masks")), f.i64(0), 2),
                (f.load_ptr(cx.infer_obj("mtl_mask_of")), f.i64(0), 3),
                (f.load_ptr(cx.infer_obj("mtl_picks")), f.i64(0), 4),
            ];
            for (buf, offset, at) in bound {
                cx.send(
                    f,
                    None,
                    enc,
                    "setBuffer:offset:atIndex:",
                    &[buf.into(), offset.into(), f.i64(at).into()],
                );
            }
            let words = (p.n_vocab + 31) / 32;
            let state = f.load_i64(cx.mtl_state());
            f.store(f.at_c(args, 32 + 8), f.i64(p.n_vocab * 4));
            f.store(f.at_c(args, 512), f.i64(p.n_vocab));
            f.store(f.at_c(args, 512 + 8), f.i64(words));
            f.store(f.at_c(args, 512 + 2 * 8), f.i64(p.grammar.masks.len() as i64 / words));
            f.store(f.at_c(args, 512 + 3 * 8), state);
            f.store(f.at_c(args, 512 + 7 * 8), f.i64(1));
            cx.send(
                f,
                None,
                enc,
                "setBytes:length:atIndex:",
                &[args.into(), f.i64(ARGS_BYTES).into(), f.i64(5).into()],
            );
            f.store(groups, f.i64(1));
            f.store(f.at_c(groups, 8), f.i64(1));
            f.store(f.at_c(groups, 16), f.i64(1));
            cx.send(
                f,
                None,
                enc,
                "dispatchThreadgroups:threadsPerThreadgroup:",
                &[groups.into(), width.into()],
            );
            cx.send(f, None, enc, "endEncoding", &[]);
            cx.send(f, None, cb, "commit", &[]);
            cx.send(f, None, cb, "waitUntilCompleted", &[]);
            let status = cx
                .send(f, Some(i64t.into()), cb, "status", &[])
                .expect("a status")
                .into_int_value();
            // MTLCommandBufferStatusCompleted.
            f.if_(f.ne(status, f.i64(4)), |f| {
                let e = cx.send_ptr(f, cb, "error", &[]);
                cx.fail_ns(f, "the GPU could not run the model's step: ", e);
            });
            f.ret_void();
        })
    }
}
