//! The backend half of inference: what `src/infer/prelude.jde` asks of
//! `__infer`, written into the program from the model's plan.
//!
//! Four files and a directory, one job each:
//!
//! - *`tables.rs`*: the tokenizer's pieces, merges and added tokens, as string
//!   constants, and the Unicode classes its splitter asks about.
//! - *`map.rs`*: `map` opens each region of the model's memory by the name
//!   dovata's record gave at build time and maps it.
//! - *`metal.rs`*: on Apple's GPU, `setup` builds a Metal device, compiles
//!   `kernels.metal` and makes a pipeline per kernel; `step` runs one forward
//!   step as one command buffer.
//! - *`nvidia/`*: on an NVIDIA GPU, `map` opens the VRAM dovata holds by IPC
//!   handle under a lease, `setup` loads the kernels, PTX that LLVM's NVPTX
//!   backend wrote, and `step` launches them through CUDA's driver API.
//! - *`scripted.rs`*: the scripted model tests build with, whose step picks
//!   a reply from a replies file instead of running kernels.
//! - *`next.rs`*: `next` gives one token of a reply per call. The prelude
//!   calls it until a stop token or the limit, so a pipe can hand each piece
//!   on as it comes.
//!
//! This file answers each `__infer` operation, picks the GPU's functions from
//! the plan, and holds what the rest share: the input filling and the op
//! table among them.
//!
//! One lock covers the model's memory and the GPU, so two tasks dereferencing
//! prompts take turns: the KV cache holds one conversation at a time. Every
//! entry point takes the lock, calls an inner function that may raise, and
//! gives the lock back. The lock is not held between tokens, since a pipe runs
//! the program's own code there; a conversation whose tokens another prompt
//! displaced reads them back in at its next token.
//!
//! Apple Silicon Macs and NVIDIA GPUs on x86-64 Linux only, for now;
//! `build::model_plan` refuses a program that runs a model anywhere else
//! before this directory is reached.

mod instance;
mod map;
mod metal;
mod next;
mod nvidia;
mod scripted;
mod tables;

use inkwell::module::Linkage;
use inkwell::types::{BasicTypeEnum, FunctionType};
use inkwell::values::{BasicValueEnum, FunctionValue, IntValue, PointerValue};

use super::{Cx, F};
use crate::codegen::libcache::shared::{Slot, State};
use crate::infer::plan::{Addr, Gpu, InferPlan};
use crate::mir::{InferFn, Ty};

/// Purpose: This function gives the kernels a program carries for a GPU, as
/// text: the PTX for NVIDIA, the Metal source for Apple.
pub(super) fn kernels_text(gpu: Gpu) -> Result<String, String> {
    match gpu {
        Gpu::Nvidia => nvidia::kernels::ptx(),
        Gpu::Apple => Ok(metal::KERNELS_SOURCE.to_string()),
        Gpu::Scripted => Err("the scripted model runs no GPU kernels".to_string()),
    }
}

/// How many tokens a reply runs to unless `set_max_tokens` says otherwise.
const DEFAULT_MAX_TOKENS: i64 = 256;

/// The most slides one handler can ask for before the prelude applies them.
const KV_SLIDES: i64 = 32;

impl<'ctx> Cx<'ctx> {
    /// Purpose: This function performs one of the prelude's operations on a
    /// model: the program's own for `None`, or the one `promptkit.model`
    /// named, each with a runtime of its own (`Cx::scoped`).
    ///
    /// Inputs:
    /// - `f`: the function being written.
    /// - `m`: the operation.
    /// - `model`: the model's name.
    /// - `args`: its operands.
    ///
    /// Outputs: its value and type.
    pub fn infer_op_on(
        &self,
        f: &F<'_, 'ctx>,
        m: InferFn,
        model: Option<&str>,
        args: &[BasicValueEnum<'ctx>],
    ) -> (BasicValueEnum<'ctx>, Ty) {
        let i = match model {
            None | Some("*") => 0,
            Some(name) if self.infer.as_ref().is_some_and(|p| p.model == name) => 0,
            Some(name) => match self.more.iter().position(|p| p.model == name) {
                Some(k) => k + 1,
                None if self.infer.is_none() => 0,
                None => {
                    f.raise(&format!(
                        "internal compiler error: the program runs model {name} without its plan"
                    ));
                    0
                }
            },
        };
        let before = self.model.replace(i);
        let out = self.infer_op(f, m, args);
        self.model.set(before);
        out
    }

    /// Purpose: This function performs one of the prelude's operations.
    ///
    /// Inputs:
    /// - `f`: the function being written.
    /// - `m`: the operation.
    /// - `args`: its operands.
    ///
    /// Outputs: its value and type.
    pub fn infer_op(
        &self,
        f: &F<'_, 'ctx>,
        m: InferFn,
        args: &[BasicValueEnum<'ctx>],
    ) -> (BasicValueEnum<'ctx>, Ty) {
        // The model's plan is the program's.
        self.mark_program_dependent();
        let t = match m {
            InferFn::Data | InferFn::Taint | InferFn::Text => Ty::Str,
            InferFn::Config | InferFn::CharClass | InferFn::MaxTokens | InferFn::SetMaxTokens => {
                Ty::Int
            }
            InferFn::Ready => Ty::Bool,
            InferFn::Map | InferFn::Setup => Ty::Nil,
            InferFn::Next | InferFn::Conversation | InferFn::Kv => Ty::Int,
        };
        // The reply's length is the one setting a program without a model has.
        let limit = self.infer_global("jade.infer.max_tokens", Slot::Word(0));
        match m {
            InferFn::MaxTokens => {
                let v = f.load_i64(limit);
                return (f.select_int(f.eq(v, f.i64(0)), f.i64(DEFAULT_MAX_TOKENS), v).into(), t);
            }
            InferFn::SetMaxTokens => {
                let n = args[0].into_int_value();
                let n = f.select_int(f.slt(n, f.i64(1)), f.i64(1), n);
                f.store(limit, n);
                return (n.into(), t);
            }
            _ => {}
        }
        // `build::compile` reads the plan before any program that runs a model is
        // built, so this is a compiler bug, said as an error rather than a crash.
        if self.infer.is_none() {
            f.raise(
                "internal compiler error: a program that runs a model was built without its plan",
            );
            return (crate::codegen::memory::layout::zero(self.llty(&t)), t);
        }
        let v = match m {
            InferFn::Data => f.callv(self.infer_data_fn(), args),
            InferFn::Config => {
                let (split, n_ctx) = (self.plan().split, self.plan().n_ctx);
                let k = args[0].into_int_value();
                let v = f.select_int(f.eq(k, f.i64(1)), f.i64(n_ctx), f.i64(0));
                f.select_int(f.eq(k, f.i64(0)), f.i64(split), v).into()
            }
            InferFn::CharClass => f.callv(self.infer_char_class_fn(), args),
            InferFn::Taint => f.callv(self.infer_taint_fn(), args),
            InferFn::Text => {
                f.retain(&Ty::Str, args[0]);
                args[0]
            }
            InferFn::Ready => f.callv(
                self.infer_locked_fn("ready", Some(self.i1t().into()), &[], |f, _| {
                    let r = f.load_i64(f.cx.infer_ready());
                    f.ret(f.ne(r, f.i64(0)));
                }),
                args,
            ),
            InferFn::Map => {
                let fun = self.infer_locked_fn("map", None, &[], |f, _| {
                    let body = match f.cx.plan().gpu {
                        Gpu::Apple => Some(f.cx.infer_map_fn()),
                        Gpu::Nvidia => Some(f.cx.cu_map_fn()),
                        // Its memory is the program's own.
                        Gpu::Scripted => None,
                    };
                    if let Some(body) = body {
                        f.call(body, &[]);
                    }
                    f.ret_void();
                });
                f.call(fun, &[]);
                f.i8(0).into()
            }
            InferFn::Setup => {
                let fun = self.infer_locked_fn("setup", None, &[], |f, _| {
                    match f.cx.plan().gpu {
                        Gpu::Apple => {
                            let pool = f.call_ptr(f.cx.objc_fn("objc_autoreleasePoolPush"), &[]);
                            f.call(f.cx.infer_setup_fn(), &[]);
                            f.call(f.cx.objc_fn("objc_autoreleasePoolPop"), &[pool.into()]);
                        }
                        Gpu::Nvidia => {
                            f.call(f.cx.cu_setup_fn(), &[]);
                        }
                        Gpu::Scripted => f.store(f.cx.infer_ready(), f.i64(1)),
                    }
                    f.ret_void();
                });
                f.call(fun, args);
                f.i8(0).into()
            }
            InferFn::MaxTokens | InferFn::SetMaxTokens => unreachable!("answered above"),
            InferFn::Next => {
                let (ptr, i64t) = (self.ptrt().into(), self.i64t().into());
                let fun = self.infer_locked_fn("next", Some(i64t), &[ptr, i64t, i64t], |f, ps| {
                    // A turn on the model's instance, which other programs may share.
                    f.cx.infer_turn_begin(f);
                    let r = f.call_int(f.cx.infer_next_fn(), ps);
                    f.cx.infer_turn_end(f);
                    f.ret(r);
                });
                f.callv(fun, args)
            }
            InferFn::Kv => {
                let i64t = self.i64t().into();
                // The operations, each a turn on the model's instance, which other
                // programs may share.
                let inner =
                    self.support("jade.infer.kv.ops", Some(i64t), &[i64t, i64t, i64t], |f| {
                        let ps: Vec<inkwell::values::BasicValueEnum> =
                            (0..3).map(|i| f.param_int(i).into()).collect();
                        let (op, a, b) = (
                            ps[0].into_int_value(),
                            ps[1].into_int_value(),
                            ps[2].into_int_value(),
                        );
                        let owner = f.cx.infer_global("jade.infer.kv_owner", Slot::Word(0));
                        let held = f.cx.infer_global("jade.infer.kv_len", Slot::Word(0));
                        let n_ctx = f.cx.plan().n_ctx;
                        let kv_ids =
                            f.cx.infer_global("jade.infer.kv_ids", Slot::Words(n_ctx as u32));
                        let pure = f.cx.infer_global("jade.infer.kv_pure", Slot::Word(0));
                        let pinned = f.cx.infer_global("jade.infer.kv_pinned", Slot::Word(0));
                        // The slides handlers asked for and the prelude has not applied
                        // yet, keep then drop, kept here rather than in a Jade global so
                        // a reply, which async functions call, writes no global.
                        let count = f.cx.infer_global("jade.infer.slides.n", Slot::Word(0));
                        let words = f
                            .cx
                            .infer_global("jade.infer.slides", Slot::Words(KV_SLIDES as u32 * 2));
                        let n = f.load_i64(count);
                        f.if_(f.eq(op, f.i64(3)), |f| {
                            f.if_(f.sge(n, f.i64(KV_SLIDES * 2)), |f| {
                                f.fail(&format!(
                                    "a handler asked for more than {KV_SLIDES} slides at once"
                                ));
                            });
                            f.store(f.elem(f.cx.i64t(), words, n), a);
                            f.store(f.elem(f.cx.i64t(), words, f.add(n, f.i64(1))), b);
                            f.store(count, f.add(n, f.i64(2)));
                            f.ret(b);
                        });
                        f.if_(f.eq(op, f.i64(4)), |f| f.ret(n));
                        f.if_(f.eq(op, f.i64(5)), |f| {
                            let ok = f.and(f.sge(a, f.i64(0)), f.slt(a, n));
                            f.ret(f.select_int(
                                ok,
                                f.load_i64(f.elem(
                                    f.cx.i64t(),
                                    words,
                                    f.select_int(ok, a, f.i64(0)),
                                )),
                                f.i64(0),
                            ));
                        });
                        f.if_(f.eq(op, f.i64(6)), |f| {
                            f.store(count, f.i64(0));
                            f.ret(f.i64(0));
                        });
                        // Slide the cache in place: 1 when it moved, 0 when it could
                        // not, and the prelude reads the rest again instead.
                        f.if_(f.eq(op, f.i64(7)), |f| {
                            let can = f.cx.plan().shift.is_some();
                            let kept = f.load_i64(held);
                            let fits = f.and(
                                f.ne(f.load_i64(owner), f.i64(0)),
                                f.and(
                                    f.sge(a, f.i64(0)),
                                    f.and(f.sgt(b, f.i64(0)), f.sge(kept, f.add(a, b))),
                                ),
                            );
                            if can {
                                f.if_(fits, |f| {
                                    let shift = match f.cx.plan().gpu {
                                        Gpu::Nvidia => f.cx.cu_shift_fn(),
                                        Gpu::Apple => f.cx.host_shift_fn(),
                                        Gpu::Scripted => unreachable!("its plan has no shift"),
                                    };
                                    f.call(shift, &[a.into(), b.into(), kept.into()]);
                                    // The ids move with their cells, which are no longer
                                    // pure past the kept ones.
                                    f.for_range(a, f.sub(kept, b), |f, i, _| {
                                        let src = f.elem(f.cx.i64t(), kv_ids, f.add(i, b));
                                        f.store(f.elem(f.cx.i64t(), kv_ids, i), f.load_i64(src));
                                    });
                                    let p = f.load_i64(pure);
                                    f.store(pure, f.select_int(f.slt(p, a), p, a));
                                    let pin = f.load_i64(pinned);
                                    f.store(pinned, f.select_int(f.slt(pin, a), pin, a));
                                    f.store(held, f.sub(kept, b));
                                    f.ret(f.i64(1));
                                });
                            }
                            let _ = fits;
                            f.ret(f.i64(0));
                        });
                        // The pinned prefix, while the cache still holds it whole.
                        let pin_now = |f: &crate::codegen::F<'_, 'ctx>| {
                            let whole = f.and(
                                f.ne(f.load_i64(owner), f.i64(0)),
                                f.sge(f.load_i64(pure), f.load_i64(pinned)),
                            );
                            f.select_int(whole, f.load_i64(pinned), f.i64(0))
                        };
                        // Emptying it keeps only the pinned prefix, marked as held by
                        // no conversation, so the next step reads its prompt from
                        // there, or from the start when nothing is pinned.
                        f.if_(f.eq(op, f.i64(2)), |f| {
                            let keep = pin_now(f);
                            f.store(pinned, keep);
                            f.store(pure, keep);
                            f.store(held, keep);
                            f.store(
                                owner,
                                f.select_int(f.sgt(keep, f.i64(0)), f.i64(-1), f.i64(0)),
                            );
                        });
                        // Pin the first `a` cells, which the prelude has just filled
                        // with the compiler's prefix; 8 gives what is pinned, 9 what
                        // is pinned and still held.
                        f.if_(f.eq(op, f.i64(8)), |f| {
                            let ok = f.and(
                                f.ne(f.load_i64(owner), f.i64(0)),
                                f.and(f.sge(f.load_i64(held), a), f.sge(f.load_i64(pure), a)),
                            );
                            f.if_(ok, |f| f.store(pinned, a));
                            f.ret(f.load_i64(pinned));
                        });
                        f.if_(f.eq(op, f.i64(9)), |f| f.ret(pin_now(f)));
                        // A mixture of experts' pick counts, for dovata::experts:
                        // 10 the layers counted and 11 each one's experts, 0 for a
                        // dense model or Apple's GPU, which counts none; 12 reads
                        // the counts from the GPU into the host's copy, giving
                        // whether it did; 13 gives count `a` of that copy.
                        let (layers, experts) = match f.cx.plan().gpu {
                            Gpu::Nvidia => f.cx.plan().expert_picks,
                            Gpu::Apple | Gpu::Scripted => (0, 0),
                        };
                        let n = layers * experts;
                        let copy =
                            f.cx.infer_global("jade.infer.picks", Slot::Words((n / 2 + 1) as u32));
                        f.if_(f.eq(op, f.i64(10)), |f| f.ret(f.i64(layers)));
                        f.if_(f.eq(op, f.i64(11)), |f| f.ret(f.i64(experts)));
                        f.if_(f.eq(op, f.i64(12)), |f| {
                            if n > 0 {
                                let done = f.cx.cu_read_picks(f, copy);
                                f.ret(done);
                            }
                            f.ret(f.i64(0));
                        });
                        f.if_(f.eq(op, f.i64(13)), |f| {
                            let ok = f.and(f.sge(a, f.i64(0)), f.slt(a, f.i64(n)));
                            let at = f.select_int(ok, a, f.i64(0));
                            let v = f.load_i32(f.elem(f.cx.i32t(), copy, at));
                            f.ret(f.select_int(ok, f.sext(v, f.cx.i64t()), f.i64(0)));
                        });
                        let held_now = f.select_int(
                            f.eq(f.load_i64(owner), f.i64(0)),
                            f.i64(0),
                            f.load_i64(held),
                        );
                        f.ret(f.select_int(f.eq(op, f.i64(1)), f.i64(n_ctx), held_now));
                    });
                let fun = self.infer_locked_fn("kv", Some(i64t), &[i64t, i64t, i64t], |f, ps| {
                    f.cx.infer_turn_begin(f);
                    let r = f.call_int(inner, ps);
                    f.cx.infer_turn_end(f);
                    f.ret(r);
                });
                f.callv(fun, args)
            }
            InferFn::Conversation => {
                let i64t = self.i64t().into();
                let fun = self.infer_locked_fn("conversation", Some(i64t), &[], |f, _| {
                    let at = f.cx.infer_global("jade.infer.conversations", Slot::Word(0));
                    let id = f.add(f.load_i64(at), f.i64(1));
                    f.store(at, id);
                    f.ret(id);
                });
                f.callv(fun, args)
            }
        };
        (v, t)
    }

    /// Purpose: This function returns `jade.infer.step(tokens, n, pos)` for
    /// the plan's GPU: one forward step over `n` tokens at positions `pos`
    /// onward, which leaves the logits where [`Cx::gpu_logits`] reads them.
    fn gpu_step_fn(&self) -> FunctionValue<'ctx> {
        match self.plan().gpu {
            Gpu::Apple => self.infer_step_fn(),
            Gpu::Nvidia => self.cu_step_fn(),
            Gpu::Scripted => self.scripted_step_fn(),
        }
    }

    /// Purpose: This function returns where the step writes input `a` on the
    /// host: the model's memory itself on Apple's GPU, which shares it with the
    /// CPU, and a staging buffer the step copies up on NVIDIA's.
    fn gpu_input(&self, f: &F<'_, 'ctx>, a: Addr) -> PointerValue<'ctx> {
        match self.plan().gpu {
            Gpu::Apple => self.host_addr(f, a),
            Gpu::Nvidia => self.cu_input(f, a),
            Gpu::Scripted => self.scripted_addr(f, a),
        }
    }

    /// Purpose: This function returns where the host reads the last step's
    /// logits.
    fn gpu_logits(&self, f: &F<'_, 'ctx>) -> PointerValue<'ctx> {
        match self.plan().gpu {
            Gpu::Apple => self.host_addr(f, self.plan().logits),
            Gpu::Nvidia => self.cu_logits(f),
            Gpu::Scripted => self.scripted_addr(f, self.plan().logits),
        }
    }

    /// Purpose: This function fills a step's inputs, on every GPU: the ids,
    /// the positions, the cache cell each token writes, a mask that lets each
    /// token see itself and what came before it, and the row whose logits come
    /// back.
    ///
    /// Inputs:
    /// - `f`: the step being written.
    /// - `tokens`: the ids, an array of ints.
    /// - `n`: how many.
    /// - `pos`: the first one's position.
    fn infer_fill_inputs(
        &self,
        f: &F<'_, 'ctx>,
        tokens: PointerValue<'ctx>,
        n: IntValue<'ctx>,
        pos: IntValue<'ctx>,
    ) {
        let p = self.plan().clone();
        let (i64t, i32t, i16t) = (self.i64t(), self.i32t(), self.ctx.i16_type());
        let (tp, pp, kp, vp) = (
            self.gpu_input(f, p.tokens),
            self.gpu_input(f, p.positions),
            self.gpu_input(f, p.k_cells),
            self.gpu_input(f, p.v_cells),
        );
        let mp = self.gpu_input(f, p.mask);
        f.for_range(f.i64(0), n, |f, k, _| {
            let id = f.load_i64(f.elem(i64t, tokens, k));
            f.store(f.elem(i32t, tp, k), f.trunc(id, i32t));
            let at = f.add(pos, k);
            f.store(f.elem(i32t, pp, k), f.trunc(at, i32t));
            f.store(f.elem(i64t, kp, k), at);
            f.store(f.elem(i64t, vp, k), at);
            // Attention reads only the cells in use once this step has written
            // its own, so only those are filled.
            let row = f.at(mp, f.mul(k, f.i64(p.n_ctx * 2)));
            f.for_range(f.i64(0), f.add(pos, n), |f, j, _| {
                let seen = f.sle(j, at);
                // f16 zero, or f16 minus infinity.
                let bits = f.select_int(seen, i16t.const_zero(), i16t.const_int(0xFC00, false));
                f.store(f.elem(i16t, row, j), bits);
            });
        });
        let oi = self.gpu_input(f, p.out_ids);
        f.store(oi, f.trunc(f.sub(n, f.i64(1)), i32t));
        // A quantized cache's rotations: an n by n Hadamard matrix, entry (i, j)
        // the sign of the parity of i & j over the square root of n, built as
        // llama.cpp builds it. The arena may reuse the bytes once a step is past
        // its last read, so every step writes it again.
        for (a, size) in &p.rot {
            let name = format!("jade.infer.hadamard.{size}");
            let g = self.module.get_global(&name).unwrap_or_else(|| {
                let f32t = self.f32t();
                let scale = 1.0 / (*size as f64).sqrt();
                let vals: Vec<_> = (0..size * size)
                    .map(|k| {
                        let (i, j) = (k / size, k % size);
                        let sign = if (i & j).count_ones() % 2 == 0 { 1.0 } else { -1.0 };
                        f32t.const_float(sign * scale)
                    })
                    .collect();
                let arr = f32t.const_array(&vals);
                let g = self.module.add_global(arr.get_type(), None, &name);
                g.set_initializer(&arr);
                g.set_constant(true);
                g.set_linkage(Linkage::Private);
                g
            });
            let dst = self.gpu_input(f, *a);
            f.b.build_memcpy(dst, 4, g.as_pointer_value(), 4, f.i64(size * size * 4))
                .expect("positioned");
        }
    }

    /// Purpose: This function returns the op table, a constant array of
    /// [`OP_WORDS`] words per op.
    fn op_table(&self) -> PointerValue<'ctx> {
        let name = self.scoped("jade.infer.ops");
        if let Some(g) = self.module.get_global(&name) {
            return g.as_pointer_value();
        }
        let vals: Vec<_> = self
            .plan()
            .ops
            .iter()
            .flat_map(|r| r.iter())
            .map(|w| self.i64t().const_int(*w as u64, true))
            .collect();
        let arr = self.i64t().const_array(&vals);
        let g = self.module.add_global(arr.get_type(), None, &name);
        g.set_initializer(&arr);
        g.set_constant(true);
        g.set_linkage(Linkage::Private);
        g.as_pointer_value()
    }

    /// Purpose: This function gives the plan of the model the inference code
    /// being written is for.
    fn plan(&self) -> &InferPlan {
        match self.model.get() {
            0 => self.infer.as_ref().expect("checked by infer_op"),
            i => &self.more[i - 1],
        }
    }

    /// Purpose: This function returns a zeroed global for the model's state,
    /// making it the first time through [`Cx::state`].
    fn infer_global(&self, name: &str, slot: Slot) -> PointerValue<'ctx> {
        self.state(name, State::aligned(slot)).as_pointer_value()
    }

    fn infer_mutex(&self) -> PointerValue<'ctx> {
        self.infer_global("jade.infer.mutex", Slot::Bytes(64))
    }

    fn infer_ready(&self) -> PointerValue<'ctx> {
        self.infer_global("jade.infer.ready", Slot::Word(0))
    }

    /// Purpose: This function returns one of the per-region arrays: `base`, the
    /// address of each region's byte 0; `map` and `maplen`, the page-aligned
    /// mapping; `delta`, how far `base` is past `map`; `buf`, its Metal buffer.
    fn infer_regions(&self, what: &str) -> PointerValue<'ctx> {
        let n = self.plan().regions.len().max(1) as u32;
        let slot = match what {
            "maplen" | "delta" => Slot::Words(n),
            _ => Slot::Ptrs(n),
        };
        self.infer_global(&format!("jade.infer.{what}"), slot)
    }

    /// Purpose: This function declares an external function.
    fn ext(&self, name: &str, ty: FunctionType<'ctx>) -> FunctionValue<'ctx> {
        self.module
            .get_function(name)
            .unwrap_or_else(|| self.module.add_function(name, ty, Some(Linkage::External)))
    }

    /// Purpose: This function declares the C and Objective-C runtime functions
    /// inference calls that the backend's table does not.
    pub(crate) fn objc_fn(&self, name: &str) -> FunctionValue<'ctx> {
        let (i32t, i64t, ptr) = (self.i32t(), self.i64t(), self.ptrt());
        let void = self.ctx.void_type();
        let ty = match name {
            "objc_msgSend" => void.fn_type(&[], false),
            "sel_registerName" | "objc_getClass" => ptr.fn_type(&[ptr.into()], false),
            "objc_autoreleasePoolPush" | "MTLCreateSystemDefaultDevice" => ptr.fn_type(&[], false),
            "objc_autoreleasePoolPop" => void.fn_type(&[ptr.into()], false),
            // Both take a mode after the flags, which macOS declares variadic.
            "open" | "shm_open" => i32t.fn_type(&[ptr.into(), i32t.into()], true),
            "fstat" => i32t.fn_type(&[i32t.into(), ptr.into()], false),
            "geteuid" => i32t.fn_type(&[], false),
            "mmap" => ptr.fn_type(
                &[ptr.into(), i64t.into(), i32t.into(), i32t.into(), i32t.into(), i64t.into()],
                false,
            ),
            "getpagesize" => i32t.fn_type(&[], false),
            other => panic!("inference declares no function named {other}"),
        };
        self.ext(name, ty)
    }

    /// Purpose: This function returns `jade.infer.init()`, which sets up the
    /// model's lock before the program runs.
    pub fn infer_init_fn(&self) -> FunctionValue<'ctx> {
        self.support("jade.infer.init", None, &[], |f| {
            f.call(f.cx.libc("pthread_mutex_init"), &[f.cx.infer_mutex().into(), f.null().into()]);
            f.ret_void();
        })
    }

    /// Purpose: This function returns an entry point that holds the model's
    /// lock around a body.
    ///
    /// Inputs:
    /// - `name`: the entry point, `jade.infer.<name>`.
    /// - `ret`, `params`: its signature.
    /// - `body`: builds the body, given the parameters; it returns the value.
    ///
    /// Outputs: the function. The body must not leave without returning, and
    /// may raise: the error waits in the slot while the lock is given back.
    fn infer_locked_fn(
        &self,
        name: &str,
        ret: Option<BasicTypeEnum<'ctx>>,
        params: &[BasicTypeEnum<'ctx>],
        body: impl FnOnce(&F<'_, 'ctx>, &[BasicValueEnum<'ctx>]),
    ) -> FunctionValue<'ctx> {
        let inner_name = format!("jade.infer.{name}.locked");
        let inner = self.support(&inner_name, ret, params, |f| {
            let ps: Vec<BasicValueEnum> = (0..params.len() as u32).map(|i| f.param(i)).collect();
            body(f, &ps);
        });
        self.support(&format!("jade.infer.{name}"), ret, params, |f| {
            f.call(f.cx.libc("pthread_mutex_lock"), &[f.cx.infer_mutex().into()]);
            let ps: Vec<BasicValueEnum> = (0..params.len() as u32).map(|i| f.param(i)).collect();
            let r = f.call(inner, &ps);
            f.call(f.cx.libc("pthread_mutex_unlock"), &[f.cx.infer_mutex().into()]);
            match r {
                Some(v) => f.ret(v),
                None => f.ret_void(),
            }
        })
    }
}
