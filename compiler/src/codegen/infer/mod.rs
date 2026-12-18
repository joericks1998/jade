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

mod batch;
mod grammar;
mod instance;
mod map;
mod metal;
pub(super) mod module;
mod next;
mod nvidia;
mod owners;
mod pages;
mod record;
mod recurrent;
mod saved;
mod scripted;
mod signals;
mod slide;
mod tables;
mod tiers;

use dovata::memplan::ContextBound;
use inkwell::module::Linkage;
use inkwell::types::{BasicTypeEnum, FunctionType};
use inkwell::values::{BasicValueEnum, FunctionValue, IntValue, PointerValue};

use super::{Cx, F};
use crate::codegen::libcache::shared::{Slot, State};
use crate::infer::plan::{Addr, Gpu, InferPlan};
use crate::mir::{InferFn, Ty};
use pages::SeqWord;

/// Purpose: This function gives the kernels a program carries for a GPU, as
/// text: the PTX for NVIDIA, the Metal source for Apple.
pub(super) fn kernels_text(gpu: Gpu) -> Result<String, String> {
    match gpu {
        Gpu::Nvidia => nvidia::kernels::ptx(),
        Gpu::Apple => Ok(metal::KERNELS_SOURCE.to_string()),
        Gpu::Scripted => Err("the scripted model runs no GPU kernels".to_string()),
    }
}

/// Purpose: This function gives the object that carries the NVIDIA kernels'
/// PTX to the linker, kept in `dir` (see `nvidia::kernels::object`).
pub(crate) fn nvidia_kernels_object(dir: &std::path::Path) -> Result<std::path::PathBuf, String> {
    nvidia::kernels::object(dir)
}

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
            InferFn::Data | InferFn::Taint | InferFn::Text | InferFn::Own => Ty::Str,
            InferFn::Config | InferFn::CharClass => Ty::Int,
            InferFn::Ready => Ty::Bool,
            InferFn::Map | InferFn::Setup => Ty::Nil,
            InferFn::Next | InferFn::Conversation | InferFn::Kv | InferFn::SeqOf => Ty::Int,
            InferFn::Grammar | InferFn::Tokens => Ty::Int,
            InferFn::Adopt => Ty::Nil,
        };
        // `build::compile` reads the plan before any program that runs a model is
        // built, so this is a compiler bug, said as an error rather than a crash.
        if self.infer.is_none() {
            f.raise(
                "internal compiler error: a program that runs a model was built without its plan",
            );
            return (crate::codegen::memory::layout::zero(self.llty(&t)), t);
        }
        if self.inference.is_some() {
            return (f.callv(self.infer_op_fn(m, &t, args), args), t);
        }
        let v = match m {
            InferFn::Data => f.callv(self.infer_data_fn(), args),
            InferFn::Config => {
                let (split, n_ctx, page) = (self.plan().split, self.plan().n_ctx, self.plan().page);
                let k = args[0].into_int_value();
                let v = f.select_int(f.eq(k, f.i64(2)), f.i64(page), f.i64(0));
                let v = f.select_int(f.eq(k, f.i64(1)), f.i64(n_ctx), v);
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
                    let scripted = f.cx.plan().gpu == Gpu::Scripted;
                    if scripted && !f.cx.plan().lock_dir.is_empty() {
                        let fd = f.cx.infer_global("jade.infer.lock_fd", Slot::Word(-1));
                        f.if_(f.slt(f.load_i64(fd), f.i64(0)), |f| {
                            f.cx.infer_claim_instance(f);
                        });
                    }
                    if let Some(body) = body {
                        f.call(body, &[]);
                    }
                    f.call(f.cx.record_map_fn(), &[]);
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
            InferFn::Grammar => f.callv(self.infer_grammar_fn(), args),
            InferFn::Tokens => f.callv(self.infer_tokens_fn(), args),
            InferFn::Next => {
                let (ptr, i64t) = (self.ptrt().into(), self.i64t().into());
                let params = [ptr, i64t, i64t, i64t];
                let fun = self.infer_locked_fn("next", Some(i64t), &params, |f, ps| {
                    // A decode joins a batch with other tasks' (batch.rs); a
                    // prompt to read, or a decode its batch could not take,
                    // runs its own step.
                    if f.cx.batch_max() > 1 {
                        let r = f.call_int(f.cx.batch_join_fn(), ps);
                        f.if_(f.err_pending(), |f| f.ret(f.i64(0)));
                        f.if_(f.ne(r, f.i64(batch::ALONE)), |f| f.ret(r));
                    }
                    f.cx.rs_wait(f, ps[1].into_int_value());
                    let r = f.call_int(f.cx.infer_next_turn_fn(), ps);
                    f.ret(r);
                });
                f.callv(fun, args)
            }
            InferFn::Kv => {
                let i64t = self.i64t().into();
                // The operations, each a turn on the model's instance, which other
                // programs may share. `seq` is the sequence an operation acts on,
                // 0 for the one that ran last.
                let inner =
                    self.support("jade.infer.kv.ops", Some(i64t), &[i64t, i64t, i64t, i64t], |f| {
                        let (op, a, b, seq) =
                            (f.param_int(0), f.param_int(1), f.param_int(2), f.param_int(3));
                        let cx = f.cx;
                        let n_ctx = cx.plan().n_ctx;
                        let page = cx.plan().page;
                        // The slides handlers asked for and the prelude has not applied
                        // yet, keep then drop, kept here rather than in a Jade global so
                        // a reply, which async functions call, writes no global.
                        let count = cx.infer_global("jade.infer.slides.n", Slot::Word(0));
                        let words =
                            cx.infer_global("jade.infer.slides", Slot::Words(KV_SLIDES as u32 * 2));
                        let n = f.load_i64(count);
                        f.if_(f.eq(op, f.i64(3)), |f| {
                            f.if_(f.sge(n, f.i64(KV_SLIDES * 2)), |f| {
                                f.fail(&format!(
                                    "a handler asked for more than {KV_SLIDES} slides at once"
                                ));
                            });
                            f.store(f.elem(cx.i64t(), words, n), a);
                            f.store(f.elem(cx.i64t(), words, f.add(n, f.i64(1))), b);
                            f.store(count, f.add(n, f.i64(2)));
                            f.ret(b);
                        });
                        f.if_(f.eq(op, f.i64(4)), |f| f.ret(n));
                        f.if_(f.eq(op, f.i64(5)), |f| {
                            let ok = f.and(f.sge(a, f.i64(0)), f.slt(a, n));
                            f.ret(f.select_int(
                                ok,
                                f.load_i64(f.elem(cx.i64t(), words, f.select_int(ok, a, f.i64(0)))),
                                f.i64(0),
                            ));
                        });
                        f.if_(f.eq(op, f.i64(6)), |f| {
                            f.store(count, f.i64(0));
                            f.ret(f.i64(0));
                        });
                        f.if_(f.eq(op, f.i64(1)), |f| f.ret(f.i64(n_ctx)));
                        // 22: the bytes of cache `a` tokens take, in whole pages. 23:
                        // whether the model's trained length is what bounds a
                        // conversation, rather than the `--ctx` it was added with.
                        f.if_(f.eq(op, f.i64(22)), |f| {
                            let pages = f.udiv(f.add(a, f.i64(page - 1)), f.i64(page));
                            // The scripted model's cache has no tensors: a byte a cell.
                            let bytes = match cx.plan().gpu {
                                Gpu::Scripted => page,
                                Gpu::Apple | Gpu::Nvidia => cx.kv_page_bytes(),
                            };
                            f.ret(f.mul(pages, f.i64(bytes)));
                        });
                        f.if_(f.eq(op, f.i64(23)), |f| {
                            let trained = cx.plan().context == ContextBound::Trained;
                            f.ret(f.i64(i64::from(trained)));
                        });
                        // A mixture of experts' pick counts, for dovata::experts:
                        // 10 the layers counted and 11 each one's experts, 0 for a
                        // dense model or Apple's GPU, which counts none; 12 reads
                        // the counts from the GPU into the host's copy, giving
                        // whether it did; 13 gives count `a` of that copy.
                        let (layers, experts) = match cx.plan().gpu {
                            Gpu::Nvidia => cx.plan().expert_picks,
                            Gpu::Apple | Gpu::Scripted => (0, 0),
                        };
                        let picks = layers * experts;
                        let copy = cx
                            .infer_global("jade.infer.picks", Slot::Words((picks / 2 + 1) as u32));
                        f.if_(f.eq(op, f.i64(10)), |f| f.ret(f.i64(layers)));
                        f.if_(f.eq(op, f.i64(11)), |f| f.ret(f.i64(experts)));
                        f.if_(f.eq(op, f.i64(12)), |f| {
                            if picks > 0 {
                                let done = cx.cu_read_picks(f, copy);
                                f.ret(done);
                            }
                            f.ret(f.i64(0));
                        });
                        f.if_(f.eq(op, f.i64(13)), |f| {
                            let ok = f.and(f.sge(a, f.i64(0)), f.slt(a, f.i64(picks)));
                            let at = f.select_int(ok, a, f.i64(0));
                            let v = f.load_i32(f.elem(cx.i32t(), copy, at));
                            f.ret(f.select_int(ok, f.sext(v, cx.i64t()), f.i64(0)));
                        });
                        // 15: the tokens the model has read since the program started.
                        f.if_(f.eq(op, f.i64(15)), |f| {
                            f.ret(f.load_i64(cx.infer_global("jade.infer.kv.read", Slot::Word(0))));
                        });
                        // 21: the tokens run in batch steps of more than one reply.
                        f.if_(f.eq(op, f.i64(21)), |f| f.ret(f.load_i64(cx.batch_tokens())));
                        // 20: the tokens tier `a` holds, 0 VRAM, 1 RAM, 2 the swap
                        // file, across every sequence; 0 for a tier the cache has not.
                        f.if_(f.eq(op, f.i64(20)), |f| {
                            for t in [tiers::VRAM, tiers::RAM, tiers::DISK] {
                                let (lo, hi) = cx.kv_tier_range(t);
                                let cells = if cx.kv_tier_used(t) { (hi - lo) * page } else { 0 };
                                f.if_(f.eq(a, f.i64(t)), |f| f.ret(f.i64(cells)));
                            }
                            f.ret(f.i64(0));
                        });
                        // The rest act on a sequence; one taken back holds nothing.
                        let h = f.select_int(f.eq(seq, f.i64(0)), f.load_i64(cx.kv_current()), seq);
                        let slot = f.call_int(cx.kv_slot_of_fn(), &[h.into()]);
                        f.if_(f.slt(slot, f.i64(0)), |f| f.ret(f.i64(0)));
                        let held = cx.kv_get(f, slot, SeqWord::Len);
                        let pure = cx.kv_get(f, slot, SeqWord::Pure);
                        let pinned = cx.kv_get(f, slot, SeqWord::Pinned);
                        // The pinned prefix, while the sequence still holds it whole.
                        let pin_now = f.select_int(
                            f.and(f.sge(held, pinned), f.sge(pure, pinned)),
                            pinned,
                            f.i64(0),
                        );
                        // Slide the sequence on its pages (slide.rs): how many cells
                        // it dropped, at least `b` after its first `a`, or 0 when it
                        // could not, and the prelude reads the rest again instead.
                        f.if_(f.eq(op, f.i64(7)), |f| {
                            let r =
                                f.call_int(cx.kv_slide_fn(), &[slot.into(), a.into(), b.into()]);
                            f.ret(r);
                        });
                        // Emptying it keeps only the pinned prefix, so the next step
                        // reads its prompt from there, or from the start when nothing
                        // is pinned.
                        f.if_(f.eq(op, f.i64(2)), |f| {
                            let keep = f.udiv(f.add(pin_now, f.i64(page - 1)), f.i64(page));
                            f.call(cx.kv_release_fn(), &[slot.into(), keep.into()]);
                            for w in [SeqWord::Len, SeqWord::Pure, SeqWord::Pinned] {
                                cx.kv_set(f, slot, w, pin_now);
                            }
                            f.ret(f.i64(0));
                        });
                        // Pin the first `a` cells, which the prelude has just filled
                        // with the compiler's prefix: every new sequence starts from
                        // its whole pages. 8 gives what is pinned, 9 what is pinned
                        // and still held.
                        f.if_(f.eq(op, f.i64(8)), |f| {
                            f.if_(f.and(f.sge(held, a), f.sge(pure, a)), |f| {
                                // dovata pins it when the program asks it to (record.rs).
                                if !cx.record_settings_asked() {
                                    cx.kv_set(f, slot, SeqWord::Pinned, a);
                                }
                                f.if_(f.eq(cx.kv_get(f, slot, SeqWord::Pinned), a), |f| {
                                    cx.saved_store(f, slot);
                                    f.store(cx.kv_pin(), h);
                                });
                            });
                            f.ret(cx.kv_get(f, slot, SeqWord::Pinned));
                        });
                        f.if_(f.eq(op, f.i64(9)), |f| f.ret(pin_now));
                        // The program is done with the sequence: its pages stay
                        // cached for another to take until the pool needs them.
                        // A sequence a string owns lives until the string does.
                        f.if_(f.eq(op, f.i64(14)), |f| {
                            // Its reply is over: no batch waits for it.
                            f.store(cx.kv_word(f, slot, pages::BATCH), f.i64(0));
                            cx.kv_reply_over(f, slot);
                            cx.rs_rest(f, h);
                            cx.saved_store(f, slot);
                            f.if_(f.not(cx.owned(f, h)), |f| cx.kv_end(f, h));
                            f.ret(f.i64(0));
                        });
                        // The tiers (tiers.rs): 16 keeps the sequence in VRAM, 17
                        // stops, 18 moves its pages down to tier `a`, and 19 says the
                        // slowest tier it has a page in; each gives that tier.
                        f.if_(f.eq(op, f.i64(16)), |f| {
                            cx.kv_make_resident(f, slot);
                            f.ret(cx.kv_slowest(f, slot));
                        });
                        f.if_(f.eq(op, f.i64(17)), |f| {
                            if !cx.record_settings_asked() {
                                f.store(cx.kv_word(f, slot, pages::RESIDENT), f.i64(0));
                            }
                            f.ret(cx.kv_slowest(f, slot));
                        });
                        f.if_(f.eq(op, f.i64(18)), |f| {
                            cx.kv_demote(f, slot, a);
                            f.ret(cx.kv_slowest(f, slot));
                        });
                        f.if_(f.eq(op, f.i64(19)), |f| f.ret(cx.kv_slowest(f, slot)));
                        f.ret(held);
                    });
                let params = [i64t, i64t, i64t, i64t];
                let fun = self.infer_locked_fn("kv", Some(i64t), &params, |f, ps| {
                    // 7, 16 and 18 move the cache's cells, so they need the
                    // turn; the rest only look, and 14 ends a reply.
                    let op = ps[0].into_int_value();
                    // Settings go through dovata, before the turn is taken, which
                    // dovata takes to make them.
                    f.cx.record_ask_setting(f, ps);
                    let moves = f.or(f.eq(op, f.i64(7)), f.eq(op, f.i64(16)));
                    f.if_(f.or(moves, f.eq(op, f.i64(18))), |f| {
                        f.cx.infer_turn_begin(f);
                        let r = f.call_int(inner, ps);
                        f.cx.infer_turn_end(f);
                        f.ret(r);
                    });
                    let held = f.cx.infer_look_begin(f);
                    let r = f.call_int(inner, ps);
                    let others = f.cx.replies_going(f);
                    let over = f.and(f.eq(op, f.i64(14)), f.eq(others, f.i64(0)));
                    f.cx.infer_look_end(f, held, over);
                    f.ret(r);
                });
                f.callv(fun, args)
            }
            InferFn::SeqOf => {
                let (i64t, ptr) = (self.i64t().into(), self.ptrt().into());
                let fun = self.infer_locked_fn("seq", Some(i64t), &[ptr], |f, ps| {
                    // A new sequence is a change to the record every program shares.
                    let held = f.cx.infer_look_begin(f);
                    let h = f.call_int(f.cx.seq_of_fn(), ps);
                    f.cx.infer_look_end(f, held, f.bool(false));
                    f.ret(h);
                });
                f.callv(fun, args)
            }
            InferFn::Own => {
                let s = args[0].into_pointer_value();
                let out = f.var(s);
                f.if_else(
                    f.slt(f.load_i64(s), f.i64(0)),
                    |f| {
                        let copy = f.str_from_trust(f.str_data(s), f.str_len(s), f.str_trust(s));
                        f.store(out, copy);
                    },
                    |f| f.retain(&Ty::Str, s.into()),
                );
                f.load_ptr(out).into()
            }
            InferFn::Adopt => {
                self.infer_adopt(f, args);
                f.i8(0).into()
            }
            InferFn::Conversation => {
                // A new sequence for a conversation (see pages.rs).
                let i64t = self.i64t().into();
                let fun = self.infer_locked_fn("conversation", Some(i64t), &[], |f, _| {
                    let h = f.call_int(f.cx.kv_new_fn(), &[]);
                    f.ret(h);
                });
                f.callv(fun, args)
            }
        };
        (v, t)
    }

    /// Purpose: This function returns `jade.infer.step(tokens, n, pos)` for
    /// the plan's GPU: one forward step over `n` tokens at positions `pos`
    /// onward. A GPU's step ends in `k_pick`, which leaves each row's token;
    /// the scripted model's leaves the logits where [`Cx::gpu_logits`] reads
    /// them.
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

    /// Purpose: This function returns where the host reads the scripted
    /// model's last step's logits: row 0, and after a batch step each member's
    /// row after it.
    fn gpu_logits(&self, f: &F<'_, 'ctx>) -> PointerValue<'ctx> {
        match self.plan().gpu {
            Gpu::Apple | Gpu::Nvidia => unreachable!("a GPU picks its tokens itself, in k_pick"),
            Gpu::Scripted => self.scripted_addr(f, self.plan().logits),
        }
    }

    /// Purpose: This function fills a step's inputs, on every GPU: the ids,
    /// the positions, the cache cell each token writes, and the row whose
    /// logits come back.
    ///
    /// Inputs:
    /// - `f`: the step being written.
    /// - `tokens`: the ids, an array of ints.
    /// - `n`: how many.
    /// - `pos`: the first one's position, in the sequence `jade.infer.kv.slot`.
    ///
    /// Outputs: how many cells attention reads: the sequence's own, through its
    /// page table.
    fn infer_fill_inputs(
        &self,
        f: &F<'_, 'ctx>,
        tokens: PointerValue<'ctx>,
        n: IntValue<'ctx>,
        pos: IntValue<'ctx>,
    ) -> IntValue<'ctx> {
        let p = self.plan().clone();
        let (i64t, i32t) = (self.i64t(), self.i32t());
        let (tp, pp, kp, vp) = (
            self.gpu_input(f, p.tokens),
            self.gpu_input(f, p.positions),
            self.gpu_input(f, p.k_cells),
            self.gpu_input(f, p.v_cells),
        );
        // The sequence the step runs on: its cells are where its table puts
        // them. A GPU's attention reads them through the table, so it reads
        // the sequence's cells in order, each token up to its own position.
        let slot = f.load_i64(self.kv_slot());
        f.for_range(f.i64(0), n, |f, k, _| {
            let id = f.load_i64(f.elem(i64t, tokens, k));
            f.store(f.elem(i32t, tp, k), f.trunc(id, i32t));
            let at = f.add(pos, k);
            f.store(f.elem(i32t, pp, k), f.trunc(at, i32t));
            let cell = self.kv_phys(f, slot, at);
            f.store(f.elem(i64t, kp, k), cell);
            f.store(f.elem(i64t, vp, k), cell);
        });
        if let Some(states) = p.states {
            let at = self.gpu_input(f, states.input);
            let member = f.load_i64(self.rs_member());
            let rows = self.rs_step_rows().map(|r| {
                let row = f.load_i64(f.elem(i64t, r, member));
                f.trunc(row, i32t)
            });
            f.for_range(f.i64(0), n, |f, k, _| {
                for (side, row) in rows.iter().enumerate() {
                    let word = f.add(f.mul(k, f.i64(2)), f.i64(side as i64));
                    f.store(f.elem(i32t, at, word), *row);
                }
            });
        }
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
        f.add(pos, n)
    }

    /// Purpose: This function fills a batch step's inputs: for each of the
    /// `m` members `jade.infer.batch.*` name (batch.rs), its token's id,
    /// position and cache cell, and its row of logits.
    ///
    /// Outputs: how many cells attention reads: the longest member's. Each
    /// token reads its own sequence through its page table.
    fn infer_fill_batch(&self, f: &F<'_, 'ctx>, m: IntValue<'ctx>) -> IntValue<'ctx> {
        let p = self.plan().clone();
        let (i64t, i32t) = (self.i64t(), self.i32t());
        let (tp, pp, kp, vp) = (
            self.gpu_input(f, p.tokens),
            self.gpu_input(f, p.positions),
            self.gpu_input(f, p.k_cells),
            self.gpu_input(f, p.v_cells),
        );
        let oi = self.gpu_input(f, p.out_ids);
        let [b_ids, b_slots, b_pos] = self.batch_inputs();
        let hi = f.var(f.i64(0));
        f.for_range(f.i64(0), m, |f, j, _| {
            let at = f.load_i64(f.elem(i64t, b_pos, j));
            let h = f.load_i64(hi);
            f.store(hi, f.select_int(f.sgt(f.add(at, f.i64(1)), h), f.add(at, f.i64(1)), h));
        });
        let hi = f.load_i64(hi);
        f.for_range(f.i64(0), m, |f, j, _| {
            let id = f.load_i64(f.elem(i64t, b_ids, j));
            let slot = f.load_i64(f.elem(i64t, b_slots, j));
            let at = f.load_i64(f.elem(i64t, b_pos, j));
            f.store(f.elem(i32t, tp, j), f.trunc(id, i32t));
            f.store(f.elem(i32t, pp, j), f.trunc(at, i32t));
            let cell = self.kv_phys(f, slot, at);
            f.store(f.elem(i64t, kp, j), cell);
            f.store(f.elem(i64t, vp, j), cell);
            f.store(f.elem(i32t, oi, j), f.trunc(j, i32t));
            if let Some(states) = p.states {
                let at = self.gpu_input(f, states.input);
                for (side, rows) in self.rs_step_rows().iter().enumerate() {
                    let row = f.load_i64(f.elem(i64t, *rows, j));
                    let word = f.add(f.mul(j, f.i64(2)), f.i64(side as i64));
                    f.store(f.elem(i32t, at, word), f.trunc(row, i32t));
                }
            }
        });
        hi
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

    /// Purpose: This function returns whether the program has tasks, 1 or 0, which
    /// `main` writes: the inference module is compiled apart from the program, and
    /// is the same whatever it does.
    pub(crate) fn infer_has_tasks(&self) -> PointerValue<'ctx> {
        self.state("jade.infer.has_tasks", State::aligned(Slot::Word(0))).as_pointer_value()
    }

    /// Purpose: This function maps every page of the shared record's tables of
    /// token ids into the program at the end of the model's setup, so that none
    /// faults as a reply fills them. It only reads them: dovata took their
    /// memory, and other programs' conversations may be in them.
    fn infer_take_tables(&self, f: &F<'_, 'ctx>) {
        const PAGE_WORDS: i64 = 4096 / 8;
        let p = self.plan();
        let cells = self.kv_entries() * p.page;
        let mut tables = vec![(self.kv_ids(f), cells)];
        if self.rs_rows() > 0 {
            tables.push((self.rs_ids(f, f.i64(0)), self.rs_rows() * p.n_ctx));
        }
        // What is read is kept, so the reads are not left out.
        let sum = self.infer_global("jade.infer.record.touched", Slot::Word(0));
        for (table, words) in tables {
            f.for_range(f.i64(0), f.i64((words + PAGE_WORDS - 1) / PAGE_WORDS), |f, i, _| {
                let word = f.load_i64(f.elem(self.i64t(), table, f.mul(i, f.i64(PAGE_WORDS))));
                f.store(sum, f.add(f.load_i64(sum), word));
            });
        }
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
            "ftruncate" => i32t.fn_type(&[i32t.into(), i64t.into()], false),
            other => panic!("inference declares no function named {other}"),
        };
        self.ext(name, ty)
    }

    /// Purpose: This function returns `jade.infer.init()`, which sets up the
    /// model's lock before the program runs.
    pub fn infer_init_fn(&self) -> FunctionValue<'ctx> {
        self.support("jade.infer.init", None, &[], |f| {
            f.call(f.cx.libc("pthread_mutex_init"), &[f.cx.infer_mutex().into(), f.null().into()]);
            if f.cx.batch_max() > 1 {
                f.call(f.cx.libc("pthread_cond_init"), &[f.cx.batch_cv().into(), f.null().into()]);
            }
            f.call(f.cx.signal_install_fn(), &[]);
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
        let wrapper = format!("jade.infer.{name}");
        let built = !self.support.borrow().contains_key(&self.scoped(&inner_name));
        let inner = self.support(&inner_name, ret, params, |f| {
            let ps: Vec<BasicValueEnum> = (0..params.len() as u32).map(|i| f.param(i)).collect();
            body(f, &ps);
        });
        // A body that defined a function of the wrapper's own name would be
        // handed back in the wrapper's place, and run without the lock.
        let taken = self.support.borrow().contains_key(&self.scoped(&wrapper));
        if built && taken {
            panic!(
                "internal compiler error: {wrapper} is both a locked entry point and a function its body calls"
            );
        }
        self.support(&wrapper, ret, params, |f| {
            // Counted while it waits, so a batch's leader lets it in between
            // steps rather than taking the lock back first (batch.rs).
            let waiting = f.cx.infer_global("jade.infer.lock_waiters", Slot::Word(0));
            f.atomic_add(waiting, 1);
            f.call(f.cx.libc("pthread_mutex_lock"), &[f.cx.infer_mutex().into()]);
            f.atomic_add(waiting, -1);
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
