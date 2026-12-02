//! Generation: `next` gives one token of a reply per call. It runs the tokens
//! the model has not seen yet through as many steps as they take, then picks
//! the likeliest next token, greedily, with `argmax`.

use inkwell::values::FunctionValue;

use crate::codegen::Cx;
use crate::codegen::libcache::shared::Slot;
use crate::codegen::memory::layout::{ARR_DATA, LEN};

impl<'ctx> Cx<'ctx> {
    /// Purpose: This function returns `jade.infer.argmax() -> int`: the token
    /// the last step's logits favor.
    fn infer_argmax_fn(&self) -> FunctionValue<'ctx> {
        self.support("jade.infer.argmax", Some(self.i64t().into()), &[], |f| {
            let cx = f.cx;
            let p = cx.plan().clone();
            let f32t = cx.ctx.f32_type();
            let logits = cx.gpu_logits(f);
            let best = f.var(f32t.const_float(f64::NEG_INFINITY));
            let at = f.var(f.i64(0));
            f.for_range(f.i64(0), f.i64(p.n_vocab), |f, i, _| {
                let x = f.load(f32t, f.elem(f32t, logits, i)).into_float_value();
                let b = f.load(f32t, best).into_float_value();
                f.if_(f.fcmp(inkwell::FloatPredicate::OGT, x, b), |f| {
                    f.store(best, x);
                    f.store(at, i);
                });
            });
            f.ret(f.load_i64(at));
        })
    }

    /// Purpose: This function returns the body of `__infer.next(ids,
    /// conversation, prompt_len)`, called with the lock held: the token after
    /// `ids`, greedily, -1 at a stop token, or -2 when `ids` no longer fits in
    /// the cache, before anything of it runs; the prelude raises `ContextFull`.
    ///
    /// The model's memory holds one conversation at a time, the first
    /// `jade.infer.kv_len` tokens of `jade.infer.kv_owner`'s, whose ids it
    /// keeps in `jade.infer.kv_ids`. When `ids` belongs to that conversation,
    /// only the tokens after those go through, usually the one token the last
    /// call gave. When `ids` starts another conversation, the cells whose ids
    /// match its first ones are kept, as far as they are pure, and only the
    /// rest goes through, as many tokens a step as the plan allows: a chat's
    /// next turn, which repeats the conversation so far, reads only what is
    /// new, and so does every prompt after the prefix the compiler pinned. A
    /// cell is pure when it was worked out from exactly the ids before it, as
    /// a cell `kv.slide` moved in place is not; `jade.infer.kv_pure` counts
    /// the pure cells. At least the last token always goes through, so the
    /// step leaves its logits.
    pub(super) fn infer_next_fn(&self) -> FunctionValue<'ctx> {
        let (ptr, i64t) = (self.ptrt(), self.i64t());
        let params = [ptr.into(), i64t.into(), i64t.into()];
        self.support("jade.infer.next.body", Some(i64t.into()), &params, |f| {
            let cx = f.cx;
            let p = cx.plan().clone();
            let (ids, conv, prompt_len) = (f.param_ptr(0), f.param_int(1), f.param_int(2));
            let owner = cx.infer_global("jade.infer.kv_owner", Slot::Word(0));
            let held = cx.infer_global("jade.infer.kv_len", Slot::Word(0));
            let n = f.load_i64(f.at_c(ids, LEN));
            f.if_(f.eq(n, f.i64(0)), |f| f.ret(f.i64(-1)));
            f.if_(f.eq(f.load_i64(cx.infer_ready()), f.i64(0)), |f| {
                f.fail("the model was not set up before a prompt ran");
            });
            // The scripted model's step reads where the prompt ends.
            if p.gpu == crate::infer::plan::Gpu::Scripted {
                f.store(cx.infer_global("jade.infer.prompt_len", Slot::Word(0)), prompt_len);
            }
            f.if_(f.sgt(n, f.i64(p.n_ctx)), |f| f.ret(f.i64(-2)));
            // Where this conversation's tokens stop matching what the model
            // holds. The memory is marked as holding nothing until the rest are
            // in, so a raise part way leaves no conversation half read.
            let kv_ids = cx.infer_global("jade.infer.kv_ids", Slot::Words(p.n_ctx as u32));
            let pure = cx.infer_global("jade.infer.kv_pure", Slot::Word(0));
            let pinned = cx.infer_global("jade.infer.kv_pinned", Slot::Word(0));
            let data = f.load_ptr(f.at_c(ids, ARR_DATA));
            let same = f.eq(f.load_i64(owner), conv);
            let kept = f.load_i64(held);
            let from = f.var(f.i64(0));
            f.if_else(
                f.and(same, f.slt(kept, n)),
                |f| f.store(from, kept),
                |f| {
                    // Another conversation: the pure cells whose ids match, but
                    // never the last token, whose logits the step must leave.
                    let valid = f.ne(f.load_i64(owner), f.i64(0));
                    let lim = f.select_int(f.slt(kept, f.load_i64(pure)), kept, f.load_i64(pure));
                    let lim = f.select_int(f.slt(lim, f.sub(n, f.i64(1))), lim, f.sub(n, f.i64(1)));
                    let lim = f.select_int(valid, lim, f.i64(0));
                    let i = f.var(f.i64(0));
                    f.while_(
                        |f| {
                            let at = f.load_i64(i);
                            let more = f.slt(at, lim);
                            // The match goes on while the ids agree.
                            let a =
                                f.load_i64(f.elem(i64t, data, f.select_int(more, at, f.i64(0))));
                            let b =
                                f.load_i64(f.elem(i64t, kv_ids, f.select_int(more, at, f.i64(0))));
                            f.and(more, f.eq(a, b))
                        },
                        |f, _| f.store(i, f.add(f.load_i64(i), f.i64(1))),
                    );
                    let common = f.load_i64(i);
                    f.store(from, common);
                    // A conversation that does not start with the pinned prefix
                    // overwrites it.
                    f.if_(f.slt(common, f.load_i64(pinned)), |f| f.store(pinned, f.i64(0)));
                    f.store(pure, common);
                },
            );
            let from = f.load_i64(from);
            // A cache spilled to host memory gets memory for the cells this call
            // fills first; none is `kv.MEMORY`, raised by the prelude.
            if p.gpu == crate::infer::plan::Gpu::Nvidia && p.spill.is_some() {
                let rc = f.call_int(cx.cu_commit_fn(), &[n.into()]);
                f.if_(f.ne(rc, f.i64(0)), |f| f.ret(rc));
            }
            f.store(owner, f.i64(0));
            // The ids of the cells this call fills.
            f.for_range(from, n, |f, i, _| {
                f.store(f.elem(i64t, kv_ids, i), f.load_i64(f.elem(i64t, data, i)));
            });
            let pos = f.var(from);
            f.while_(
                |f| f.slt(f.load_i64(pos), n),
                |f, _| {
                    let at = f.load_i64(pos);
                    let left = f.sub(n, at);
                    let cnt = f.select_int(f.sgt(left, f.i64(p.n_tokens)), f.i64(p.n_tokens), left);
                    let first = f.elem(i64t, data, at);
                    f.call(cx.gpu_step_fn(), &[first.into(), cnt.into(), at.into()]);
                    f.if_(f.err_pending(), |f| f.ret(f.i64(0)));
                    f.store(pos, f.add(at, cnt));
                },
            );
            f.store(owner, conv);
            // Cells worked out here from pure ones are pure; cells added after
            // a slide in place are not.
            f.if_(f.sge(f.load_i64(pure), from), |f| f.store(pure, n));
            f.store(held, n);
            let next = f.call_int(cx.infer_argmax_fn(), &[]);
            let mut stop = f.bool(false);
            for s in &p.stops {
                stop = f.or(stop, f.eq(next, f.i64(*s)));
            }
            f.ret(f.select_int(stop, f.i64(-1), next));
        })
    }
}
