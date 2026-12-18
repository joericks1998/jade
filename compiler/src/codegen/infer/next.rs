//! Generation: `next` gives one token of a reply per call. It runs the tokens
//! the model has not seen yet through as many steps as they take, then picks
//! the likeliest next token, greedily, with `pick`, among the tokens the
//! reply's grammar state allows.

use dovata::memplan::ContextBound;
use inkwell::values::FunctionValue;

use super::pages::{self, SeqWord};
use super::recurrent::IDLE_NS;
use crate::codegen::Cx;
use crate::codegen::libcache::shared::Slot;
use crate::codegen::memory::layout::{ARR_DATA, LEN};
use crate::infer::plan::Evict;

/// What `jade.infer.next.body` answers when the cache has no room for the tokens
/// without taking another reply's pages.
const NO_ROOM: i64 = -5;

impl<'ctx> Cx<'ctx> {
    /// Purpose: This function returns `jade.infer.next.turn(ids, seq, prompt_len,
    /// state) -> int`: a step of the sequence's own, as `next` answers it, on the
    /// program's turn. A prompt with no room waits for a reply under way to end, and
    /// takes its pages only once the model has done nothing for [`IDLE_NS`], as when
    /// that reply waits for this one. Called with the model's lock held, which
    /// waiting gives back.
    pub(super) fn infer_next_turn_fn(&self) -> FunctionValue<'ctx> {
        let (ptr, i64t) = (self.ptrt(), self.i64t());
        let params = [ptr.into(), i64t.into(), i64t.into(), i64t.into()];
        self.support("jade.infer.next.turn", Some(i64t.into()), &params, |f| {
            let cx = f.cx;
            let args = [f.param(0).into(), f.param(1).into(), f.param(2).into(), f.param(3).into()];
            let read = cx.infer_global("jade.infer.kv.read", Slot::Word(0));
            let waits = cx.plan().evict == Evict::Lru;
            let takes = f.var(f.i64(0));
            f.while_(
                |f| f.bool(true),
                |f, _| {
                    // A turn on the model's instance, which other programs may share.
                    cx.infer_turn_begin(f);
                    f.store(cx.kv_takes(), f.load_i64(takes));
                    let r = f.call_int(cx.infer_next_fn(), &args);
                    let others = cx.kv_others_reply(f, f.param_int(1));
                    cx.infer_turn_end(f);
                    f.if_(f.ne(r, f.i64(NO_ROOM)), |f| f.ret(r));
                    let last_try = f.or(f.ne(f.load_i64(takes), f.i64(0)), f.not(others));
                    f.if_(f.or(last_try, f.bool(!waits)), |f| f.ret(f.i64(-3)));
                    let over = f.load_i64(cx.replies_over());
                    let seen = f.var(f.load_i64(read));
                    f.while_(
                        |f| f.eq(f.load_i64(cx.replies_over()), over),
                        |f, done| {
                            let until = f.add(cx.now_ns(f), f.i64(IDLE_NS));
                            cx.batch_wait_for(f, IDLE_NS);
                            let idle = f.eq(f.load_i64(read), f.load_i64(seen));
                            f.if_(f.and(idle, f.sge(cx.now_ns(f), until)), |f| {
                                f.store(takes, f.i64(1));
                                f.br(done);
                            });
                            f.store(seen, f.load_i64(read));
                        },
                    );
                },
            );
            f.b.build_unreachable().expect("positioned");
        })
    }

    /// Purpose: This function returns `jade.infer.pick(row, state) -> int`: the
    /// token `jade.infer.best` gives, or -1 when it ends a reply in grammar
    /// state `state`: the reply could end there, and the model wants to go on
    /// with what the grammar does not read (`src/infer/grammar.rs`).
    pub(super) fn infer_pick_fn(&self) -> FunctionValue<'ctx> {
        let i64t = self.i64t();
        let params = [i64t.into(), i64t.into()];
        self.support("jade.infer.pick", Some(i64t.into()), &params, |f| {
            let cx = f.cx;
            let (row, state) = (f.param_int(0), f.param_int(1));
            let best = f.call_int(cx.infer_best_fn(), &[row.into(), state.into()]);
            if !cx.plan().grammar.starts.is_empty() {
                f.if_(f.sge(state, f.i64(0)), |f| {
                    let ask = [f.i64(3).into(), state.into(), best.into()];
                    let ends = f.call_int(cx.infer_grammar_fn(), &ask);
                    f.if_(f.ne(ends, f.i64(0)), |f| f.ret(f.i64(-1)));
                });
            }
            f.ret(best);
        })
    }

    /// Purpose: This function returns `jade.infer.best(row, state) -> int`:
    /// the token row `row` of the last step's logits favors, row 0 after a
    /// prompt step and member `row`'s after a batch step, among the tokens
    /// grammar state `state` allows, or among all of them when it is -1.
    fn infer_best_fn(&self) -> FunctionValue<'ctx> {
        let i64t = self.i64t();
        let params = [i64t.into(), i64t.into()];
        self.support("jade.infer.best", Some(i64t.into()), &params, |f| {
            let cx = f.cx;
            let p = cx.plan().clone();
            let (f32t, i32t) = (cx.ctx.f32_type(), cx.i32t());
            let (row, state) = (f.param_int(0), f.param_int(1));
            // NVIDIA's and Apple's steps picked each row's token already,
            // under the state the caller wrote with its inputs.
            let picked = match p.gpu {
                crate::infer::plan::Gpu::Nvidia => Some(cx.cu_picks(f)),
                crate::infer::plan::Gpu::Apple => {
                    Some(f.load_ptr(cx.infer_global("jade.infer.mtl_picks_at", Slot::Ptr)))
                }
                crate::infer::plan::Gpu::Scripted => None,
            };
            if let Some(at) = picked {
                let pick = f.load(i32t, f.elem(i32t, at, row)).into_int_value();
                f.ret(f.sext(pick, i64t));
                return;
            }
            let logits = f.elem(f32t, cx.gpu_logits(f), f.mul(row, f.i64(p.n_vocab)));
            let best = f.var(f32t.const_float(f64::NEG_INFINITY));
            let at = f.var(f.i64(0));
            let consider = |f: &crate::codegen::F<'_, 'ctx>, i| {
                let x = f.load(f32t, f.elem(f32t, logits, i)).into_float_value();
                let b = f.load(f32t, best).into_float_value();
                f.if_(f.fcmp(inkwell::FloatPredicate::OGT, x, b), |f| {
                    f.store(best, x);
                    f.store(at, i);
                });
            };
            if p.grammar.starts.is_empty() {
                f.for_range(f.i64(0), f.i64(p.n_vocab), |f, i, _| consider(f, i));
                f.ret(f.load_i64(at));
                return;
            }
            f.if_(f.slt(state, f.i64(0)), |f| {
                f.for_range(f.i64(0), f.i64(p.n_vocab), |f, i, _| consider(f, i));
                f.ret(f.load_i64(at));
            });
            // A state's mask: bit `t % 32` of word `t / 32` allows token `t`.
            let (masks, mask_of) = cx.grammar_masks();
            let which = f.load(i32t, f.elem(i32t, mask_of, state)).into_int_value();
            let words = p.grammar.words as i64;
            let mask = f.elem(i32t, masks, f.mul(f.zext(which, i64t), f.i64(words)));
            f.for_range(f.i64(0), f.i64(p.n_vocab), |f, i, _| {
                let w = f.load(i32t, f.elem(i32t, mask, f.lshr(i, f.i64(5)))).into_int_value();
                let bit = f.lshr(f.zext(w, i64t), f.and(i, f.i64(31)));
                f.if_(f.ne(f.and(bit, f.i64(1)), f.i64(0)), |f| consider(f, i));
            });
            f.ret(f.load_i64(at));
        })
    }

    /// Purpose: This function returns the body of `__infer.next(ids, seq,
    /// prompt_len, state)`, called with the lock held: the token after `ids`,
    /// greedily among those grammar state `state` allows, -1 at a stop token, -2 when `ids` no longer fits in a
    /// sequence, before anything of it runs, or -3 when the pool or the host
    /// memory behind it could not give the cells; the prelude raises
    /// `ContextFull`.
    ///
    /// `seq` is the conversation's sequence, from `__infer.conversation`
    /// (see pages.rs). Only the tokens past what it already holds go
    /// through, usually the one token the last call gave; a new sequence
    /// starts from whole pages another holds with the same ids, such as the
    /// pinned prefix. Those go through as many tokens a step as the plan
    /// allows, and at least the last token always does, so the step leaves
    /// its logits. The sequence holds only the cells before them until the
    /// rest are in, so a raise part way leaves nothing half read.
    pub(super) fn infer_next_fn(&self) -> FunctionValue<'ctx> {
        let (ptr, i64t) = (self.ptrt(), self.i64t());
        let params = [ptr.into(), i64t.into(), i64t.into(), i64t.into()];
        self.support("jade.infer.next.body", Some(i64t.into()), &params, |f| {
            let cx = f.cx;
            let p = cx.plan().clone();
            let (ids, seq, prompt_len) = (f.param_ptr(0), f.param_int(1), f.param_int(2));
            let state = f.param_int(3);
            let n = f.load_i64(f.at_c(ids, LEN));
            f.if_(f.eq(n, f.i64(0)), |f| f.ret(f.i64(-1)));
            f.if_(f.eq(f.load_i64(cx.infer_ready()), f.i64(0)), |f| {
                f.fail("the model was not set up before a prompt ran");
            });
            // The scripted model's step reads where the prompt ends.
            if p.gpu == crate::infer::plan::Gpu::Scripted {
                f.store(cx.infer_global("jade.infer.prompt_len", Slot::Word(0)), prompt_len);
            }
            // Past the cache's length: out of memory where that is all the
            // machine could hold, else past the model's or the user's limit.
            let full = if p.context == ContextBound::Memory { -3 } else { -2 };
            f.if_(f.sgt(n, f.i64(p.n_ctx)), |f| f.ret(f.i64(full)));
            let slot = f.call_int(cx.kv_slot_of_fn(), &[seq.into()]);
            f.if_(f.slt(slot, f.i64(0)), |f| {
                f.fail(&format!(
                    "a prompt's KV cache was taken back: more than {} prompts held one on this \
                     model at once",
                    pages::SEQS
                ));
            });
            // A reply under way finishes before a prompt is read, so only it takes
            // another reply's pages, unless the prompt has waited for one to end.
            let decodes = f.eq(cx.kv_get(f, slot, SeqWord::Len), f.sub(n, f.i64(1)));
            let takes = f.and(decodes, f.ne(n, prompt_len));
            f.if_(takes, |f| f.store(cx.kv_takes(), f.i64(1)));
            cx.kv_reply_runs(f, slot);
            f.store(cx.kv_current(), seq);
            f.store(cx.kv_slot(), slot);
            let data = f.load_ptr(f.at_c(ids, ARR_DATA));
            let from = cx.claim(f, seq, slot, data, n);
            f.if_(f.slt(from, f.i64(0)), |f| {
                // The pages it did get are another's to use while it waits.
                let held = cx.kv_get(f, slot, SeqWord::Len);
                let pages = f.udiv(f.add(held, f.i64(p.page - 1)), f.i64(p.page));
                f.call(cx.kv_release_fn(), &[slot.into(), pages.into()]);
                f.store(cx.kv_word(f, slot, pages::REPLY), f.i64(0));
                f.ret(f.i64(NO_ROOM));
            });
            // What an earlier run saved of the rest need not be read (saved.rs).
            f.if_(f.eq(n, prompt_len), |f| f.store(cx.kv_word(f, slot, pages::PROMPT), n));
            let from = cx.saved_load(f, (seq, slot), data, n, from);
            // The ids of the cells this call fills.
            let kv_ids = cx.kv_ids(f);
            f.for_range(from, n, |f, i, _| {
                let id = f.load_i64(f.elem(i64t, data, i));
                f.store(f.elem(i64t, kv_ids, cx.kv_phys(f, slot, i)), id);
            });
            match p.gpu {
                crate::infer::plan::Gpu::Nvidia => f.store(cx.cu_states(f), state),
                crate::infer::plan::Gpu::Apple => f.store(cx.mtl_state(), state),
                crate::infer::plan::Gpu::Scripted => {}
            }
            cx.rs_begin(f, seq, f.i64(0));
            f.store(cx.rs_member(), f.i64(0));
            // A model with Mamba layers saves its state at the prompt's last
            // whole page, so a step ends there (recurrent.rs).
            let whole = f.and(f.sub(n, f.i64(1)), f.i64(!(p.page - 1)));
            let save = if cx.rs_rows() > 0 { whole } else { f.i64(0) };
            if cx.kv_copies_ahead() {
                f.call(cx.kv_copy_ahead_fn(), &[]);
            }
            let pos = f.var(from);
            f.while_(
                |f| f.slt(f.load_i64(pos), n),
                |f, _| {
                    let at = f.load_i64(pos);
                    let end = f.select_int(f.slt(at, save), save, n);
                    let end = cx.saved_stop(f, at, end);
                    let left = f.sub(end, at);
                    let cnt = f.select_int(f.sgt(left, f.i64(p.n_tokens)), f.i64(p.n_tokens), left);
                    let first = f.elem(i64t, data, at);
                    f.call(cx.gpu_step_fn(), &[first.into(), cnt.into(), at.into()]);
                    f.if_(f.err_pending(), |f| f.ret(f.i64(0)));
                    f.store(pos, f.add(at, cnt));
                    cx.rs_next(f);
                    cx.saved_passed(f, data, from, f.add(at, cnt));
                    if cx.rs_rows() > 0 {
                        f.if_(f.eq(f.add(at, cnt), save), |f| cx.rs_save(f, seq, data, save));
                    }
                },
            );
            cx.rs_done(f, f.i64(0), data, f.i64(0), n);
            let read = cx.infer_global("jade.infer.kv.read", Slot::Word(0));
            f.store(read, f.add(f.load_i64(read), f.sub(n, from)));
            // Cells worked out here from pure ones are pure; cells added after
            // a slide in place are not.
            f.if_(f.sge(cx.kv_get(f, slot, SeqWord::Pure), from), |f| {
                cx.kv_set(f, slot, SeqWord::Pure, n);
            });
            cx.kv_set(f, slot, SeqWord::Len, n);
            let next = f.call_int(cx.infer_pick_fn(), &[f.i64(0).into(), state.into()]);
            let mut stop = f.bool(false);
            for s in &p.stops {
                stop = f.or(stop, f.eq(next, f.i64(*s)));
            }
            f.if_(stop, |f| cx.kv_reply_over(f, slot));
            f.ret(f.select_int(stop, f.i64(-1), next));
        })
    }
}
