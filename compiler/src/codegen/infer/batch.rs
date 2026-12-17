//! Batching concurrent replies: several tasks' next tokens in one step. See
//! design/dovata-batching.md.
//!
//! A task whose next token is a decode, its sequence holding every token but
//! the last, posts a request to the model's queue and waits on the model's
//! condition variable. Whichever waiting task finds no leader becomes one: it
//! gathers the queue, waiting a little for every other sequence that is
//! generating a reply, runs one step for all of them, writes each task's
//! token into its request and wakes them. There is no thread of its own, so
//! a program with one prompt runs exactly as it did.
//!
//! Everything here runs with the model's lock held, which waiting on the
//! condition variable gives back.

use inkwell::values::{FunctionValue, IntValue, PointerValue};

use super::pages::{BATCH, IN_BATCH, SEQS, SeqWord};
use crate::codegen::libcache::shared::Slot;
use crate::codegen::memory::layout::{ARR_DATA, LEN};
use crate::codegen::{Cx, F};
use crate::infer::plan::Gpu;

/// The most members a batch has, whatever the plan allows.
pub(super) const BATCH_MAX: i64 = 64;

/// What `jade.infer.batch.join` answers when the task must run its own
/// step: its sequence has a prompt to read, or its batch could not take it.
pub(super) const ALONE: i64 = -4;

/// A request's words: the sequence's handle, the ids (an array), how many
/// there are, where the prompt ends, the answer, 1 once it is written, and
/// the reply's grammar state, -1 for none.
const REQ_SEQ: i64 = 0;
const REQ_IDS: i64 = 8;
const REQ_N: i64 = 16;
const REQ_PLEN: i64 = 24;
const REQ_OUT: i64 = 32;
const REQ_DONE: i64 = 40;
const REQ_STATE: i64 = 48;
const REQ_BYTES: i64 = 56;

/// The gather waits at least this long, and at most this long, in
/// nanoseconds: a quarter of the last batch step between.
const WAIT_MIN_NS: i64 = 50_000;
const WAIT_MAX_NS: i64 = 5_000_000;

impl<'ctx> Cx<'ctx> {
    /// Purpose: This function gives the most members a batch of this model
    /// has: the plan's rows of logits, or 1 where batches are not run, on
    /// Apple's GPU and on NVIDIA with experts in host memory.
    pub(super) fn batch_max(&self) -> i64 {
        let p = self.plan();
        let runs = match p.gpu {
            Gpu::Scripted => true,
            // Experts in host memory are staged for a prompt step only.
            Gpu::Nvidia => p.expert_tensors.is_empty(),
            Gpu::Apple => false,
        };
        if runs { p.n_outputs.clamp(1, BATCH_MAX) } else { 1 }
    }

    /// Purpose: This function returns the model's condition variable, which
    /// waiting tasks sleep on with the model's lock.
    pub(super) fn batch_cv(&self) -> PointerValue<'ctx> {
        self.infer_global("jade.infer.batch.cv", Slot::Bytes(64))
    }

    fn batch_queue(&self) -> PointerValue<'ctx> {
        self.infer_global("jade.infer.batch.queue", Slot::Ptrs(BATCH_MAX as u32))
    }

    fn batch_count(&self) -> PointerValue<'ctx> {
        self.infer_global("jade.infer.batch.count", Slot::Word(0))
    }

    /// Purpose: This function returns the ids, sequence slots and positions
    /// of the batch step being run, one each per member, and how many.
    pub(super) fn batch_inputs(&self) -> [PointerValue<'ctx>; 3] {
        let w = Slot::Words(BATCH_MAX as u32);
        [
            self.infer_global("jade.infer.batch.ids", w),
            self.infer_global("jade.infer.batch.slots", w),
            self.infer_global("jade.infer.batch.pos", w),
        ]
    }

    /// Purpose: This function returns the tokens run in batch steps of more
    /// than one member since the program started, `kv.batched()`.
    pub(super) fn batch_tokens(&self) -> PointerValue<'ctx> {
        self.infer_global("jade.infer.batch.tokens", Slot::Word(0))
    }

    fn cond_wait(&self, f: &F<'_, 'ctx>) {
        f.call(
            self.libc("pthread_cond_wait"),
            &[self.batch_cv().into(), self.infer_mutex().into()],
        );
    }

    pub(super) fn wake_all(&self, f: &F<'_, 'ctx>) {
        f.call(self.libc("pthread_cond_broadcast"), &[self.batch_cv().into()]);
    }

    /// Purpose: This function gives the time now, in nanoseconds, by the
    /// clock `pthread_cond_timedwait` reads.
    pub(super) fn now_ns(&self, f: &F<'_, 'ctx>) -> IntValue<'ctx> {
        let ts = f.alloca(self.i64t().array_type(2));
        f.call(self.libc("clock_gettime"), &[f.i32(0).into(), ts.into()]);
        let s = f.load_i64(f.at_c(ts, 0));
        let ns = f.load_i64(f.at_c(ts, 8));
        f.add(f.mul(s, f.i64(1_000_000_000)), ns)
    }

    /// Purpose: This function returns `jade.infer.batch.join(ids, seq,
    /// prompt_len, state) -> int`, called with the lock held: the next token of a
    /// decode, run in a batch, as `next` answers it, or [`ALONE`] when the
    /// task must run its own step.
    pub(super) fn batch_join_fn(&self) -> FunctionValue<'ctx> {
        let (ptr, i64t) = (self.ptrt(), self.i64t());
        let params = [ptr.into(), i64t.into(), i64t.into(), i64t.into()];
        self.support("jade.infer.batch.join", Some(i64t.into()), &params, |f| {
            let cx = f.cx;
            let (ids, seq, plen) = (f.param_ptr(0), f.param_int(1), f.param_int(2));
            let state = f.param_int(3);
            let n = f.load_i64(f.at_c(ids, LEN));
            let ready = f.ne(f.load_i64(cx.infer_ready()), f.i64(0));
            let fits = f.and(f.sgt(n, f.i64(0)), f.sle(n, f.i64(cx.plan().n_ctx)));
            f.if_(f.not(f.and(ready, fits)), |f| f.ret(f.i64(ALONE)));
            let slot = f.call_int(cx.kv_slot_of_fn(), &[seq.into()]);
            f.if_(f.slt(slot, f.i64(0)), |f| f.ret(f.i64(ALONE)));
            // Only a decode: the sequence holds every token but the last.
            let held = cx.kv_get(f, slot, SeqWord::Len);
            f.if_(f.ne(held, f.sub(n, f.i64(1))), |f| f.ret(f.i64(ALONE)));
            let req = f.alloca(cx.i8t().array_type(REQ_BYTES as u32));
            f.store(f.at_c(req, REQ_SEQ), seq);
            f.store(f.at_c(req, REQ_IDS), ids);
            f.store(f.at_c(req, REQ_N), n);
            f.store(f.at_c(req, REQ_PLEN), plen);
            f.store(f.at_c(req, REQ_OUT), f.i64(ALONE));
            f.store(f.at_c(req, REQ_DONE), f.i64(0));
            f.store(f.at_c(req, REQ_STATE), state);
            let count = cx.batch_count();
            let max = cx.batch_max();
            f.while_(|f| f.sge(f.load_i64(count), f.i64(max)), |f, _| cx.cond_wait(f));
            let k = f.load_i64(count);
            f.store(f.elem(cx.ptrt(), cx.batch_queue(), k), req);
            f.store(count, f.add(k, f.i64(1)));
            // It is generating a reply: later gathers wait for it.
            let mark = cx.kv_word(f, slot, BATCH);
            f.if_(f.eq(f.load_i64(mark), f.i64(0)), |f| f.store(mark, f.i64(1)));
            cx.wake_all(f);
            let leader = cx.infer_global("jade.infer.batch.leader", Slot::Word(0));
            f.while_(
                |f| f.eq(f.load_i64(f.at_c(req, REQ_DONE)), f.i64(0)),
                |f, _| {
                    f.if_else(
                        f.eq(f.load_i64(leader), f.i64(0)),
                        |f| {
                            f.store(leader, f.i64(1));
                            cx.batch_let_in(f);
                            f.call(cx.batch_lead_fn(), &[]);
                            f.store(leader, f.i64(0));
                            cx.wake_all(f);
                            f.if_(f.err_pending(), |f| f.ret(f.i64(0)));
                        },
                        |f| cx.cond_wait(f),
                    );
                },
            );
            f.ret(f.load_i64(f.at_c(req, REQ_OUT)));
        })
    }

    /// Purpose: This function lets in a task waiting for the model's lock
    /// before the leader runs its batch: a prompt to read, whose sequence
    /// then joins the batches, or a decode about to post. The lock goes to
    /// whoever takes it first, and a task that just had its token comes
    /// back for the next before a waiting one wakes, so without this the
    /// first reply would run to its end alone.
    fn batch_let_in(&self, f: &F<'_, 'ctx>) {
        let waiting = self.infer_global("jade.infer.lock_waiters", Slot::Word(0));
        f.if_(f.sgt(f.atomic_add(waiting, 0), f.i64(0)), |f| {
            self.batch_wait_for(f, WAIT_MIN_NS);
        });
    }

    /// Purpose: This function gives the model's lock back until another task
    /// wakes the waiting ones, or for `ns` nanoseconds.
    pub(super) fn batch_wait_for(&self, f: &F<'_, 'ctx>, ns: i64) {
        let end = f.add(self.now_ns(f), f.i64(ns));
        let ts = f.alloca(self.i64t().array_type(2));
        f.store(f.at_c(ts, 0), f.sdiv(end, f.i64(1_000_000_000)));
        f.store(f.at_c(ts, 8), f.srem(end, f.i64(1_000_000_000)));
        f.call(
            self.libc("pthread_cond_timedwait"),
            &[self.batch_cv().into(), self.infer_mutex().into(), ts.into()],
        );
    }

    /// Purpose: This function gives how many sequences are generating a
    /// reply: the ones a gather waits for.
    fn batch_decoding(&self, f: &F<'_, 'ctx>) -> IntValue<'ctx> {
        let n = f.var(f.i64(0));
        f.for_range(f.i64(0), f.i64(SEQS), |f, s, _| {
            f.if_(f.sgt(f.load_i64(self.kv_word(f, s, BATCH)), f.i64(0)), |f| {
                f.store(n, f.add(f.load_i64(n), f.i64(1)));
            });
        });
        f.load_i64(n)
    }

    /// Purpose: This function gives how many of the program's other replies
    /// are known to be going on: those a batch waits for, and the tasks waiting
    /// for the model's lock.
    pub(super) fn replies_going(&self, f: &F<'_, 'ctx>) -> IntValue<'ctx> {
        let waiting = self.infer_global("jade.infer.lock_waiters", Slot::Word(0));
        f.add(self.batch_decoding(f), f.atomic_add(waiting, 0))
    }

    /// Purpose: This function returns `jade.infer.batch.lead()`, which the
    /// leader runs with the lock held: it gathers the queue, takes up to a
    /// batch of it and runs the batch.
    fn batch_lead_fn(&self) -> FunctionValue<'ctx> {
        self.support("jade.infer.batch.lead", None, &[], |f| {
            let cx = f.cx;
            let max = cx.batch_max();
            let (count, queue) = (cx.batch_count(), cx.batch_queue());
            let last = cx.infer_global("jade.infer.batch.step_ns", Slot::Word(0));
            // Wait for every sequence generating a reply, up to a batch, but no
            // longer than a quarter of the last batch step.
            let want = cx.batch_decoding(f);
            let want = f.select_int(f.slt(want, f.i64(max)), want, f.i64(max));
            f.if_(f.slt(f.load_i64(count), want), |f| {
                let wait = f.sdiv(f.load_i64(last), f.i64(4));
                let wait = f.select_int(f.slt(wait, f.i64(WAIT_MIN_NS)), f.i64(WAIT_MIN_NS), wait);
                let wait = f.select_int(f.sgt(wait, f.i64(WAIT_MAX_NS)), f.i64(WAIT_MAX_NS), wait);
                let end = f.add(cx.now_ns(f), wait);
                let ts = f.alloca(cx.i64t().array_type(2));
                f.store(f.at_c(ts, 0), f.sdiv(end, f.i64(1_000_000_000)));
                f.store(f.at_c(ts, 8), f.srem(end, f.i64(1_000_000_000)));
                f.while_(
                    |f| f.slt(f.load_i64(count), want),
                    |f, done| {
                        let rc = f.call_int(
                            cx.libc("pthread_cond_timedwait"),
                            &[cx.batch_cv().into(), cx.infer_mutex().into(), ts.into()],
                        );
                        f.if_(f.ne(rc, f.i32(0)), |f| f.br(done));
                    },
                );
            });
            // The batch: the queue's first `take` requests; the rest move up.
            let have = f.load_i64(count);
            let take = f.select_int(f.slt(have, f.i64(max)), have, f.i64(max));
            let taken = f.alloca(cx.ptrt().array_type(BATCH_MAX as u32));
            let ptr = cx.ptrt();
            f.for_range(f.i64(0), take, |f, i, _| {
                f.store(f.elem(ptr, taken, i), f.load_ptr(f.elem(ptr, queue, i)));
            });
            f.for_range(take, have, |f, i, _| {
                let r = f.load_ptr(f.elem(ptr, queue, i));
                f.store(f.elem(ptr, queue, f.sub(i, take)), r);
            });
            f.store(count, f.sub(have, take));
            cx.wake_all(f);
            // A sequence that did not come back in time stops being waited
            // for until it next posts; the ones still queued are waited for.
            f.for_range(f.i64(0), f.i64(SEQS), |f, s, _| {
                f.store(cx.kv_word(f, s, BATCH), f.i64(0));
            });
            f.for_range(f.i64(0), f.load_i64(count), |f, i, _| {
                let r = f.load_ptr(f.elem(ptr, queue, i));
                let slot = f.call_int(cx.kv_slot_of_fn(), &[f.load_i64(f.at_c(r, REQ_SEQ)).into()]);
                f.if_(f.sge(slot, f.i64(0)), |f| f.store(cx.kv_word(f, slot, BATCH), f.i64(1)));
            });
            // A turn on the model's instance, which other programs may share.
            cx.infer_turn_begin(f);
            let t0 = cx.now_ns(f);
            f.call(cx.batch_run_fn(), &[taken.into(), take.into()]);
            f.store(last, f.sub(cx.now_ns(f), t0));
            cx.infer_turn_end(f);
            f.ret_void();
        })
    }

    /// Purpose: This function returns `jade.infer.batch.run(reqs, k)`: it
    /// runs the `k` requests at `reqs` as one batch and answers each. A
    /// request whose sequence was taken back, or whose cells another took
    /// while it waited, or that a page could not be found for, is answered
    /// [`ALONE`] and runs its own step.
    fn batch_run_fn(&self) -> FunctionValue<'ctx> {
        let (ptr, i64t) = (self.ptrt(), self.i64t());
        self.support("jade.infer.batch.run", None, &[ptr.into(), i64t.into()], |f| {
            let cx = f.cx;
            let p = cx.plan().clone();
            let (reqs, k) = (f.param_ptr(0), f.param_int(1));
            let [b_ids, b_slots, b_pos] = cx.batch_inputs();
            // Each member's request, by its place in the batch.
            let members = f.alloca(ptr.array_type(BATCH_MAX as u32));
            let req = |f: &F<'_, 'ctx>, i: IntValue<'ctx>| f.load_ptr(f.elem(ptr, reqs, i));
            let answer = |f: &F<'_, 'ctx>, r: PointerValue<'ctx>, v: IntValue<'ctx>| {
                f.store(f.at_c(r, REQ_OUT), v);
                f.store(f.at_c(r, REQ_DONE), f.i64(1));
            };
            // Mark every member first, so that making room for one never
            // takes another's pages. A sequence two tasks posted runs once.
            f.for_range(f.i64(0), k, |f, i, _| {
                let r = req(f, i);
                let slot = f.call_int(cx.kv_slot_of_fn(), &[f.load_i64(f.at_c(r, REQ_SEQ)).into()]);
                f.if_else(
                    f.slt(slot, f.i64(0)),
                    |f| answer(f, r, f.i64(ALONE)),
                    |f| {
                        let mark = cx.kv_word(f, slot, BATCH);
                        f.if_else(
                            f.eq(f.load_i64(mark), f.i64(IN_BATCH)),
                            |f| answer(f, r, f.i64(ALONE)),
                            |f| f.store(mark, f.i64(IN_BATCH)),
                        );
                    },
                );
            });
            // Each member's cell: its sequence must still hold every token but
            // the last, with a page for the last.
            let m = f.var(f.i64(0));
            f.for_range(f.i64(0), k, |f, i, _| {
                let r = req(f, i);
                f.if_(f.eq(f.load_i64(f.at_c(r, REQ_DONE)), f.i64(0)), |f| {
                    let seq = f.load_i64(f.at_c(r, REQ_SEQ));
                    let slot = f.call_int(cx.kv_slot_of_fn(), &[seq.into()]);
                    let n = f.load_i64(f.at_c(r, REQ_N));
                    let data = f.load_ptr(f.at_c(f.load_ptr(f.at_c(r, REQ_IDS)), ARR_DATA));
                    cx.kv_set(f, slot, SeqWord::Last, cx.kv_tick(f));
                    let from = cx.claim(f, seq, slot, data, n);
                    let held = f.eq(from, f.sub(n, f.i64(1)));
                    let ok = f.var(f.and(held, cx.rs_starts_own(f, seq)));
                    if p.gpu == Gpu::Nvidia && p.spill.is_some() {
                        f.if_(f.ne(f.load_i64(ok), f.i64(0)), |f| {
                            let hi = cx.kv_hi(f, slot, n);
                            let rc = f.call_int(cx.cu_commit_fn(), &[hi.into()]);
                            f.store(ok, f.eq(rc, f.i64(0)));
                        });
                    }
                    f.if_else(
                        f.eq(f.load_i64(ok), f.i64(0)),
                        |f| {
                            f.store(cx.kv_word(f, slot, BATCH), f.i64(0));
                            answer(f, r, f.i64(ALONE));
                        },
                        |f| {
                            let at = f.sub(n, f.i64(1));
                            let id = f.load_i64(f.elem(i64t, data, at));
                            f.store(f.elem(i64t, cx.kv_ids(), cx.kv_phys(f, slot, at)), id);
                            let j = f.load_i64(m);
                            cx.rs_begin(f, seq, j);
                            f.store(f.elem(i64t, b_ids, j), id);
                            f.store(f.elem(i64t, b_slots, j), slot);
                            f.store(f.elem(i64t, b_pos, j), at);
                            f.store(f.elem(ptr, members, j), r);
                            f.store(m, f.add(j, f.i64(1)));
                        },
                    );
                });
            });
            let m = f.load_i64(m);
            // The members' tokens, by row of the step's logits.
            let tokens = f.alloca(i64t.array_type(BATCH_MAX as u32));
            // The leader raises; every member runs its own step again.
            let failed = |f: &F<'_, 'ctx>| {
                f.for_range(f.i64(0), m, |f, j, _| {
                    let r = f.load_ptr(f.elem(ptr, members, j));
                    let slot = f.load_i64(f.elem(i64t, b_slots, j));
                    f.store(cx.kv_word(f, slot, BATCH), f.i64(0));
                    answer(f, r, f.i64(ALONE));
                });
                f.ret_void();
            };
            // One step for every member, on NVIDIA; elsewhere, and for a batch
            // of one, a step each.
            let together = match p.gpu {
                Gpu::Nvidia => f.sgt(m, f.i64(1)),
                Gpu::Scripted | Gpu::Apple => f.bool(false),
            };
            f.if_else(
                together,
                |f| {
                    let states = cx.cu_states(f);
                    f.for_range(f.i64(0), m, |f, j, _| {
                        let r = f.load_ptr(f.elem(ptr, members, j));
                        f.store(f.elem(i64t, states, j), f.load_i64(f.at_c(r, REQ_STATE)));
                    });
                    let step = cx.cu_batch_step_fn();
                    f.call(step, &[f.null().into(), m.into(), f.i64(0).into()]);
                    f.if_(f.err_pending(), failed);
                    f.for_range(f.i64(0), m, |f, j, _| {
                        let r = f.load_ptr(f.elem(ptr, members, j));
                        let state = f.load_i64(f.at_c(r, REQ_STATE));
                        let next = f.call_int(cx.infer_pick_fn(), &[j.into(), state.into()]);
                        f.store(f.elem(i64t, tokens, j), next);
                    });
                },
                |f| {
                    f.for_range(f.i64(0), m, |f, j, _| {
                        let r = f.load_ptr(f.elem(ptr, members, j));
                        let slot = f.load_i64(f.elem(i64t, b_slots, j));
                        f.store(cx.kv_slot(), slot);
                        f.store(cx.rs_member(), j);
                        if p.gpu == Gpu::Scripted {
                            let plen = f.load_i64(f.at_c(r, REQ_PLEN));
                            f.store(cx.infer_global("jade.infer.prompt_len", Slot::Word(0)), plen);
                        }
                        let first = f.elem(i64t, b_ids, j);
                        let pos = f.load_i64(f.elem(i64t, b_pos, j));
                        let state = f.load_i64(f.at_c(r, REQ_STATE));
                        match p.gpu {
                            Gpu::Nvidia => f.store(cx.cu_states(f), state),
                            Gpu::Apple => f.store(cx.mtl_state(), state),
                            Gpu::Scripted => {}
                        }
                        f.call(cx.gpu_step_fn(), &[first.into(), f.i64(1).into(), pos.into()]);
                        f.if_(f.err_pending(), failed);
                        let pick = cx.infer_pick_fn();
                        let next = f.call_int(pick, &[f.i64(0).into(), state.into()]);
                        f.store(f.elem(i64t, tokens, j), next);
                    });
                },
            );
            // `dovata::kv`'s functions act on the last member.
            f.if_(f.sgt(m, f.i64(0)), |f| {
                let last = f.load_ptr(f.elem(ptr, members, f.sub(m, f.i64(1))));
                f.store(cx.kv_current(), f.load_i64(f.at_c(last, REQ_SEQ)));
            });
            f.if_(f.sgt(m, f.i64(1)), |f| {
                let at = cx.batch_tokens();
                f.store(at, f.add(f.load_i64(at), m));
            });
            let read = cx.infer_global("jade.infer.kv.read", Slot::Word(0));
            f.store(read, f.add(f.load_i64(read), m));
            f.for_range(f.i64(0), m, |f, j, _| {
                let r = f.load_ptr(f.elem(ptr, members, j));
                let slot = f.load_i64(f.elem(i64t, b_slots, j));
                let n = f.load_i64(f.at_c(r, REQ_N));
                f.if_(f.sge(cx.kv_get(f, slot, SeqWord::Pure), f.sub(n, f.i64(1))), |f| {
                    cx.kv_set(f, slot, SeqWord::Pure, n);
                });
                cx.kv_set(f, slot, SeqWord::Len, n);
                let ids = f.load_ptr(f.at_c(f.load_ptr(f.at_c(r, REQ_IDS)), ARR_DATA));
                cx.rs_done(f, j, ids, f.sub(n, f.i64(1)), n);
                let next = f.load_i64(f.elem(i64t, tokens, j));
                let mut stop = f.slt(next, f.i64(0));
                for s in &p.stops {
                    stop = f.or(stop, f.eq(next, f.i64(*s)));
                }
                // A reply that stops is no longer waited for.
                f.store(cx.kv_word(f, slot, BATCH), f.select_int(stop, f.i64(0), f.i64(1)));
                answer(f, r, f.select_int(stop, f.i64(-1), next));
            });
            f.ret_void();
        })
    }
}
