//! The rows of recurrent state of a model with Mamba layers, on the host. See
//! design/recurrent-state.md.
//!
//! A row stands for every token a sequence has read and cannot be cut back to
//! an earlier one, so a sequence starts only where a row was left. The table
//! here says which ids each row has read. A prompt starts from the row that
//! has read the most of it, as far as its KV pages reach too. A sequence goes
//! on in its own row in place; from any other row it reads that one and writes
//! one of its own, so the first stays as it was.
//!
//! A prompt stops at its last whole KV page and goes on in another row. The
//! one it leaves, while there are rows to spare, is a saved state: the pinned prefix, a reply asked for again
//! and a conversation whose last reply was edited all start from one.
//!
//! A row is large, so there are few: one for each reply of the largest batch
//! and some to spare. A prompt that finds a reply going on in every row waits
//! for one to end, since taking a row back makes its reply read every token
//! again. It waits only while the model works: a program may hold one reply
//! open until another has ended, and then the row used least recently is taken.

use inkwell::values::{FunctionValue, IntValue, PointerValue};

use super::batch::BATCH_MAX;
use super::pages::{BATCH, IN_BATCH, LIVE, STATE};
use crate::codegen::libcache::shared::Slot;
use crate::codegen::{Cx, F};

/// What taking back the row of a reply going on costs over another's: more
/// than any tick.
const LIVE_COST: i64 = 1 << 40;

/// How long, in nanoseconds, the model must do nothing before a waiting prompt
/// takes a row or pages from a reply.
pub(super) const IDLE_NS: i64 = 100_000_000;

impl<'ctx> Cx<'ctx> {
    /// Purpose: This function gives how many rows of state the model has, 0
    /// for a model without Mamba layers.
    pub(super) fn rs_rows(&self) -> i64 {
        self.plan().states.map_or(0, |s| s.rows)
    }

    /// Purpose: This function returns how many ids row `row` has read, 0 for
    /// a row that holds nothing.
    fn rs_len(&self, f: &F<'_, 'ctx>, row: IntValue<'ctx>) -> PointerValue<'ctx> {
        let g = self.infer_global("jade.infer.rs.len", Slot::Words(self.rs_rows() as u32));
        f.elem(self.i64t(), g, row)
    }

    /// Purpose: This function returns the handle of the sequence that goes on
    /// in row `row`, 0 for a saved state.
    fn rs_owner(&self, f: &F<'_, 'ctx>, row: IntValue<'ctx>) -> PointerValue<'ctx> {
        let g = self.infer_global("jade.infer.rs.owner", Slot::Words(self.rs_rows() as u32));
        f.elem(self.i64t(), g, row)
    }

    /// Purpose: This function returns the tick row `row` was last read or
    /// written at.
    fn rs_last(&self, f: &F<'_, 'ctx>, row: IntValue<'ctx>) -> PointerValue<'ctx> {
        let g = self.infer_global("jade.infer.rs.last", Slot::Words(self.rs_rows() as u32));
        f.elem(self.i64t(), g, row)
    }

    /// Purpose: This function returns 1 while row `row`'s sequence is in the
    /// middle of a reply, else 0.
    fn rs_busy(&self, f: &F<'_, 'ctx>, row: IntValue<'ctx>) -> PointerValue<'ctx> {
        let g = self.infer_global("jade.infer.rs.busy", Slot::Words(self.rs_rows() as u32));
        f.elem(self.i64t(), g, row)
    }

    /// Purpose: This function returns the ids row `row` has read, in order.
    pub(super) fn rs_ids(&self, f: &F<'_, 'ctx>, row: IntValue<'ctx>) -> PointerValue<'ctx> {
        let n_ctx = self.plan().n_ctx;
        let words = (self.rs_rows() * n_ctx) as u32;
        let g = self.infer_global("jade.infer.rs.ids", Slot::Words(words));
        f.elem(self.i64t(), g, f.mul(row, f.i64(n_ctx)))
    }

    /// Purpose: This function returns the rows the next step reads and writes,
    /// one of each for every member of a batch, the first for a prompt.
    pub(super) fn rs_step_rows(&self) -> [PointerValue<'ctx>; 2] {
        let w = Slot::Words(BATCH_MAX as u32);
        [self.infer_global("jade.infer.rs.from", w), self.infer_global("jade.infer.rs.to", w)]
    }

    /// Purpose: This function returns which of [`Cx::rs_step_rows`] a step of one
    /// sequence runs on: 0, or its member's of a batch run one at a time.
    pub(super) fn rs_member(&self) -> PointerValue<'ctx> {
        self.infer_global("jade.infer.rs.member", Slot::Word(0))
    }

    /// Purpose: This function returns the row the last claim starts from, -1
    /// for a sequence that starts from nothing.
    fn rs_start(&self) -> PointerValue<'ctx> {
        self.infer_global("jade.infer.rs.start", Slot::Word(-1))
    }

    /// Purpose: This function returns `jade.infer.rs.best(handle, ids, most)
    /// -> row`: the row that has read the most of `ids`, at most `most` of
    /// them and nothing else, or -1. Of two alike, the sequence's own.
    fn rs_best_fn(&self) -> FunctionValue<'ctx> {
        let (ptr, i64t) = (self.ptrt(), self.i64t());
        let params = [i64t.into(), ptr.into(), i64t.into()];
        self.support("jade.infer.rs.best", Some(i64t.into()), &params, |f| {
            let cx = f.cx;
            let (handle, data, most) = (f.param_int(0), f.param_ptr(1), f.param_int(2));
            let best = f.var(f.i64(-1));
            let best_len = f.var(f.i64(0));
            f.for_range(f.i64(0), f.i64(cx.rs_rows()), |f, row, _| {
                let len = f.load_i64(cx.rs_len(f, row));
                let own = f.eq(f.load_i64(cx.rs_owner(f, row)), handle);
                let held = f.load_i64(best_len);
                let better = f.or(f.sgt(len, held), f.and(own, f.eq(len, held)));
                let fits = f.and(f.sgt(len, f.i64(0)), f.sle(len, most));
                f.if_(f.and(better, fits), |f| {
                    let ids = cx.rs_ids(f, row);
                    let same = f.var(f.i64(1));
                    f.for_range(f.i64(0), len, |f, i, done| {
                        let a = f.load_i64(f.elem(i64t, data, i));
                        let b = f.load_i64(f.elem(i64t, ids, i));
                        f.if_(f.ne(a, b), |f| {
                            f.store(same, f.i64(0));
                            f.br(done);
                        });
                    });
                    f.if_(f.ne(f.load_i64(same), f.i64(0)), |f| {
                        f.store(best, row);
                        f.store(best_len, len);
                    });
                });
            });
            f.ret(f.load_i64(best));
        })
    }

    /// Purpose: This function returns `jade.infer.rs.claim(handle, slot, ids, n)
    /// -> int`: as `jade.infer.kv.claim`, where the sequence must start
    /// working out `ids`, with a row of state that has read exactly the ids
    /// before it. It leaves the row in `jade.infer.rs.start`.
    ///
    /// The two caches give up cells by different rules, so it asks each in turn
    /// for no more than the other gave, down to nothing at worst.
    fn rs_claim_fn(&self) -> FunctionValue<'ctx> {
        let (ptr, i64t) = (self.ptrt(), self.i64t());
        let params = [i64t.into(), i64t.into(), ptr.into(), i64t.into()];
        self.support("jade.infer.rs.claim", Some(i64t.into()), &params, |f| {
            let cx = f.cx;
            let (handle, slot) = (f.param_int(0), f.param_int(1));
            let (data, n) = (f.param_ptr(2), f.param_int(3));
            let most = f.var(f.sub(n, f.i64(1)));
            f.while_(
                |f| f.bool(true),
                |f, _| {
                    let ask = [handle.into(), data.into(), f.load_i64(most).into()];
                    let row = f.call_int(cx.rs_best_fn(), &ask);
                    let len = f.var(f.i64(0));
                    f.if_(f.sge(row, f.i64(0)), |f| {
                        f.store(len, f.load_i64(cx.rs_len(f, row)));
                    });
                    let len = f.load_i64(len);
                    let ask = [slot.into(), data.into(), n.into(), len.into()];
                    let from = f.call_int(cx.kv_claim_fn(), &ask);
                    f.if_(f.or(f.slt(from, f.i64(0)), f.eq(from, len)), |f| {
                        f.store(cx.rs_start(), row);
                        f.ret(from);
                    });
                    f.store(most, from);
                },
            );
            f.b.build_unreachable().expect("positioned");
        })
    }

    /// Purpose: This function gives where sequence `slot` must start working
    /// out `ids`, its first `n` ids, or -1 when the pool could not give a
    /// page: `jade.infer.kv.claim`, or for a model with Mamba layers
    /// `jade.infer.rs.claim`.
    pub(super) fn claim(
        &self,
        f: &F<'_, 'ctx>,
        handle: IntValue<'ctx>,
        slot: IntValue<'ctx>,
        ids: PointerValue<'ctx>,
        n: IntValue<'ctx>,
    ) -> IntValue<'ctx> {
        if self.rs_rows() > 0 {
            let args = [handle.into(), slot.into(), ids.into(), n.into()];
            return f.call_int(self.rs_claim_fn(), &args);
        }
        let most = f.sub(n, f.i64(1));
        f.call_int(self.kv_claim_fn(), &[slot.into(), ids.into(), n.into(), most.into()])
    }

    /// Purpose: This function returns `jade.infer.rs.spare(handle, keep) -> int`:
    /// 1 when the sequence can have a row other than `keep` without taking one
    /// from a reply, else 0.
    fn rs_spare_fn(&self) -> FunctionValue<'ctx> {
        let i64t = self.i64t();
        let params = [i64t.into(), i64t.into()];
        self.support("jade.infer.rs.spare", Some(i64t.into()), &params, |f| {
            let cx = f.cx;
            let (handle, keep) = (f.param_int(0), f.param_int(1));
            f.for_range(f.i64(0), f.i64(cx.rs_rows()), |f, row, _| {
                if cx.plan().grows.is_some() {
                    // The rows before this one are all taken, and it has no memory
                    // yet: there is one to spare if it gets some.
                    let have = f.load_i64(cx.grown_states());
                    f.if_(f.sge(row, have), |f| {
                        let to = f.add(have, f.i64(1));
                        f.ret(cx.grow(f, f.load_i64(cx.grown_cells()), to));
                    });
                }
                f.if_(f.ne(row, keep), |f| {
                    let owner = f.load_i64(cx.rs_owner(f, row));
                    let empty = f.eq(f.load_i64(cx.rs_len(f, row)), f.i64(0));
                    let idle = f.eq(f.load_i64(cx.rs_busy(f, row)), f.i64(0));
                    let free = f.or(f.or(empty, idle), f.eq(owner, handle));
                    f.if_(free, |f| f.ret(f.i64(1)));
                    let slot = f.call_int(cx.kv_slot_of_fn(), &[owner.into()]);
                    f.if_(f.slt(slot, f.i64(0)), |f| f.ret(f.i64(1)));
                    let live = f.eq(f.load_i64(cx.kv_word(f, slot, STATE)), f.i64(LIVE));
                    f.if_(f.not(live), |f| f.ret(f.i64(1)));
                });
            });
            f.ret(f.i64(0));
        })
    }

    /// Purpose: This function waits until sequence `handle` can have a row
    /// without taking one from a reply, or until the model has done nothing for
    /// [`IDLE_NS`]. Called with the model's lock held, which waiting gives
    /// back, and before the turn on the instance.
    pub(super) fn rs_wait(&self, f: &F<'_, 'ctx>, handle: IntValue<'ctx>) {
        if self.rs_rows() == 0 {
            return;
        }
        let read = self.infer_global("jade.infer.kv.read", Slot::Word(0));
        let full = |f: &F<'_, 'ctx>| {
            let spare = f.call_int(self.rs_spare_fn(), &[handle.into(), f.i64(-1).into()]);
            f.eq(spare, f.i64(0))
        };
        // The tokens read and the time when the model last did something.
        let (seen, since) = (f.var(f.load_i64(read)), f.var(self.now_ns(f)));
        f.while_(full, |f, done| {
            self.batch_wait_for(f, IDLE_NS);
            let (total, now) = (f.load_i64(read), self.now_ns(f));
            f.if_else(
                f.ne(total, f.load_i64(seen)),
                |f| {
                    f.store(seen, total);
                    f.store(since, now);
                },
                |f| {
                    let idle = f.sub(now, f.load_i64(since));
                    f.if_(f.sge(idle, f.i64(IDLE_NS)), |f| f.br(done));
                },
            );
        });
    }

    /// Purpose: This function records that sequence `handle`'s reply is over,
    /// so its row can be taken, and wakes the prompts waiting for one.
    pub(super) fn rs_rest(&self, f: &F<'_, 'ctx>, handle: IntValue<'ctx>) {
        if self.rs_rows() == 0 {
            return;
        }
        f.for_range(f.i64(0), f.i64(self.rs_rows()), |f, row, _| {
            f.if_(f.eq(f.load_i64(self.rs_owner(f, row)), handle), |f| {
                f.store(self.rs_busy(f, row), f.i64(0));
            });
        });
        self.wake_all(f);
    }

    /// Purpose: This function returns `jade.infer.rs.take(handle, keep) ->
    /// row`: a row for the sequence to write, whatever it held forgotten: one
    /// that holds nothing first, else the one used least recently that no reply
    /// is going on in, else a reply's, which must then read its tokens again. Never `keep`,
    /// nor the row of a member of the batch being run; there are more rows
    /// than members.
    fn rs_take_fn(&self) -> FunctionValue<'ctx> {
        let i64t = self.i64t();
        let params = [i64t.into(), i64t.into()];
        self.support("jade.infer.rs.take", Some(i64t.into()), &params, |f| {
            let cx = f.cx;
            let (handle, keep) = (f.param_int(0), f.param_int(1));
            let pick = f.var(f.i64(-1));
            let least = f.var(f.i64(i64::MAX));
            // The row it wrote before, if any, is a saved state from here on.
            f.for_range(f.i64(0), f.i64(cx.rs_rows()), |f, row, _| {
                let owner = cx.rs_owner(f, row);
                f.if_(f.eq(f.load_i64(owner), handle), |f| f.store(owner, f.i64(0)));
            });
            f.for_range(f.i64(0), f.i64(cx.rs_rows()), |f, row, _| {
                let cost = f.var(f.i64(0));
                f.if_(f.sgt(f.load_i64(cx.rs_len(f, row)), f.i64(0)), |f| {
                    f.store(cost, f.add(f.load_i64(cx.rs_last(f, row)), f.i64(1)));
                    let owner = f.load_i64(cx.rs_owner(f, row));
                    let slot = f.call_int(cx.kv_slot_of_fn(), &[owner.into()]);
                    f.if_(f.sge(slot, f.i64(0)), |f| {
                        let live = f.eq(f.load_i64(cx.kv_word(f, slot, STATE)), f.i64(LIVE));
                        let busy = f.ne(f.load_i64(cx.rs_busy(f, row)), f.i64(0));
                        f.if_(f.and(live, busy), |f| {
                            f.store(cost, f.add(f.load_i64(cost), f.i64(LIVE_COST)));
                        });
                        let runs = f.eq(f.load_i64(cx.kv_word(f, slot, BATCH)), f.i64(IN_BATCH));
                        f.if_(runs, |f| f.store(cost, f.i64(i64::MAX)));
                    });
                });
                f.if_(f.eq(row, keep), |f| f.store(cost, f.i64(i64::MAX)));
                if cx.plan().grows.is_some() {
                    let no_memory = f.sge(row, f.load_i64(cx.grown_states()));
                    f.if_(no_memory, |f| f.store(cost, f.i64(i64::MAX)));
                }
                f.if_(f.slt(f.load_i64(cost), f.load_i64(least)), |f| {
                    f.store(least, f.load_i64(cost));
                    f.store(pick, row);
                });
            });
            let row = f.load_i64(pick);
            f.if_(f.slt(row, f.i64(0)), |f| f.fail("every row of the model's state is in use"));
            f.store(cx.rs_len(f, row), f.i64(0));
            f.store(cx.rs_owner(f, row), handle);
            f.store(cx.rs_busy(f, row), f.i64(1));
            f.ret(row);
        })
    }

    /// Purpose: This function readies the rows of a step that goes on from
    /// the last claim, as member `j`: the claim's row and the one the
    /// sequence writes, its own when it starts from it. The written one holds
    /// nothing until [`Cx::rs_done`], so a step that fails leaves no state
    /// that is not what the table says.
    pub(super) fn rs_begin(&self, f: &F<'_, 'ctx>, handle: IntValue<'ctx>, j: IntValue<'ctx>) {
        if self.rs_rows() == 0 {
            return;
        }
        let start = f.load_i64(self.rs_start());
        let own = f.var(f.i64(0));
        f.if_(f.sge(start, f.i64(0)), |f| {
            f.store(self.rs_last(f, start), self.kv_tick(f));
            let mine = f.eq(f.load_i64(self.rs_owner(f, start)), handle);
            f.store(own, f.zext(mine, self.i64t()));
        });
        let to = f.var(start);
        f.if_(f.eq(f.load_i64(own), f.i64(0)), |f| {
            f.store(to, f.call_int(self.rs_take_fn(), &[handle.into(), start.into()]));
        });
        let to = f.load_i64(to);
        f.store(self.rs_len(f, to), f.i64(0));
        f.store(self.rs_busy(f, to), f.i64(1));
        let [from_at, to_at] = self.rs_step_rows();
        f.store(f.elem(self.i64t(), from_at, j), start);
        f.store(f.elem(self.i64t(), to_at, j), to);
    }

    /// Purpose: This function gives whether the last claim starts from the
    /// sequence's own row, which a batch needs: another member may be writing
    /// any other.
    pub(super) fn rs_starts_own(&self, f: &F<'_, 'ctx>, handle: IntValue<'ctx>) -> IntValue<'ctx> {
        if self.rs_rows() == 0 {
            return f.bool(true);
        }
        let start = f.load_i64(self.rs_start());
        let row = f.select_int(f.slt(start, f.i64(0)), f.i64(0), start);
        let mine = f.eq(f.load_i64(self.rs_owner(f, row)), handle);
        f.and(f.sge(start, f.i64(0)), mine)
    }

    /// Purpose: This function makes a prompt step's next one go on from the
    /// row the last wrote, when a prompt takes more steps than one.
    pub(super) fn rs_next(&self, f: &F<'_, 'ctx>) {
        if self.rs_rows() == 0 {
            return;
        }
        let [from, to] = self.rs_step_rows();
        f.store(from, f.load_i64(to));
    }

    /// Purpose: This function records that member `j`'s row has read the first
    /// `n` of `ids`, from `from` on in the steps just run.
    pub(super) fn rs_done(
        &self,
        f: &F<'_, 'ctx>,
        j: IntValue<'ctx>,
        ids: PointerValue<'ctx>,
        from: IntValue<'ctx>,
        n: IntValue<'ctx>,
    ) {
        if self.rs_rows() == 0 {
            return;
        }
        let i64t = self.i64t();
        let [_, to_at] = self.rs_step_rows();
        let row = f.load_i64(f.elem(i64t, to_at, j));
        let held = self.rs_ids(f, row);
        f.for_range(from, n, |f, i, _| {
            f.store(f.elem(i64t, held, i), f.load_i64(f.elem(i64t, ids, i)));
        });
        f.store(self.rs_len(f, row), n);
        f.store(self.rs_last(f, row), self.kv_tick(f));
    }

    /// Purpose: This function leaves the row a prompt has written, which has
    /// read the first `n` of `ids`, as a saved state, and gives the sequence
    /// another to go on in. With no row to spare it goes on in the same one.
    pub(super) fn rs_save(
        &self,
        f: &F<'_, 'ctx>,
        handle: IntValue<'ctx>,
        ids: PointerValue<'ctx>,
        n: IntValue<'ctx>,
    ) {
        let [_, to_at] = self.rs_step_rows();
        let saved = f.load_i64(to_at);
        let spare = f.call_int(self.rs_spare_fn(), &[f.i64(0).into(), saved.into()]);
        f.if_(f.ne(spare, f.i64(0)), |f| {
            self.rs_done(f, f.i64(0), ids, f.i64(0), n);
            f.store(self.rs_owner(f, saved), f.i64(0));
            f.store(to_at, f.call_int(self.rs_take_fn(), &[handle.into(), saved.into()]));
        });
    }

    /// Purpose: This function gives sequence `handle` a row to go on from that
    /// has read the first `n` of `ids`, once the caller has put that state in it
    /// (saved.rs), and makes it the one the last claim starts from.
    pub(super) fn rs_adopt(
        &self,
        f: &F<'_, 'ctx>,
        handle: IntValue<'ctx>,
        ids: PointerValue<'ctx>,
        n: IntValue<'ctx>,
    ) -> IntValue<'ctx> {
        let row = f.call_int(self.rs_take_fn(), &[handle.into(), f.i64(-1).into()]);
        let held = self.rs_ids(f, row);
        f.memcpy(held, ids, f.mul(n, f.i64(8)));
        f.store(self.rs_len(f, row), n);
        f.store(self.rs_last(f, row), self.kv_tick(f));
        f.store(self.rs_start(), row);
        row
    }

    /// Purpose: This function gives the row that has read exactly the first `n`
    /// of `ids`, or -1.
    pub(super) fn rs_holding(
        &self,
        f: &F<'_, 'ctx>,
        ids: PointerValue<'ctx>,
        n: IntValue<'ctx>,
    ) -> IntValue<'ctx> {
        let row = f.call_int(self.rs_best_fn(), &[f.i64(-1).into(), ids.into(), n.into()]);
        let at = f.select_int(f.slt(row, f.i64(0)), f.i64(0), row);
        let exact = f.eq(f.load_i64(self.rs_len(f, at)), n);
        f.select_int(exact, row, f.i64(-1))
    }

    /// Purpose: This function forgets what every row holds, when another
    /// program used the model's instance.
    pub(super) fn rs_forget_all(&self, f: &F<'_, 'ctx>) {
        f.for_range(f.i64(0), f.i64(self.rs_rows()), |f, row, _| {
            f.store(self.rs_len(f, row), f.i64(0));
        });
    }
}
