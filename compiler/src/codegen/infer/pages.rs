//! The paged KV cache's bookkeeping, on the host: a pool of pages and a table
//! of sequences. See design/dovata-paged-kv.md.
//!
//! The cache's cells are cut into pages of [`InferPlan::page`] cells. A
//! sequence is one conversation's cache: its pages in order, so its cell `l`
//! is physical cell `pages[l / page] * page + l % page`, and how many of its
//! cells hold tokens. Positions stay logical, the sequence's own; only where
//! K and V are written, and which cells the mask lets a token see, go through
//! the table. `jade.infer.kv_ids` holds the token id of every physical cell.
//!
//! A page is shared by every sequence whose table lists it, counted in
//! `jade.infer.kv.refs`. A sequence writes only pages no other lists: a new
//! one takes whole pages from another whose ids match its own, such as the
//! pinned prefix, and writes after them. A sequence the program is done with
//! is ended, not emptied: its pages stay cached for another to take, until
//! the pool needs them.
//!
//! [`InferPlan::page`]: crate::infer::plan::InferPlan::page

use dovata::memplan::record;
use inkwell::values::{FunctionValue, IntValue, PointerValue};

use crate::codegen::libcache::shared::Slot;
use crate::codegen::{Cx, F};
use crate::infer::plan::Gpu;

/// The sequences a program's own record of the scripted model has room for,
/// and how many the record grows by: dovata's grows as programs ask, up to
/// what it has addresses for.
pub(super) const SEQS: i64 = record::START_CONVERSATIONS as i64;

/// A sequence's words before its page table, in the shared record: the 11
/// below, and the pid and start time of the program running it.
const HDR: i64 = dovata::memplan::record::CONVERSATION_HEAD as i64;
/// Word 0: 0 free, 1 live, 2 ended (its pages cached for others).
pub(super) const STATE: i64 = record::C_STATE as i64;
/// Word 1: the generation its handle carries, so a stale handle is caught.
const GEN: i64 = record::C_GEN as i64;
/// Word 2: how many of its cells hold tokens.
pub(super) const LEN: i64 = record::C_LEN as i64;
/// Word 3: how many of its first cells are pure: worked out from exactly the
/// ids before them, as cells a slide moved in place are not. Only pure pages
/// are shared.
pub(super) const PURE: i64 = record::C_PURE as i64;
/// Word 4: how many of its first cells are the pinned prefix.
const PINNED: i64 = record::C_PINNED as i64;
/// Word 5: the tick it last ran at.
pub(super) const LAST: i64 = 5;
/// Word 6: how many pages its table lists.
pub(super) const NPAGES: i64 = 6;
/// Word 7: 1 while `kv.resident` keeps it in VRAM.
pub(super) const RESIDENT: i64 = record::C_RESIDENT as i64;
/// Word 8: 1 while it is generating a reply a token a step, so a batch
/// waits for it, and [`IN_BATCH`] while it is in the batch being run
/// (batch.rs).
pub(super) const BATCH: i64 = 8;
/// Word 9: the tokens of the prompt it last started to read, until they are
/// saved (saved.rs).
pub(super) const PROMPT: i64 = 9;
/// Word 10: 1 while a reply to it is under way, from the step that reads its
/// prompt to the one that ends it.
pub(super) const REPLY: i64 = record::C_REPLY as i64;
/// Words 11 and 12: the pid and start time of the program that started it,
/// which dovata ends it for once that program is gone.
const PID: i64 = record::C_PID as i64;
const START: i64 = record::C_START as i64;
/// A reply that has run no step for this many ticks no longer counts as under way: a
/// pipe stage that stops a reply early does not say so.
const REPLY_TICKS: i64 = 1024;
/// [`BATCH`]'s value for a member of the batch being run: making room for
/// another member never moves or takes back its pages.
pub(super) const IN_BATCH: i64 = 2;

pub(super) const LIVE: i64 = record::LIVE;
pub(super) const ENDED: i64 = record::ENDED;

impl<'ctx> Cx<'ctx> {
    /// Purpose: This function gives the pages of the pool, VRAM's and RAM's;
    /// the swap file's come after them (tiers.rs).
    pub(super) fn kv_pages(&self) -> i64 {
        self.plan().pool_pages
    }

    /// Purpose: This function returns how many of the cache's first cells have
    /// memory, in a plan whose memory grows.
    pub(super) fn grown_cells(&self) -> PointerValue<'ctx> {
        let start = self.plan().grows.map_or(0, |g| g.cells);
        self.infer_global("jade.infer.grown.cells", Slot::Word(start))
    }

    /// Purpose: This function returns how many of the cells in RAM have memory,
    /// from the first there.
    pub(super) fn grown_ram(&self) -> PointerValue<'ctx> {
        self.infer_global("jade.infer.grown.ram", Slot::Word(0))
    }

    /// Purpose: This function returns how many rows of recurrent state have
    /// memory, in a plan whose memory grows.
    pub(super) fn grown_states(&self) -> PointerValue<'ctx> {
        let start = self.plan().grows.map_or(0, |g| g.states);
        self.infer_global("jade.infer.grown.states", Slot::Word(start))
    }

    /// Purpose: This function returns how many pages the sequence being claimed
    /// still needs, so the cache grows for all of them at once.
    pub(super) fn kv_wanted(&self) -> PointerValue<'ctx> {
        self.infer_global("jade.infer.kv.wanted", Slot::Word(0))
    }

    /// Purpose: This function asks for memory the replies going on will need soon,
    /// without waiting for it: a page for each and one more.
    ///
    /// The pages of conversations that are over count as free: a new page takes
    /// one of theirs first.
    fn kv_ask_ahead(&self, f: &F<'_, 'ctx>) {
        let page = self.plan().page;
        let in_vram = self.plan().vram_pages.clamp(0, self.kv_pages());
        let vram = f.load_i64(self.grown_cells());
        let ram = f.load_i64(self.grown_ram());
        let used = f.var(f.i64(0));
        f.for_range(f.i64(0), self.kv_count(f), |f, s, _| {
            let live = f.eq(f.load_i64(self.kv_word(f, s, STATE)), f.i64(LIVE));
            f.if_(live, |f| {
                let pages = f.load_i64(self.kv_word(f, s, NPAGES));
                f.store(used, f.add(f.load_i64(used), pages));
            });
        });
        let have = f.sdiv(f.add(vram, ram), f.i64(page));
        let free = f.sub(have, f.load_i64(used));
        let want = f.add(self.batch_decoding(f), f.i64(1));
        f.if_(f.slt(free, want), |f| {
            let more = f.mul(f.sub(want, free), f.i64(page));
            if self.plan().gpu == Gpu::Nvidia {
                f.call(self.cu_grow_ahead_fn(), &[more.into()]);
                return;
            }
            let most = f.i64(in_vram * page);
            let to = f.add(vram, more);
            let to = f.select_int(f.slt(to, most), to, most);
            self.grow(f, to, f.load_i64(self.grown_states()));
        });
    }

    /// Purpose: This function asks that the cache's first `cells` cells and
    /// `states` rows of state have memory, and gives whether they do, 1 or 0.
    pub(super) fn grow(
        &self,
        f: &F<'_, 'ctx>,
        cells: IntValue<'ctx>,
        states: IntValue<'ctx>,
    ) -> IntValue<'ctx> {
        let ask = match self.plan().gpu {
            Gpu::Nvidia => self.cu_grow_fn(false),
            Gpu::Scripted => self.scripted_grow_fn(),
            Gpu::Apple => return f.i64(0),
        };
        let rc = f.call_int(ask, &[cells.into(), states.into()]);
        f.zext(f.eq(rc, f.i64(0)), self.i64t())
    }

    /// Purpose: This function returns the table of sequences, in the shared
    /// record.
    fn kv_seqs(&self, f: &F<'_, 'ctx>) -> PointerValue<'ctx> {
        self.record_at(f, f.i64(self.plan().kv_record.conversations as i64))
    }

    /// Purpose: This function returns how many tables list each page, the
    /// pool's and the swap file's, in the shared record.
    pub(super) fn kv_refs(&self, f: &F<'_, 'ctx>) -> PointerValue<'ctx> {
        self.record_at(f, f.i64(self.plan().kv_record.refs as i64))
    }

    /// Purpose: This function returns the token id of every physical cell,
    /// the pool's and then the swap file's, in the shared record.
    pub(super) fn kv_ids(&self, f: &F<'_, 'ctx>) -> PointerValue<'ctx> {
        self.record_at(f, f.i64(self.plan().kv_record.ids as i64))
    }

    /// Purpose: This function returns the program's own word for sequence
    /// `slot`'s place in its batches ([`BATCH`]): which of a program's tasks wait
    /// for a batch is the program's alone, so it is not in the shared record.
    fn kv_batch_word(&self, f: &F<'_, 'ctx>, slot: IntValue<'ctx>) -> PointerValue<'ctx> {
        f.elem(self.i64t(), f.load_ptr(self.infer_global("jade.infer.kv.batch", Slot::Ptr)), slot)
    }

    /// Purpose: This function gives how many sequences the shared record has
    /// memory for now, which grows as programs ask.
    pub(super) fn kv_count(&self, f: &F<'_, 'ctx>) -> IntValue<'ctx> {
        f.load_i64(self.record_header(f, record::H_CONVERSATIONS))
    }

    /// Purpose: This function returns the slot of the sequence a step runs on,
    /// which the step's inputs read.
    pub(super) fn kv_slot(&self) -> PointerValue<'ctx> {
        self.infer_global("jade.infer.kv.slot", Slot::Word(0))
    }

    /// Purpose: This function returns the handle of the sequence that ran
    /// last, which `dovata::kv`'s functions act on.
    pub(super) fn kv_current(&self) -> PointerValue<'ctx> {
        self.infer_global("jade.infer.kv.current", Slot::Word(0))
    }

    /// Purpose: This function returns the handle of the sequence holding the
    /// pinned prefix, 0 for none.
    pub(super) fn kv_pin(&self) -> PointerValue<'ctx> {
        self.infer_global("jade.infer.kv.pin", Slot::Word(0))
    }

    /// Purpose: This function returns word `k` of sequence `slot`.
    pub(super) fn kv_word(
        &self,
        f: &F<'_, 'ctx>,
        slot: IntValue<'ctx>,
        k: i64,
    ) -> PointerValue<'ctx> {
        if k == BATCH {
            return self.kv_batch_word(f, slot);
        }
        let at = f.add(f.mul(slot, f.i64(HDR + self.kv_pages())), f.i64(k));
        f.elem(self.i64t(), self.kv_seqs(f), at)
    }

    /// Purpose: This function returns entry `i` of sequence `slot`'s table.
    pub(super) fn kv_page_at(
        &self,
        f: &F<'_, 'ctx>,
        slot: IntValue<'ctx>,
        i: IntValue<'ctx>,
    ) -> PointerValue<'ctx> {
        let at = f.add(f.mul(slot, f.i64(HDR + self.kv_pages())), f.add(i, f.i64(HDR)));
        f.elem(self.i64t(), self.kv_seqs(f), at)
    }

    /// Purpose: This function returns the physical cell of sequence `slot`'s
    /// cell `l`.
    pub(super) fn kv_phys(
        &self,
        f: &F<'_, 'ctx>,
        slot: IntValue<'ctx>,
        l: IntValue<'ctx>,
    ) -> IntValue<'ctx> {
        let page = self.plan().page;
        let pg = f.load_i64(self.kv_page_at(f, slot, f.udiv(l, f.i64(page))));
        f.add(f.mul(pg, f.i64(page)), f.urem(l, f.i64(page)))
    }

    /// Purpose: This function returns `jade.infer.kv.slot_of(handle) -> int`:
    /// the handle's slot, or -1 when it names no live or ended sequence.
    pub(super) fn kv_slot_of_fn(&self) -> FunctionValue<'ctx> {
        let i64t = self.i64t();
        self.support("jade.infer.kv.slot_of", Some(i64t.into()), &[i64t.into()], |f| {
            let cx = f.cx;
            let h = f.param_int(0);
            f.if_(f.sle(h, f.i64(0)), |f| f.ret(f.i64(-1)));
            // A handle is its generation above its slot plus one.
            let slot = f.sub(f.and(h, f.i64(0xffff_ffff)), f.i64(1));
            let generation = f.b.build_right_shift(h, f.i64(32), false, "").expect("positioned");
            let outside = f.or(f.slt(slot, f.i64(0)), f.sge(slot, cx.kv_count(f)));
            f.if_(outside, |f| f.ret(f.i64(-1)));
            let ok = f.and(
                f.ne(f.load_i64(cx.kv_word(f, slot, STATE)), f.i64(0)),
                f.eq(f.load_i64(cx.kv_word(f, slot, GEN)), generation),
            );
            f.ret(f.select_int(ok, slot, f.i64(-1)));
        })
    }

    /// Purpose: This function keeps only sequence `slot`'s first `keep` pages
    /// in its table, and its lengths within them. How many tables list each
    /// page is the caller's to count.
    pub(super) fn kv_cut(&self, f: &F<'_, 'ctx>, slot: IntValue<'ctx>, keep: IntValue<'ctx>) {
        let np = self.kv_word(f, slot, NPAGES);
        let n = f.load_i64(np);
        f.store(np, f.select_int(f.slt(keep, n), keep, n));
        let cells = f.mul(f.load_i64(np), f.i64(self.plan().page));
        for k in [LEN, PURE, PINNED] {
            let w = self.kv_word(f, slot, k);
            let v = f.load_i64(w);
            f.store(w, f.select_int(f.slt(v, cells), v, cells));
        }
    }

    /// Purpose: This function returns `jade.infer.kv.release(slot, keep)`:
    /// sequence `slot` keeps the first `keep` pages of its table and lets the
    /// rest go, and its counts shrink to what those pages hold.
    pub(super) fn kv_release_fn(&self) -> FunctionValue<'ctx> {
        let i64t = self.i64t();
        self.support("jade.infer.kv.release", None, &[i64t.into(), i64t.into()], |f| {
            let cx = f.cx;
            let (slot, keep) = (f.param_int(0), f.param_int(1));
            let refs = cx.kv_refs(f);
            let np = cx.kv_word(f, slot, NPAGES);
            f.for_range(keep, f.load_i64(np), |f, i, _| {
                let pg = f.load_i64(cx.kv_page_at(f, slot, i));
                let r = f.elem(cx.i64t(), refs, pg);
                let left = f.sub(f.load_i64(r), f.i64(1));
                f.store(r, left);
                f.if_(f.eq(left, f.i64(0)), |f| cx.kv_part(f, pg));
            });
            cx.kv_cut(f, slot, keep);
            f.ret_void();
        })
    }

    /// Purpose: This function returns `jade.infer.kv.new() -> handle`: a new,
    /// empty sequence. A free slot first, or an ended one that holds no page;
    /// else one the record grows by; else the ended one used least recently,
    /// else the live one, whose handle is then stale.
    pub(super) fn kv_new_fn(&self) -> FunctionValue<'ctx> {
        let i64t = self.i64t();
        self.support("jade.infer.kv.new", Some(i64t.into()), &[], |f| {
            let cx = f.cx;
            let pick = f.var(f.i64(-1));
            let best = f.var(f.i64(i64::MAX));
            let pin = f.call_int(cx.kv_slot_of_fn(), &[f.load_i64(cx.kv_pin()).into()]);
            // A slot's cost: free, or ended with no page, 0; ended 1 + its tick,
            // live 2^40 + its tick.
            f.for_range(f.i64(0), cx.kv_count(f), |f, s, _| {
                let state = f.load_i64(cx.kv_word(f, s, STATE));
                let last = f.load_i64(cx.kv_word(f, s, LAST));
                let ended = f.eq(state, f.i64(ENDED));
                let empty = f.and(ended, f.eq(f.load_i64(cx.kv_word(f, s, NPAGES)), f.i64(0)));
                let cost = f.select_int(
                    f.or(f.eq(state, f.i64(0)), empty),
                    f.i64(0),
                    f.add(last, f.select_int(ended, f.i64(1), f.i64(1 << 40))),
                );
                let better = f.and(f.slt(cost, f.load_i64(best)), f.ne(s, pin));
                f.if_(better, |f| {
                    f.store(best, cost);
                    f.store(pick, s);
                });
            });
            // None free: the record grows before a cached conversation goes.
            f.if_(f.ne(f.load_i64(best), f.i64(0)), |f| {
                let have = cx.kv_count(f);
                let now = cx.record_grow(f, f.add(have, f.i64(SEQS)));
                f.if_(f.sgt(now, have), |f| f.store(pick, have));
            });
            let s = f.load_i64(pick);
            f.call(cx.kv_release_fn(), &[s.into(), f.i64(0).into()]);
            let gen_at = cx.record_header(f, dovata::memplan::record::H_GEN);
            let generation = f.add(f.load_i64(gen_at), f.i64(1));
            f.store(gen_at, generation);
            f.store(cx.kv_word(f, s, STATE), f.i64(LIVE));
            f.store(cx.kv_word(f, s, GEN), generation);
            for k in [LEN, PURE, PINNED, NPAGES, BATCH, PROMPT, REPLY] {
                f.store(cx.kv_word(f, s, k), f.i64(0));
            }
            f.store(cx.kv_word(f, s, LAST), cx.kv_tick(f));
            let [pid, start] = cx.record_owner(f);
            f.store(cx.kv_word(f, s, PID), pid);
            f.store(cx.kv_word(f, s, START), start);
            let high = f.b.build_left_shift(generation, f.i64(32), "").expect("positioned");
            f.ret(f.or(high, f.add(s, f.i64(1))));
        })
    }

    /// Purpose: This function advances the tick and returns it.
    pub(super) fn kv_tick(&self, f: &F<'_, 'ctx>) -> IntValue<'ctx> {
        let at = self.record_header(f, dovata::memplan::record::H_TICK);
        let t = f.add(f.load_i64(at), f.i64(1));
        f.store(at, t);
        t
    }

    /// Purpose: This function records that sequence `slot` runs a step of a reply.
    pub(super) fn kv_reply_runs(&self, f: &F<'_, 'ctx>, slot: IntValue<'ctx>) {
        f.store(self.kv_word(f, slot, LAST), self.kv_tick(f));
        f.store(self.kv_word(f, slot, REPLY), f.i64(1));
    }

    /// Purpose: This function records that the reply to sequence `slot` is over, so
    /// its pages may make room, and wakes the prompts that wait for some.
    pub(super) fn kv_reply_over(&self, f: &F<'_, 'ctx>, slot: IntValue<'ctx>) {
        let reply = self.kv_word(f, slot, REPLY);
        f.if_(f.ne(f.load_i64(reply), f.i64(0)), |f| {
            f.store(reply, f.i64(0));
            let over = self.replies_over();
            f.store(over, f.add(f.load_i64(over), f.i64(1)));
            self.wake_all(f);
        });
    }

    /// Purpose: This function returns how many replies have ended.
    pub(super) fn replies_over(&self) -> PointerValue<'ctx> {
        self.infer_global("jade.infer.kv.replies_over", Slot::Word(0))
    }

    /// Purpose: This function gives whether a reply to sequence `slot` is under way.
    pub(super) fn kv_replying(&self, f: &F<'_, 'ctx>, slot: IntValue<'ctx>) -> IntValue<'ctx> {
        let live = f.eq(f.load_i64(self.kv_word(f, slot, STATE)), f.i64(LIVE));
        let reply = f.ne(f.load_i64(self.kv_word(f, slot, REPLY)), f.i64(0));
        let now = f.load_i64(self.record_header(f, dovata::memplan::record::H_TICK));
        let since = f.sub(now, f.load_i64(self.kv_word(f, slot, LAST)));
        f.and(f.and(live, reply), f.slt(since, f.i64(REPLY_TICKS)))
    }

    /// Purpose: This function returns `jade.infer.kv.claim(slot, ids, n, most)
    /// -> int`: where sequence `slot` must start working out `ids`, its first `n`
    /// ids, at most `most` of them held, at most all but one, with the cells before it already held and the pages for all `n`
    /// listed in its table and in the pool, or -1 when the pool could not give
    /// a page.
    ///
    /// The sequence keeps its own cells while their ids match `ids`, but
    /// never the last, whose logits the step must leave. When another
    /// sequence holds more of `ids`, whole pure pages of it, it takes those
    /// pages instead: a new prompt starts from the pinned prefix, or from
    /// what an earlier prompt read. A page it shares and must write past the
    /// start of is let go, and that page read again.
    pub(super) fn kv_claim_fn(&self) -> FunctionValue<'ctx> {
        let (ptr, i64t) = (self.ptrt(), self.i64t());
        let params = [i64t.into(), ptr.into(), i64t.into(), i64t.into()];
        self.support("jade.infer.kv.claim", Some(i64t.into()), &params, |f| {
            let cx = f.cx;
            let page = cx.plan().page;
            let (slot, data, n) = (f.param_int(0), f.param_ptr(1), f.param_int(2));
            let (ids, refs) = (cx.kv_ids(f), cx.kv_refs(f));
            let i64t = cx.i64t();
            let min = |f: &F<'_, 'ctx>, a: IntValue<'ctx>, b: IntValue<'ctx>| {
                f.select_int(f.slt(a, b), a, b)
            };
            // How many of `s`'s first `lim` cells hold `data`'s ids.
            let matching = |f: &F<'_, 'ctx>, s: IntValue<'ctx>, lim: IntValue<'ctx>| {
                let i = f.var(f.i64(0));
                f.while_(
                    |f| {
                        let at = f.load_i64(i);
                        let more = f.slt(at, lim);
                        let safe = f.select_int(more, at, f.i64(0));
                        let a = f.load_i64(f.elem(i64t, data, safe));
                        let b = f.load_i64(f.elem(i64t, ids, cx.kv_phys(f, s, safe)));
                        f.and(more, f.eq(a, b))
                    },
                    |f, _| f.store(i, f.add(f.load_i64(i), f.i64(1))),
                );
                f.load_i64(i)
            };
            let last = f.param_int(3);
            let own = matching(f, slot, min(f, f.load_i64(cx.kv_word(f, slot, LEN)), last));
            let from = f.var(own);
            // Another sequence's whole pure pages, when they hold more.
            f.if_(f.slt(own, last), |f| {
                let best = f.var(own);
                let donor = f.var(f.i64(-1));
                f.for_range(f.i64(0), cx.kv_count(f), |f, d, _| {
                    let alive = f.ne(f.load_i64(cx.kv_word(f, d, STATE)), f.i64(0));
                    f.if_(f.and(alive, f.ne(d, slot)), |f| {
                        let lim = min(
                            f,
                            f.load_i64(cx.kv_word(f, d, LEN)),
                            f.load_i64(cx.kv_word(f, d, PURE)),
                        );
                        let lim = f.and(min(f, lim, last), f.i64(!(page - 1)));
                        f.if_(f.sgt(lim, f.load_i64(best)), |f| {
                            let got = f.and(matching(f, d, lim), f.i64(!(page - 1)));
                            f.if_(f.sgt(got, f.load_i64(best)), |f| {
                                f.store(best, got);
                                f.store(donor, d);
                            });
                        });
                    });
                });
                let d = f.load_i64(donor);
                f.if_(f.sge(d, f.i64(0)), |f| {
                    let got = f.load_i64(best);
                    let np = f.udiv(got, f.i64(page));
                    f.call(cx.kv_release_fn(), &[slot.into(), f.i64(0).into()]);
                    f.for_range(f.i64(0), np, |f, i, _| {
                        let pg = f.load_i64(cx.kv_page_at(f, d, i));
                        f.store(cx.kv_page_at(f, slot, i), pg);
                        let r = f.elem(i64t, refs, pg);
                        f.store(r, f.add(f.load_i64(r), f.i64(1)));
                    });
                    f.store(cx.kv_word(f, slot, NPAGES), np);
                    f.store(cx.kv_word(f, slot, LEN), got);
                    f.store(cx.kv_word(f, slot, PURE), got);
                    let pinned = min(f, got, f.load_i64(cx.kv_word(f, d, PINNED)));
                    f.store(cx.kv_word(f, slot, PINNED), pinned);
                    f.store(from, got);
                });
            });
            // Let go of the pages past `from`, and of the page it lands in when
            // another sequence shares it.
            let at = f.load_i64(from);
            let whole = f.udiv(at, f.i64(page));
            let part = f.ne(f.urem(at, f.i64(page)), f.i64(0));
            f.call(cx.kv_release_fn(), &[slot.into(), f.add(whole, f.zext(part, i64t)).into()]);
            f.if_(part, |f| {
                let pg = f.load_i64(cx.kv_page_at(f, slot, whole));
                f.if_(f.sgt(f.load_i64(f.elem(i64t, refs, pg)), f.i64(1)), |f| {
                    f.call(cx.kv_release_fn(), &[slot.into(), whole.into()]);
                    f.store(from, f.mul(whole, f.i64(page)));
                });
            });
            let at = f.load_i64(from);
            f.store(cx.kv_word(f, slot, LEN), at);
            let pure = cx.kv_word(f, slot, PURE);
            f.store(pure, min(f, f.load_i64(pure), at));
            // A conversation that does not start with the pinned prefix loses it.
            let pinned = cx.kv_word(f, slot, PINNED);
            f.if_(f.slt(at, f.load_i64(pinned)), |f| f.store(pinned, f.i64(0)));
            // Pages for the rest.
            let need = f.udiv(f.add(n, f.i64(page - 1)), f.i64(page));
            let np = cx.kv_word(f, slot, NPAGES);
            let takes = f.slt(f.load_i64(np), need);
            f.while_(
                |f| f.slt(f.load_i64(np), need),
                |f, _| {
                    f.store(cx.kv_wanted(), f.sub(need, f.load_i64(np)));
                    let pg = f.call_int(cx.kv_page_fn(), &[slot.into()]);
                    f.if_(f.slt(pg, f.i64(0)), |f| f.ret(f.i64(-1)));
                    let k = f.load_i64(np);
                    f.store(cx.kv_page_at(f, slot, k), pg);
                    f.store(f.elem(i64t, refs, pg), f.i64(1));
                    f.store(np, f.add(k, f.i64(1)));
                },
            );
            if cx.plan().grows.is_some() {
                f.if_(takes, |f| cx.kv_ask_ahead(f));
            }
            // Its pages in the swap file come back, and its RAM pages up to
            // VRAM where there is room (tiers.rs).
            let rc = f.call_int(cx.kv_promote_fn(), &[slot.into()]);
            f.if_(f.ne(rc, f.i64(0)), |f| f.ret(f.i64(-1)));
            if cx.kv_copies_ahead() {
                cx.kv_part_from(f, slot, f.udiv(at, f.i64(page)));
            }
            f.ret(f.load_i64(from));
        })
    }

    /// Purpose: This function ends sequence `handle`, unless it holds the
    /// pinned prefix: its pages stay cached for another to take until the
    /// pool needs them.
    pub(super) fn kv_end(&self, f: &F<'_, 'ctx>, handle: IntValue<'ctx>) {
        let slot = f.call_int(self.kv_slot_of_fn(), &[handle.into()]);
        let keep = f.or(f.slt(slot, f.i64(0)), f.eq(handle, f.load_i64(self.kv_pin())));
        f.if_(f.not(keep), |f| {
            f.store(self.kv_word(f, slot, STATE), f.i64(ENDED));
        });
    }

    /// Purpose: This function copies sequence `slot`'s first `n` ids, in
    /// order, into `dst`, for the scripted model, which reads the prompt.
    pub(super) fn kv_logical_ids(
        &self,
        f: &F<'_, 'ctx>,
        slot: IntValue<'ctx>,
        n: IntValue<'ctx>,
        dst: PointerValue<'ctx>,
    ) {
        let (i64t, ids) = (self.i64t(), self.kv_ids(f));
        f.for_range(f.i64(0), n, |f, l, _| {
            let v = f.load_i64(f.elem(i64t, ids, self.kv_phys(f, slot, l)));
            f.store(f.elem(i64t, dst, l), v);
        });
    }

    /// Purpose: This function gives sequence `slot`'s word `k`, for the
    /// operations.
    pub(super) fn kv_get(
        &self,
        f: &F<'_, 'ctx>,
        slot: IntValue<'ctx>,
        k: SeqWord,
    ) -> IntValue<'ctx> {
        f.load_i64(self.kv_word(f, slot, k.at()))
    }

    /// Purpose: This function sets sequence `slot`'s word `k`.
    pub(super) fn kv_set(
        &self,
        f: &F<'_, 'ctx>,
        slot: IntValue<'ctx>,
        k: SeqWord,
        v: IntValue<'ctx>,
    ) {
        f.store(self.kv_word(f, slot, k.at()), v);
    }

    /// Purpose: This function returns entry `i` of sequence `slot`'s table.
    pub(super) fn kv_page(
        &self,
        f: &F<'_, 'ctx>,
        slot: IntValue<'ctx>,
        i: IntValue<'ctx>,
    ) -> IntValue<'ctx> {
        f.load_i64(self.kv_page_at(f, slot, i))
    }
}

/// A sequence's words the operations read and write.
#[derive(Clone, Copy)]
pub(super) enum SeqWord {
    Len,
    Pure,
    Pinned,
}

impl SeqWord {
    fn at(self) -> i64 {
        match self {
            SeqWord::Len => LEN,
            SeqWord::Pure => PURE,
            SeqWord::Pinned => PINNED,
        }
    }
}
