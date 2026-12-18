//! The KV cache's tiers: where a page is, and moving it. See
//! design/dovata-paged-kv.md.
//!
//! A page table's entry names a page by its place among every page a
//! sequence may have: the pool's VRAM pages first, `[0, vram_pages)`, then
//! its RAM pages up to [`Cx::kv_pages`], the cache an NVIDIA GPU spilled to
//! host memory, then the pages of the program's swap file. The kernels read
//! only the pool, so a sequence about to run has its swap file pages brought
//! back first, and its RAM pages into VRAM where room can be made.
//!
//! Room in a tier is made the same way at every level. A free page first.
//! Then an ended sequence's pages, which are only a cache for others, let go.
//! Then, in VRAM where the model was added with less than its addresses are
//! for, more memory from dovata (nvidia/grow.rs).
//! Then, unless the program said `evict = "none"`, the page of the live
//! sequence that ran least recently moves down a tier, which makes room
//! there in turn. Only when the tier below has none, or there is none, is a
//! live sequence's conversation let go, the least recently run first and the
//! pinned prefix last; it reads its conversation again on its next turn.
//! The running sequence, the pinned prefix, a prompt `kv.resident` keeps and every
//! sequence with a reply under way never move down, nor does a page one of them
//! shares: a reply reads all its pages at every token. A reply that finds no room
//! in VRAM goes on in RAM, and one that finds none at all takes the pages of
//! another reply, which then reads its conversation again. A prompt waits for a
//! reply to end first (next.rs).
//!
//! While conversations are idle and VRAM is full, the last pages of the ones that
//! ran least recently are copied to RAM ahead of need, beside the next steps
//! (`kv_copy_ahead`). The copy is a free page of RAM with a link to the page it is
//! of, so whatever needs RAM may take it; when VRAM needs room the page moves to its
//! copy, with nothing to send. A page that comes back leaves its copy behind. A page
//! that is let go, or about to be written, loses its copy first.
//!
//! A page moves with its bytes, every cache tensor's rows for its cells, its
//! ids in `jade.infer.kv_ids`, and every table that lists it.

use inkwell::values::{FunctionValue, IntValue, PointerValue};

use super::pages::{BATCH, ENDED, IN_BATCH, LAST, LIVE, NPAGES, RESIDENT, STATE};
use crate::codegen::libcache::shared::Slot;
use crate::codegen::{Cx, F};
use crate::infer::plan::{Evict, Gpu};

/// The tiers, by the number `kv.tier` gives.
pub(super) const VRAM: i64 = 0;
pub(super) const RAM: i64 = 1;
pub(super) const DISK: i64 = 2;

/// Which sequences may give up a page to make room.
#[derive(Clone, Copy, PartialEq)]
enum Pick {
    /// An ended one: its pages are let go.
    Ended,
    /// A live one no reply is under way in, not resident or the pinned prefix: a
    /// page moves down.
    Move,
    /// As `Move`, a page with no copy in RAM.
    Copy,
    /// A live one, not resident: let go. The pinned prefix after the rest, and one
    /// with a reply under way last, and only when [`Cx::kv_takes`] says so.
    Discard,
}

/// What letting go of the pinned prefix costs over another sequence, and of one with
/// a reply under way: more than any tick.
const PIN_COST: i64 = 1 << 40;
const REPLY_COST: i64 = 1 << 41;

/// How many cells of a full VRAM are kept ready for new ones, where half of RAM's part
/// can hold as many: those of a long prompt.
const AHEAD_CELLS: i64 = 16_384;

/// The most bytes copied ahead beside one step: about 3 ms of the link, less than most
/// steps take.
const AHEAD_BYTES: i64 = 64 << 20;

impl<'ctx> Cx<'ctx> {
    /// Purpose: This function gives every page a table may name: the pool's
    /// and the swap file's.
    pub(super) fn kv_entries(&self) -> i64 {
        self.kv_pages() + self.plan().disk_pages.max(0)
    }

    /// Purpose: This function gives tier `t`'s first entry and one past its
    /// last.
    pub(super) fn kv_tier_range(&self, t: i64) -> (i64, i64) {
        let p = self.kv_pages();
        let pv = self.plan().vram_pages.clamp(0, p);
        match t {
            VRAM => (0, pv),
            RAM => (pv, p),
            _ => (p, self.kv_entries()),
        }
    }

    /// Purpose: This function gives whether a page can move: its bytes are
    /// the cache tensors' rows, or it has none, as the scripted model's.
    pub(super) fn kv_movable(&self) -> bool {
        self.plan().gpu == Gpu::Scripted || !self.plan().cache.is_empty()
    }

    /// Purpose: This function gives whether tier `t` has pages a program uses.
    pub(super) fn kv_tier_used(&self, t: i64) -> bool {
        let (lo, hi) = self.kv_tier_range(t);
        hi > lo && (t != DISK || self.kv_movable())
    }

    /// Purpose: This function gives the tier a page of tier `t` moves down
    /// to, if any.
    fn kv_next_tier(&self, t: i64) -> Option<i64> {
        if !self.kv_movable() {
            return None;
        }
        (t + 1..=DISK).find(|&n| self.kv_tier_used(n))
    }

    /// Purpose: This function gives the tier entry `e` is in.
    pub(super) fn kv_tier_of(&self, f: &F<'_, 'ctx>, e: IntValue<'ctx>) -> IntValue<'ctx> {
        let (_, pv) = self.kv_tier_range(VRAM);
        let p = self.kv_pages();
        f.select_int(
            f.slt(e, f.i64(pv)),
            f.i64(VRAM),
            f.select_int(f.slt(e, f.i64(p)), f.i64(RAM), f.i64(DISK)),
        )
    }

    /// Purpose: This function returns 1 while the sequence making room may let go of
    /// one with a reply under way, else 0.
    pub(super) fn kv_takes(&self) -> PointerValue<'ctx> {
        self.infer_global("jade.infer.kv.takes", Slot::Word(0))
    }

    /// Purpose: This function gives whether a reply to a sequence other than `handle`
    /// is under way.
    pub(super) fn kv_others_reply(
        &self,
        f: &F<'_, 'ctx>,
        handle: IntValue<'ctx>,
    ) -> IntValue<'ctx> {
        let me = f.call_int(self.kv_slot_of_fn(), &[handle.into()]);
        let found = f.var(f.i64(0));
        f.for_range(f.i64(0), self.kv_count(f), |f, s, done| {
            f.if_(f.and(f.ne(s, me), self.kv_replying(f, s)), |f| {
                f.store(found, f.i64(1));
                f.br(done);
            });
        });
        f.ne(f.load_i64(found), f.i64(0))
    }

    /// Purpose: This function returns where entry `e` keeps the number
    /// `jade.infer.kv.hold` last gave when it held the page.
    fn kv_held(&self, f: &F<'_, 'ctx>, e: IntValue<'ctx>) -> PointerValue<'ctx> {
        let words = Slot::Words(self.kv_entries() as u32);
        f.elem(self.i64t(), self.infer_global("jade.infer.kv.held", words), e)
    }

    /// Purpose: This function returns `jade.infer.kv.hold(me) -> number`: it holds every
    /// page that must stay where it is, those of sequence `me`, the pinned prefix, the
    /// resident ones and the replies under way, by writing a new number to each.
    fn kv_hold_fn(&self) -> FunctionValue<'ctx> {
        let i64t = self.i64t();
        self.support("jade.infer.kv.hold", Some(i64t.into()), &[i64t.into()], |f| {
            let cx = f.cx;
            let count = cx.infer_global("jade.infer.kv.holds", Slot::Word(0));
            let number = f.add(f.load_i64(count), f.i64(1));
            f.store(count, number);
            let pin = f.call_int(cx.kv_slot_of_fn(), &[f.load_i64(cx.kv_pin()).into()]);
            f.for_range(f.i64(0), cx.kv_count(f), |f, s, _| {
                let chosen = f.or(f.eq(s, f.param_int(0)), f.eq(s, pin));
                let kept = f.or(chosen, cx.kv_kept(f, s));
                f.if_(f.or(kept, cx.kv_replying(f, s)), |f| {
                    let n = f.load_i64(cx.kv_word(f, s, NPAGES));
                    f.for_range(f.i64(0), n, |f, i, _| {
                        let e = f.load_i64(cx.kv_page_at(f, s, i));
                        f.store(cx.kv_held(f, e), number);
                    });
                });
            });
            f.ret(number);
        })
    }

    /// Purpose: This function gives whether sequence `s` keeps its pages whatever
    /// needs room: a resident one, and a member of the batch being run.
    fn kv_kept(&self, f: &F<'_, 'ctx>, s: IntValue<'ctx>) -> IntValue<'ctx> {
        let resident = f.ne(f.load_i64(self.kv_word(f, s, RESIDENT)), f.i64(0));
        let runs = f.eq(f.load_i64(self.kv_word(f, s, BATCH)), f.i64(IN_BATCH));
        f.or(resident, runs)
    }

    /// Purpose: This function returns where pool page `e` keeps the page it is a copy of,
    /// or that is a copy of it, counted from 1; 0 for none. One of the two is in use.
    fn kv_twin(&self, f: &F<'_, 'ctx>, e: IntValue<'ctx>) -> PointerValue<'ctx> {
        let twins = self.plan().kv_record.twins as i64;
        self.record_at(f, f.add(f.i64(twins), e))
    }

    /// Purpose: This function gives whether pages are copied to RAM ahead of need.
    pub(super) fn kv_copies_ahead(&self) -> bool {
        let tiers = self.kv_tier_used(VRAM) && self.kv_tier_used(RAM);
        tiers && self.kv_movable() && self.plan().evict == Evict::Lru
    }

    /// Purpose: This function forgets that page `e` and its copy hold the same cells.
    pub(super) fn kv_part(&self, f: &F<'_, 'ctx>, e: IntValue<'ctx>) {
        if !self.kv_copies_ahead() {
            return;
        }
        f.if_(f.slt(e, f.i64(self.kv_pages())), |f| {
            let at = self.kv_twin(f, e);
            let twin = f.load_i64(at);
            f.if_(f.ne(twin, f.i64(0)), |f| {
                f.store(at, f.i64(0));
                f.store(self.kv_twin(f, f.sub(twin, f.i64(1))), f.i64(0));
            });
        });
    }

    /// Purpose: This function parts sequence `slot`'s pages from `first` on from their
    /// copies, before they are written.
    pub(super) fn kv_part_from(
        &self,
        f: &F<'_, 'ctx>,
        slot: IntValue<'ctx>,
        first: IntValue<'ctx>,
    ) {
        let n = f.load_i64(self.kv_word(f, slot, NPAGES));
        f.for_range(first, n, |f, i, _| {
            let e = f.load_i64(self.kv_page_at(f, slot, i));
            self.kv_part(f, e);
        });
    }

    /// Purpose: This function finds the sequence that gives up a page of tier
    /// `t` to make room, `me` never: per `pick`, the one run least recently.
    ///
    /// Outputs: its slot, or -1, and for [`Pick::Move`] the entry that moves:
    /// its last page in the tier that is not held.
    fn kv_pick(
        &self,
        f: &F<'_, 'ctx>,
        me: IntValue<'ctx>,
        t: i64,
        pick: Pick,
    ) -> (IntValue<'ctx>, IntValue<'ctx>) {
        let (lo, hi) = self.kv_tier_range(t);
        let pin = f.call_int(self.kv_slot_of_fn(), &[f.load_i64(self.kv_pin()).into()]);
        let held = match pick {
            Pick::Move | Pick::Copy => f.call_int(self.kv_hold_fn(), &[me.into()]),
            Pick::Ended | Pick::Discard => f.i64(0),
        };
        let takes = f.ne(f.load_i64(self.kv_takes()), f.i64(0));
        let best = f.var(f.i64(i64::MAX));
        let chosen = f.var(f.i64(-1));
        let entry = f.var(f.i64(-1));
        f.for_range(f.i64(0), self.kv_count(f), |f, s, _| {
            let state = f.load_i64(self.kv_word(f, s, STATE));
            let live = f.eq(state, f.i64(LIVE));
            let (ok, rank) = match pick {
                Pick::Ended => (f.eq(state, f.i64(ENDED)), f.i64(0)),
                // What keeps a sequence from moving holds its pages.
                Pick::Move | Pick::Copy => (live, f.i64(0)),
                Pick::Discard => {
                    let replying = self.kv_replying(f, s);
                    let may = f.or(takes, f.not(replying));
                    let rank = f.select_int(f.eq(s, pin), f.i64(PIN_COST), f.i64(0));
                    let rank = f.select_int(replying, f.i64(REPLY_COST), rank);
                    (f.and(f.and(live, f.not(self.kv_kept(f, s))), may), rank)
                }
            };
            let cost = f.add(rank, f.load_i64(self.kv_word(f, s, LAST)));
            let ok = f.and(f.and(ok, f.ne(s, me)), f.slt(cost, f.load_i64(best)));
            f.if_(ok, |f| {
                // Its last page in the tier, one not held when it moves.
                let has = f.var(f.i64(-1));
                let n = f.load_i64(self.kv_word(f, s, NPAGES));
                f.for_range(f.i64(0), n, |f, i, _| {
                    let e = f.load_i64(self.kv_page_at(f, s, i));
                    let inside = f.and(f.sge(e, f.i64(lo)), f.slt(e, f.i64(hi)));
                    f.if_(inside, |f| {
                        let held = f.eq(f.load_i64(self.kv_held(f, e)), held);
                        let ok = match pick {
                            Pick::Ended | Pick::Discard => f.bool(true),
                            Pick::Move => f.not(held),
                            Pick::Copy => {
                                let single = f.eq(f.load_i64(self.kv_twin(f, e)), f.i64(0));
                                f.and(f.not(held), single)
                            }
                        };
                        f.if_(ok, |f| f.store(has, e));
                    });
                });
                f.if_(f.sge(f.load_i64(has), f.i64(0)), |f| {
                    f.store(best, cost);
                    f.store(chosen, s);
                    f.store(entry, f.load_i64(has));
                });
            });
        });
        (f.load_i64(chosen), f.load_i64(entry))
    }

    /// Purpose: This function lets go of every page of sequence `s`, which
    /// keeps its handle: a live one reads its conversation again, an ended
    /// one is free.
    fn kv_let_go(&self, f: &F<'_, 'ctx>, s: IntValue<'ctx>) {
        let pin = f.call_int(self.kv_slot_of_fn(), &[f.load_i64(self.kv_pin()).into()]);
        f.call(self.kv_release_fn(), &[s.into(), f.i64(0).into()]);
        f.if_(f.eq(f.load_i64(self.kv_word(f, s, STATE)), f.i64(ENDED)), |f| {
            f.store(self.kv_word(f, s, STATE), f.i64(0));
        });
        f.if_(f.eq(s, pin), |f| f.store(self.kv_pin(), f.i64(0)));
    }

    /// Purpose: This function says whether tier `t` may have less memory than it is
    /// long, and grows as conversations need it.
    fn kv_tier_grows(&self, t: i64) -> bool {
        let p = self.plan();
        match t {
            VRAM => p.grows.is_some(),
            RAM => p.grows.is_some() && p.gpu == Gpu::Nvidia && p.spill.is_some(),
            _ => false,
        }
    }

    /// Purpose: This function says whether page `e` of tier `t` has memory. The
    /// scripted model's RAM may have less than the tier is long and stays so, for
    /// tests of running out.
    fn kv_has_memory(&self, f: &F<'_, 'ctx>, t: i64, e: IntValue<'ctx>) -> IntValue<'ctx> {
        let p = self.plan();
        if self.kv_tier_grows(t) {
            let (first, _) = self.kv_tier_range(t);
            let end = f.mul(f.sub(f.add(e, f.i64(1)), f.i64(first)), f.i64(p.page));
            let have = if t == VRAM { self.grown_cells() } else { self.grown_ram() };
            return f.sle(end, f.load_i64(have));
        }
        if t == RAM && p.gpu == Gpu::Scripted {
            return f.slt(e, f.i64(p.vram_pages + p.script_ram));
        }
        f.bool(true)
    }

    /// Purpose: This function grows tier `t`'s part of the cache by the pages the
    /// sequence being claimed still needs, or by one when there is not memory for
    /// them all, and gives whether it did, 1 or 0.
    fn kv_grow(&self, f: &F<'_, 'ctx>, t: i64) -> IntValue<'ctx> {
        let page = self.plan().page;
        let (first, end) = self.kv_tier_range(t);
        let most = f.i64((end - first) * page);
        let have = f.load_i64(if t == VRAM { self.grown_cells() } else { self.grown_ram() });
        let grew = f.var(f.i64(0));
        f.if_(f.slt(have, most), |f| {
            let wanted = f.load_i64(self.kv_wanted());
            let wanted = f.select_int(f.slt(wanted, f.i64(1)), f.i64(1), wanted);
            for pages in [wanted, f.i64(1)] {
                f.if_(f.eq(f.load_i64(grew), f.i64(0)), |f| {
                    let to = f.add(have, f.mul(pages, f.i64(page)));
                    let to = f.select_int(f.slt(to, most), to, most);
                    if t == RAM {
                        let rc = f.call_int(self.cu_grow_fn(true), &[to.into(), f.i64(0).into()]);
                        f.store(grew, f.zext(f.eq(rc, f.i64(0)), self.i64t()));
                        return;
                    }
                    f.store(grew, self.grow(f, to, f.load_i64(self.grown_states())));
                });
            }
        });
        f.load_i64(grew)
    }

    /// Purpose: This function returns `jade.infer.kv.room.<t>(me, discard) ->
    /// entry`: a free page of tier `t` for sequence `me`, made as the module
    /// says, or -1. With `discard` 0 no live conversation is let go.
    pub(super) fn kv_room_fn(&self, t: i64) -> FunctionValue<'ctx> {
        let i64t = self.i64t();
        let name = format!("jade.infer.kv.room.{t}");
        self.support(&name, Some(i64t.into()), &[i64t.into(), i64t.into()], |f| {
            let cx = f.cx;
            let (me, discard) = (f.param_int(0), f.param_int(1));
            if !cx.kv_tier_used(t) {
                f.ret(f.i64(-1));
                return;
            }
            // The swap file is opened the first time a page goes there.
            if t == DISK && !cx.plan().cache.is_empty() {
                f.if_(f.slt(cx.kv_swap_fd(f), f.i64(0)), |f| f.ret(f.i64(-1)));
            }
            let (lo, hi) = cx.kv_tier_range(t);
            let refs = cx.kv_refs(f);
            let lru = cx.plan().evict == Evict::Lru;
            let next = cx.kv_next_tier(t);
            f.while_(
                |f| f.bool(true),
                |f, _| {
                    let copy = f.var(f.i64(-1));
                    f.for_range(f.i64(lo), f.i64(hi), |f, e, done| {
                        f.if_(f.eq(f.load_i64(f.elem(i64t, refs, e)), f.i64(0)), |f| {
                            // Memory is had from the tier's start on, so past a
                            // page without it there is none.
                            f.if_(f.not(cx.kv_has_memory(f, t, e)), |f| f.br(done));
                            if t != RAM || !cx.kv_copies_ahead() {
                                f.ret(e);
                                return;
                            }
                            f.if_(f.eq(f.load_i64(cx.kv_twin(f, e)), f.i64(0)), |f| f.ret(e));
                            f.store(copy, e);
                        });
                    });
                    let copy = f.load_i64(copy);
                    f.if_(f.sge(copy, f.i64(0)), |f| {
                        cx.kv_part(f, copy);
                        f.ret(copy);
                    });
                    let (ended, _) = cx.kv_pick(f, me, t, Pick::Ended);
                    f.if_else(
                        f.sge(ended, f.i64(0)),
                        |f| cx.kv_let_go(f, ended),
                        |f| {
                            let grew = match cx.kv_tier_grows(t) {
                                true => cx.kv_grow(f, t),
                                false => f.i64(0),
                            };
                            f.if_(f.eq(grew, f.i64(0)), |f| {
                                if !lru {
                                    f.ret(f.i64(-1));
                                    return;
                                }
                                if let Some(n) = next {
                                    let (v, e) = cx.kv_pick(f, me, t, Pick::Move);
                                    f.if_(f.sge(v, f.i64(0)), |f| {
                                        let dst = cx.kv_place_below(f, (e, n), me, discard);
                                        f.if_(f.sge(dst, f.i64(0)), |f| {
                                            let rc = f
                                                .call_int(cx.kv_move_fn(), &[e.into(), dst.into()]);
                                            f.if_(f.eq(rc, f.i64(0)), |f| f.ret(e));
                                        });
                                    });
                                }
                                f.if_(f.eq(discard, f.i64(0)), |f| f.ret(f.i64(-1)));
                                let (v, _) = cx.kv_pick(f, me, t, Pick::Discard);
                                f.if_(f.slt(v, f.i64(0)), |f| f.ret(f.i64(-1)));
                                cx.kv_let_go(f, v);
                            });
                        },
                    );
                },
            );
            f.ret(f.i64(-1));
        })
    }

    /// Purpose: This function gives the page of tier `below` that page `e` moves down to:
    /// its copy, or one room is made for, or -1.
    fn kv_place_below(
        &self,
        f: &F<'_, 'ctx>,
        (e, below): (IntValue<'ctx>, i64),
        me: IntValue<'ctx>,
        discard: IntValue<'ctx>,
    ) -> IntValue<'ctx> {
        let dst = f.var(f.i64(-1));
        if below == RAM && self.kv_copies_ahead() {
            f.store(dst, f.sub(f.load_i64(self.kv_twin(f, e)), f.i64(1)));
        }
        f.if_(f.slt(f.load_i64(dst), f.i64(0)), |f| {
            let room = self.kv_room_fn(below);
            f.store(dst, f.call_int(room, &[me.into(), discard.into()]));
        });
        f.load_i64(dst)
    }

    /// Purpose: This function gives whether VRAM has no more for the cache: its part is
    /// as large as it may be, or the card refused more.
    fn kv_vram_full(&self, f: &F<'_, 'ctx>) -> IntValue<'ctx> {
        let p = self.plan();
        if p.grows.is_none() {
            return f.bool(true);
        }
        let have = f.load_i64(self.grown_cells());
        let whole = f.sge(have, f.i64(p.vram_pages * p.page));
        match p.gpu {
            Gpu::Nvidia => f.or(whole, f.sgt(self.cu_refused_cells(f), have)),
            Gpu::Scripted | Gpu::Apple => whole,
        }
    }

    /// Purpose: This function returns `jade.infer.kv.ready(held) -> int`: how many pages of
    /// VRAM a conversation can have with nothing to wait for: free ones, those of
    /// ended sequences, and those with a copy that number `held` does not hold.
    fn kv_ready_fn(&self) -> FunctionValue<'ctx> {
        let i64t = self.i64t();
        self.support("jade.infer.kv.ready", Some(i64t.into()), &[i64t.into()], |f| {
            let cx = f.cx;
            let refs = cx.kv_refs(f);
            let (lo, hi) = cx.kv_tier_range(VRAM);
            let ready = f.var(f.i64(0));
            let one_more = |f: &F<'_, 'ctx>| f.store(ready, f.add(f.load_i64(ready), f.i64(1)));
            f.for_range(f.i64(lo), f.i64(hi), |f, e, done| {
                f.if_(f.not(cx.kv_has_memory(f, VRAM, e)), |f| f.br(done));
                let free = f.eq(f.load_i64(f.elem(i64t, refs, e)), f.i64(0));
                let copied = f.ne(f.load_i64(cx.kv_twin(f, e)), f.i64(0));
                let held = f.eq(f.load_i64(cx.kv_held(f, e)), f.param_int(0));
                f.if_(f.or(free, f.and(copied, f.not(held))), one_more);
            });
            f.for_range(f.i64(0), cx.kv_count(f), |f, s, _| {
                f.if_(f.eq(f.load_i64(cx.kv_word(f, s, STATE)), f.i64(ENDED)), |f| {
                    let n = f.load_i64(cx.kv_word(f, s, NPAGES));
                    f.for_range(f.i64(0), n, |f, i, _| {
                        let e = f.load_i64(cx.kv_page_at(f, s, i));
                        let own = f.eq(f.load_i64(f.elem(i64t, refs, e)), f.i64(1));
                        f.if_(f.and(own, f.slt(e, f.i64(hi))), one_more);
                    });
                });
            });
            f.ret(f.load_i64(ready));
        })
    }

    /// Purpose: This function returns `jade.infer.kv.spare(held) -> entry`: a page of RAM for
    /// a copy, or -1: a free one that has memory, or the copy of a page number `held`
    /// holds, which will not move soon.
    fn kv_spare_fn(&self) -> FunctionValue<'ctx> {
        let i64t = self.i64t();
        self.support("jade.infer.kv.spare", Some(i64t.into()), &[i64t.into()], |f| {
            let cx = f.cx;
            let refs = cx.kv_refs(f);
            let (lo, hi) = cx.kv_tier_range(RAM);
            let used = f.var(f.i64(-1));
            f.for_range(f.i64(lo), f.i64(hi), |f, e, done| {
                f.if_(f.not(cx.kv_has_memory(f, RAM, e)), |f| f.br(done));
                f.if_(f.eq(f.load_i64(f.elem(i64t, refs, e)), f.i64(0)), |f| {
                    let twin = f.load_i64(cx.kv_twin(f, e));
                    f.if_(f.eq(twin, f.i64(0)), |f| f.ret(e));
                    let of = cx.kv_held(f, f.sub(twin, f.i64(1)));
                    f.if_(f.eq(f.load_i64(of), f.param_int(0)), |f| f.store(used, e));
                });
            });
            let used = f.load_i64(used);
            f.if_(f.sge(used, f.i64(0)), |f| cx.kv_part(f, used));
            f.ret(used);
        })
    }

    /// Purpose: This function returns `jade.infer.kv.copy_ahead()`, called before a step:
    /// while VRAM is full and fewer than [`AHEAD_CELLS`] cells of it are ready for new
    /// ones, it starts copying pages of idle conversations to RAM, at most
    /// [`AHEAD_BYTES`] a step. The copies are done before the program gives up its turn
    /// (`infer_turn_end`), and nothing uses them before then.
    pub(super) fn kv_copy_ahead_fn(&self) -> FunctionValue<'ctx> {
        self.support("jade.infer.kv.copy_ahead", None, &[], |f| {
            let cx = f.cx;
            let p = cx.plan();
            f.if_(f.not(cx.kv_vram_full(f)), |f| f.ret_void());
            let held = f.call_int(cx.kv_hold_fn(), &[f.i64(-1).into()]);
            let (lo, hi) = cx.kv_tier_range(RAM);
            let target = (AHEAD_CELLS / p.page).min((hi - lo) / 2).max(1);
            let ready = f.call_int(cx.kv_ready_fn(), &[held.into()]);
            let bytes = if p.cache.is_empty() { AHEAD_BYTES } else { cx.kv_page_bytes() };
            let most = f.i64((AHEAD_BYTES / bytes).max(1));
            let short = f.sub(f.i64(target), ready);
            let count = f.select_int(f.slt(short, most), short, most);
            f.for_range(f.i64(0), count, |f, _, _| {
                let (s, e) = cx.kv_pick(f, f.i64(-1), VRAM, Pick::Copy);
                f.if_(f.slt(s, f.i64(0)), |f| f.ret_void());
                let held = f.load_i64(cx.infer_global("jade.infer.kv.holds", Slot::Word(0)));
                let to = f.call_int(cx.kv_spare_fn(), &[held.into()]);
                f.if_(f.slt(to, f.i64(0)), |f| {
                    if cx.plan().gpu == Gpu::Nvidia && cx.kv_tier_grows(RAM) {
                        f.call(cx.cu_grow_ahead_fn(), &[f.mul(short, f.i64(p.page)).into()]);
                    }
                    f.ret_void();
                });
                if cx.plan().gpu == Gpu::Nvidia {
                    let args = [e.into(), to.into(), f.i64(1).into()];
                    let rc = f.call_int(cx.cu_page_copy_fn(), &args);
                    f.if_(f.ne(rc, f.i64(0)), |f| f.ret_void());
                }
                cx.kv_copy_page_ids(f, e, to);
                f.store(cx.kv_twin(f, e), f.add(to, f.i64(1)));
                f.store(cx.kv_twin(f, to), f.add(e, f.i64(1)));
            });
            f.ret_void();
        })
    }

    /// Purpose: This function copies the ids of page `src`'s cells to page `dst`.
    fn kv_copy_page_ids(&self, f: &F<'_, 'ctx>, src: IntValue<'ctx>, dst: IntValue<'ctx>) {
        self.record_touch(f, dst);
        let (i64t, ids, page) = (self.i64t(), self.kv_ids(f), self.plan().page);
        f.for_range(f.i64(0), f.i64(page), |f, o, _| {
            let from = f.elem(i64t, ids, f.add(f.mul(src, f.i64(page)), o));
            let to = f.elem(i64t, ids, f.add(f.mul(dst, f.i64(page)), o));
            f.store(to, f.load_i64(from));
        });
    }

    /// Purpose: This function returns `jade.infer.kv.page(me) -> entry`: a
    /// free page of the pool for sequence `me` to write, in VRAM where room
    /// can be made, else in RAM, or -1. Room is made by moving others down
    /// before any conversation is let go.
    pub(super) fn kv_page_fn(&self) -> FunctionValue<'ctx> {
        let i64t = self.i64t();
        self.support("jade.infer.kv.page", Some(i64t.into()), &[i64t.into()], |f| {
            let cx = f.cx;
            let me = f.param_int(0);
            let pool: Vec<i64> = [VRAM, RAM].into_iter().filter(|&t| cx.kv_tier_used(t)).collect();
            for discard in [0, 1] {
                let order: Vec<i64> =
                    if discard == 0 { pool.clone() } else { pool.iter().rev().copied().collect() };
                for t in order {
                    let e = f.call_int(cx.kv_room_fn(t), &[me.into(), f.i64(discard).into()]);
                    f.if_(f.sge(e, f.i64(0)), |f| f.ret(e));
                }
            }
            f.ret(f.i64(-1));
        })
    }

    /// Purpose: This function returns `jade.infer.kv.move(src, dst) -> int`:
    /// page `src` moves to free page `dst`, its bytes, its ids and every
    /// table that lists it; 0, or -3 when the memory or the swap file could
    /// not take it, and nothing moved. To its copy, a page moves without its bytes.
    pub(super) fn kv_move_fn(&self) -> FunctionValue<'ctx> {
        let i64t = self.i64t();
        self.support("jade.infer.kv.move", Some(i64t.into()), &[i64t.into(), i64t.into()], |f| {
            let cx = f.cx;
            let (src, dst) = (f.param_int(0), f.param_int(1));
            let copied = f.var(f.i64(0));
            if cx.kv_copies_ahead() {
                f.if_(f.slt(src, f.i64(cx.kv_pages())), |f| {
                    let twin = f.load_i64(cx.kv_twin(f, src));
                    let same = f.eq(twin, f.add(dst, f.i64(1)));
                    f.store(copied, f.zext(same, i64t));
                });
            }
            f.if_(f.eq(f.load_i64(copied), f.i64(0)), |f| {
                let rc = match cx.plan().gpu {
                    _ if cx.plan().cache.is_empty() => f.i64(0),
                    Gpu::Nvidia => {
                        let args = [src.into(), dst.into(), f.i64(0).into()];
                        f.call_int(cx.cu_page_copy_fn(), &args)
                    }
                    Gpu::Apple => f.call_int(cx.host_page_copy_fn(), &[src.into(), dst.into()]),
                    Gpu::Scripted => f.i64(0),
                };
                f.if_(f.ne(rc, f.i64(0)), |f| f.ret(f.i64(-3)));
                cx.kv_copy_page_ids(f, src, dst);
            });
            cx.kv_part(f, src);
            f.for_range(f.i64(0), cx.kv_count(f), |f, s, _| {
                let n = f.load_i64(cx.kv_word(f, s, NPAGES));
                f.for_range(f.i64(0), n, |f, i, _| {
                    let at = cx.kv_page_at(f, s, i);
                    f.if_(f.eq(f.load_i64(at), src), |f| f.store(at, dst));
                });
            });
            let refs = cx.kv_refs(f);
            let (from, to) = (f.elem(i64t, refs, src), f.elem(i64t, refs, dst));
            f.store(to, f.load_i64(from));
            f.store(from, f.i64(0));
            // A page back in VRAM leaves its copy in RAM.
            if cx.kv_copies_ahead() {
                let up = f.slt(dst, f.i64(cx.kv_tier_range(VRAM).1));
                let of_ram = f.slt(src, f.i64(cx.kv_pages()));
                f.if_(f.and(up, of_ram), |f| {
                    f.store(cx.kv_twin(f, src), f.add(dst, f.i64(1)));
                    f.store(cx.kv_twin(f, dst), f.add(src, f.i64(1)));
                });
            }
            f.ret(f.i64(0));
        })
    }

    /// Purpose: This function returns `jade.infer.kv.promote(slot) -> int`:
    /// sequence `slot`, about to run, gets its swap file pages back in the
    /// pool, and its RAM pages into VRAM where room can be made without
    /// letting a conversation go; 0, or -3 when the pool or the memory behind
    /// it could not take a page back.
    pub(super) fn kv_promote_fn(&self) -> FunctionValue<'ctx> {
        let i64t = self.i64t();
        self.support("jade.infer.kv.promote", Some(i64t.into()), &[i64t.into()], |f| {
            let cx = f.cx;
            let slot = f.param_int(0);
            let p = cx.kv_pages();
            let (_, pv) = cx.kv_tier_range(VRAM);
            let swap = cx.kv_tier_used(DISK);
            let up = cx.kv_movable() && cx.kv_tier_used(VRAM) && cx.kv_tier_used(RAM);
            if !swap && !up {
                f.ret(f.i64(0));
                return;
            }
            let n = f.load_i64(cx.kv_word(f, slot, NPAGES));
            f.for_range(f.i64(0), n, |f, i, _| {
                let e = f.load_i64(cx.kv_page_at(f, slot, i));
                if swap {
                    f.if_(f.sge(e, f.i64(p)), |f| {
                        let dst = f.call_int(cx.kv_page_fn(), &[slot.into()]);
                        f.if_(f.slt(dst, f.i64(0)), |f| f.ret(f.i64(-3)));
                        let rc = f.call_int(cx.kv_move_fn(), &[e.into(), dst.into()]);
                        f.if_(f.ne(rc, f.i64(0)), |f| f.ret(rc));
                    });
                }
                if up {
                    f.if_(f.and(f.sge(e, f.i64(pv)), f.slt(e, f.i64(p))), |f| {
                        let room = cx.kv_room_fn(VRAM);
                        let dst = f.call_int(room, &[slot.into(), f.i64(0).into()]);
                        f.if_(f.sge(dst, f.i64(0)), |f| {
                            let rc = f.call_int(cx.kv_move_fn(), &[e.into(), dst.into()]);
                            f.if_(f.ne(rc, f.i64(0)), |f| f.ret(rc));
                        });
                    });
                }
            });
            f.ret(f.i64(0));
        })
    }

    /// Purpose: This function moves sequence `slot`'s own pages down to tier
    /// `t`, for `kv.demote`: each one above it that no other sequence lists,
    /// while the tier has room without letting a conversation go.
    pub(super) fn kv_demote(&self, f: &F<'_, 'ctx>, slot: IntValue<'ctx>, t: IntValue<'ctx>) {
        let i64t = self.i64t();
        let refs = self.kv_refs(f);
        f.store(self.kv_word(f, slot, RESIDENT), f.i64(0));
        if !self.kv_movable() {
            return;
        }
        for to in [RAM, DISK] {
            if !self.kv_tier_used(to) {
                continue;
            }
            f.if_(f.eq(t, f.i64(to)), |f| {
                let n = f.load_i64(self.kv_word(f, slot, NPAGES));
                f.for_range(f.i64(0), n, |f, i, done| {
                    let e = f.load_i64(self.kv_page_at(f, slot, i));
                    let own = f.eq(f.load_i64(f.elem(i64t, refs, e)), f.i64(1));
                    f.if_(f.and(own, f.slt(self.kv_tier_of(f, e), f.i64(to))), |f| {
                        let room = self.kv_room_fn(to);
                        let dst = f.call_int(room, &[slot.into(), f.i64(0).into()]);
                        f.if_(f.slt(dst, f.i64(0)), |f| f.br(done));
                        f.call(self.kv_move_fn(), &[e.into(), dst.into()]);
                    });
                });
            });
        }
    }

    /// Purpose: This function brings sequence `slot`'s pages up to VRAM where
    /// room can be made without letting a conversation go, and keeps them
    /// there until `kv.release`, for `kv.resident`.
    pub(super) fn kv_make_resident(&self, f: &F<'_, 'ctx>, slot: IntValue<'ctx>) {
        // dovata keeps it in VRAM when the program asks it to (record.rs).
        if !self.record_settings_asked() {
            f.store(self.kv_word(f, slot, RESIDENT), f.i64(1));
        }
        if !self.kv_movable() || !self.kv_tier_used(VRAM) {
            return;
        }
        let (_, pv) = self.kv_tier_range(VRAM);
        let n = f.load_i64(self.kv_word(f, slot, NPAGES));
        f.for_range(f.i64(0), n, |f, i, done| {
            let e = f.load_i64(self.kv_page_at(f, slot, i));
            f.if_(f.sge(e, f.i64(pv)), |f| {
                let dst = f.call_int(self.kv_room_fn(VRAM), &[slot.into(), f.i64(0).into()]);
                f.if_(f.slt(dst, f.i64(0)), |f| f.br(done));
                f.call(self.kv_move_fn(), &[e.into(), dst.into()]);
            });
        });
    }

    /// Purpose: This function gives the slowest tier sequence `slot` has a
    /// page in, or -1 for none: where `kv.tier` says it is.
    pub(super) fn kv_slowest(&self, f: &F<'_, 'ctx>, slot: IntValue<'ctx>) -> IntValue<'ctx> {
        let out = f.var(f.i64(-1));
        let n = f.load_i64(self.kv_word(f, slot, NPAGES));
        f.for_range(f.i64(0), n, |f, i, _| {
            let t = self.kv_tier_of(f, f.load_i64(self.kv_page_at(f, slot, i)));
            let cur = f.load_i64(out);
            f.store(out, f.select_int(f.sgt(t, cur), t, cur));
        });
        f.load_i64(out)
    }

    /// Purpose: This function gives the swap file's descriptor, opening it the
    /// first time. On a model dovata holds it is the model's, `kv-swap` in its
    /// directory, which every program shares as it shares the record of what
    /// each page holds. The scripted model makes one of the program's own,
    /// `kv-swap.<pid>.<model>` in its `share=` folder or `$TMPDIR`, unlinked
    /// once open so it goes when the program does. -2 when it cannot be.
    pub(super) fn kv_swap_fd(&self, f: &F<'_, 'ctx>) -> IntValue<'ctx> {
        let g = self.infer_global("jade.infer.kv.swap_fd", Slot::Word(-1));
        let shared =
            self.plan().kv_shared.as_ref().map(|s| s.swap.as_str()).filter(|s| !s.is_empty());
        if let Some(path) = shared {
            f.if_(f.eq(f.load_i64(g), f.i64(-1)), |f| {
                const O_RDWR: i64 = 2;
                let o_cloexec: i64 =
                    if cfg!(target_os = "macos") { 0x0100_0000 } else { 0o2000000 };
                let flags = f.i32(O_RDWR | o_cloexec);
                let got = f.call_int(
                    self.objc_fn("open"),
                    &[self.cstr(path).into(), flags.into(), f.i32(0).into()],
                );
                let fd = f.select_int(f.sge(got, f.i32(0)), f.sext(got, self.i64t()), f.i64(-2));
                f.store(g, fd);
            });
            return f.load_i64(g);
        }
        f.if_(f.eq(f.load_i64(g), f.i64(-1)), |f| {
            let ptr = self.ptrt();
            let dir = f.var(self.cstr(&self.plan().lock_dir));
            if self.plan().lock_dir.is_empty() {
                let tmp = f.call_ptr(self.libc("getenv"), &[self.cstr("TMPDIR").into()]);
                let none = f.b.build_is_null(tmp, "").expect("positioned");
                f.store(
                    dir,
                    f.b.build_select(none, self.cstr("/tmp"), tmp, "").expect("positioned"),
                );
            }
            let path = f.alloca(self.i8t().array_type(1024));
            let pid = f.call_int(self.libc("getpid"), &[]);
            let n = f.call_int(
                self.libc("snprintf"),
                &[
                    path.into(),
                    f.i64(1024).into(),
                    self.cstr("%s/kv-swap.%d.%lld").into(),
                    f.load(ptr, dir),
                    pid.into(),
                    f.i64(self.model.get() as i64).into(),
                ],
            );
            let fd = f.var(f.i64(-2));
            f.if_(f.and(f.sgt(n, f.i32(0)), f.slt(n, f.i32(1024))), |f| {
                const O_RDWR: i64 = 2;
                let o_creat: i64 = if cfg!(target_os = "macos") { 0x200 } else { 0o100 };
                let o_trunc: i64 = if cfg!(target_os = "macos") { 0x400 } else { 0o1000 };
                let o_cloexec: i64 =
                    if cfg!(target_os = "macos") { 0x0100_0000 } else { 0o2000000 };
                let flags = f.i32(O_RDWR | o_creat | o_trunc | o_cloexec);
                let got = f.call_int(
                    self.objc_fn("open"),
                    &[path.into(), flags.into(), f.i32(0o600).into()],
                );
                f.if_(f.sge(got, f.i32(0)), |f| {
                    f.call(self.libc("unlink"), &[path.into()]);
                    f.store(fd, f.sext(got, self.i64t()));
                });
            });
            f.store(g, f.load_i64(fd));
        });
        f.load_i64(g)
    }

    /// Purpose: This function gives the bytes of one page in the swap file:
    /// every cache tensor's rows for its cells, in the plan's order.
    pub(super) fn kv_page_bytes(&self) -> i64 {
        self.plan().cache.iter().map(|t| t.row * self.plan().page).sum()
    }

    /// Purpose: This function writes `bytes` from `buf` to the swap file at
    /// `at`, or reads them, giving whether it moved them all.
    pub(super) fn kv_swap_io(
        &self,
        f: &F<'_, 'ctx>,
        write: bool,
        buf: inkwell::values::PointerValue<'ctx>,
        bytes: IntValue<'ctx>,
        at: IntValue<'ctx>,
    ) -> IntValue<'ctx> {
        let fd = f.trunc(self.kv_swap_fd(f), self.i32t());
        let name = if write { "pwrite" } else { "pread" };
        let i64t = self.i64t();
        let ptr = self.ptrt();
        let fun = self.ext(
            name,
            i64t.fn_type(&[self.i32t().into(), ptr.into(), i64t.into(), i64t.into()], false),
        );
        let got = f.call_int(fun, &[fd.into(), buf.into(), bytes.into(), at.into()]);
        f.eq(got, bytes)
    }
}
