//! The record of the KV cache and the rows of recurrent state, which every
//! program on a model shares: which pages each conversation lists, the id in
//! every cell, and what each row has read. Its layout is dovata's
//! (`dovata/src/memplan/record.rs`); see design/dovata-shared-kv.md.
//!
//! dovata makes it when the model is added, and a program maps it whole as it
//! maps the model. The scripted model's is a file in its `share=` folder, so
//! programs built with one share it too, or else memory of the program's own.
//!
//! Only the program that holds the model's turn, the lock on
//! `instance-0.lock`, changes it. As it takes the lock it marks the record as
//! changing, with its pid in the header, and clears the mark as it gives the
//! lock back. While it holds it, every page it writes cells or ids into, by
//! moving a page, copying one ahead, loading a saved prompt or sliding, is
//! listed in the header too. A step's own writes need no list: it writes
//! cells past its conversations' lengths, and rows of state whose length it
//! set to 0, and the lengths only after it.
//!
//! A program that takes the lock and finds the mark set knows the one before
//! died in the middle of a change. It cuts every conversation's pages before
//! the first listed page, counts again how many conversations list each page,
//! and forgets which pages are copies of which, since a copy may be half
//! made. When the list ran over, it empties the record instead, and every
//! program reads its conversation again. It also maps what another program
//! grew the pool by, so that no page the record lists is one it cannot reach.
//!
//! Each conversation and row of state says which program started it, by pid
//! and start time, so dovata can end those of a program that is gone.

use dovata::memplan::record::{ASK_GROW, ASK_PIN, ASK_RESIDENT};
use dovata::memplan::record::{
    FORMAT, H_CELLS, H_CHANGE, H_CONVERSATIONS, H_FORMAT, H_RAM, H_STATES, H_TOUCHED, H_TOUCHED_N,
    TOUCHED_MOST,
};
use inkwell::values::{BasicValueEnum, FunctionValue, IntValue, PointerValue};

use super::pages::{NPAGES, SEQS, STATE};
use crate::codegen::libcache::shared::Slot;
use crate::codegen::{Cx, F};
use crate::infer::plan::Gpu;

/// `open`'s flags, which differ between Linux and macOS.
const O_RDWR: i64 = 2;
const O_CREAT: i64 = if cfg!(target_os = "macos") { 0x200 } else { 0o100 };
const O_CLOEXEC: i64 = if cfg!(target_os = "macos") { 0x0100_0000 } else { 0o2000000 };

/// `mmap`'s protection and flags: read-write, shared, and memory of the
/// program's own.
const PROT_READ_WRITE: i64 = 3;
const MAP_SHARED: i64 = 1;
const MAP_PRIVATE_ANON: i64 = if cfg!(target_os = "macos") { 0x1002 } else { 0x22 };

/// Where `struct stat` keeps the mode, the owner and the size: on macOS, on
/// Linux on ARM, and on Linux on x86.
const STAT_MODE: i64 = match (cfg!(target_os = "macos"), cfg!(target_arch = "aarch64")) {
    (true, _) => 4,
    (false, true) => 16,
    (false, false) => 24,
};
const STAT_UID: i64 = match (cfg!(target_os = "macos"), cfg!(target_arch = "aarch64")) {
    (true, _) => 16,
    (false, true) => 24,
    (false, false) => 28,
};
const STAT_SIZE: i64 = if cfg!(target_os = "macos") { 96 } else { 48 };

/// The sequences a record of the program's own, or the scripted model's, has
/// addresses for.
const SCRIPTED_MOST: i64 = 4096;

/// The sequences dovata's record has addresses for, and so the words the
/// program's own table of which wait for a batch spans.
const MOST: i64 = dovata::memplan::record::MOST_CONVERSATIONS as i64;

impl<'ctx> Cx<'ctx> {
    /// Purpose: This function returns where the program keeps the record's
    /// address, null until it is mapped.
    fn record_base(&self) -> PointerValue<'ctx> {
        self.infer_global("jade.infer.record", Slot::Ptr)
    }

    /// Purpose: This function returns word `word` of the record.
    pub(super) fn record_at(&self, f: &F<'_, 'ctx>, word: IntValue<'ctx>) -> PointerValue<'ctx> {
        f.elem(self.i64t(), f.load_ptr(self.record_base()), word)
    }

    /// Purpose: This function returns header word `k` of the record.
    pub(super) fn record_header(&self, f: &F<'_, 'ctx>, k: u64) -> PointerValue<'ctx> {
        self.record_at(f, f.i64(k as i64))
    }

    /// Purpose: This function gives the bytes of a record of the program's own,
    /// or the scripted model's: every part, with room for [`SCRIPTED_MOST`]
    /// conversations, which take memory only as they are used.
    fn record_bytes(&self) -> i64 {
        self.plan().kv_record.bytes_for(SCRIPTED_MOST as u64) as i64
    }

    /// Purpose: This function asks for room for `want` sequences in the record,
    /// with the model's lock held: dovata's grows on NVIDIA, as far as it has
    /// memory and addresses, and a record of the program's own or the scripted
    /// model's up to [`SCRIPTED_MOST`].
    ///
    /// Outputs: how many it has room for now.
    pub(super) fn record_grow(&self, f: &F<'_, 'ctx>, want: IntValue<'ctx>) -> IntValue<'ctx> {
        let count = self.record_header(f, H_CONVERSATIONS);
        match (&self.plan().kv_shared, self.plan().gpu) {
            (Some(shared), Gpu::Nvidia) => {
                self.record_ask(f, &shared.socket, [f.i64(ASK_GROW), want, f.i64(0)]);
            }
            (Some(_), _) => {}
            (None, _) => {
                let most = f.i64(SCRIPTED_MOST);
                f.store(count, f.select_int(f.slt(want, most), want, most));
            }
        }
        f.load_i64(count)
    }

    /// Purpose: This function returns `jade.infer.record.map()`, which maps the
    /// record once, before anything reads it.
    pub(super) fn record_map_fn(&self) -> FunctionValue<'ctx> {
        self.support("jade.infer.record.map", None, &[], |f| {
            let cx = f.cx;
            let base = cx.record_base();
            f.if_(f.not(f.is_null(f.load_ptr(base))), |f| f.ret_void());
            let plan = cx.plan();
            let mapped = match (&plan.kv_shared, plan.lock_dir.is_empty()) {
                (Some(shared), _) => cx.record_map_dovata(f, &shared.object),
                (None, false) => cx.record_map_file(f, &format!("{}/kv-record", plan.lock_dir)),
                (None, true) => {
                    cx.record_mmap(f, f.i64(cx.record_bytes()), MAP_PRIVATE_ANON, f.i32(-1))
                }
            };
            if plan.kv_shared.is_none() {
                cx.record_lay_out(f, mapped);
            }
            f.store(base, mapped);
            // Which of the program's sequences wait for a batch is its own.
            let batch = cx.record_mmap(f, f.i64(MOST * 8), MAP_PRIVATE_ANON, f.i32(-1));
            f.store(cx.infer_global("jade.infer.kv.batch", Slot::Ptr), batch);
            f.ret_void();
        })
    }

    /// Purpose: This function maps the record dovata made for the model, having
    /// checked that it is dovata's for this user and laid out as this program
    /// reads it.
    fn record_map_dovata(&self, f: &F<'_, 'ctx>, object: &str) -> PointerValue<'ctx> {
        let model = &self.plan().model;
        let again = format!("add the model {model} to dovata again and build the program again");
        let flags = f.i32(O_RDWR | O_CLOEXEC);
        let fd = f.call_int(
            self.objc_fn("shm_open"),
            &[self.cstr(object).into(), flags.into(), f.i32(0).into()],
        );
        f.fail_if(f.slt(fd, f.i32(0)), &format!("dovata does not hold the record of the KV cache this program was built for ({object}): {again}"));
        let size = self.record_check_owner(f, fd, object);
        let short = f.slt(size, f.i64(self.record_bytes()));
        f.fail_if(short, &format!("dovata's record of the KV cache of {model} is smaller than this program reads: {again}"));
        let p = self.record_mmap(f, size, MAP_SHARED, fd);
        f.call(self.libc("close"), &[fd.into()]);
        let format = f.load_i64(f.elem(self.i64t(), p, f.i64(H_FORMAT as i64)));
        let conversations = f.load_i64(f.elem(self.i64t(), p, f.i64(H_CONVERSATIONS as i64)));
        let other = f.or(f.ne(format, f.i64(FORMAT)), f.slt(conversations, f.i64(SEQS)));
        f.fail_if(other, &format!("dovata keeps the record of the KV cache of {model} in a way this program does not read: install the dovata that goes with this jade, then {again}"));
        p
    }

    /// Purpose: This function maps the scripted model's record, a file in its
    /// `share=` folder that the first program to open it makes.
    fn record_map_file(&self, f: &F<'_, 'ctx>, path: &str) -> PointerValue<'ctx> {
        let flags = f.i32(O_RDWR | O_CREAT | O_CLOEXEC);
        let fd = f.call_int(
            self.objc_fn("open"),
            &[self.cstr(path).into(), flags.into(), f.i32(0o600).into()],
        );
        f.fail_if(
            f.slt(fd, f.i32(0)),
            &format!("the scripted model's record of its KV cache, {path}, could not be opened"),
        );
        let size = self.record_check_owner(f, fd, path);
        let bytes = f.i64(self.record_bytes());
        f.if_(f.slt(size, bytes), |f| {
            f.call(self.objc_fn("ftruncate"), &[fd.into(), bytes.into()]);
        });
        let p = self.record_mmap(f, bytes, MAP_SHARED, fd);
        f.call(self.libc("close"), &[fd.into()]);
        p
    }

    /// Purpose: This function checks that a record's object or file belongs to
    /// this user and is open to no one else: names are shared by every user of
    /// the machine, so another could have made one first.
    ///
    /// Outputs: its size in bytes.
    fn record_check_owner(
        &self,
        f: &F<'_, 'ctx>,
        fd: IntValue<'ctx>,
        name: &str,
    ) -> IntValue<'ctx> {
        let st = f.alloca(self.i64t().array_type(32));
        let stat_ok = f.call_int(self.objc_fn("fstat"), &[fd.into(), st.into()]);
        let me = f.call_int(self.objc_fn("geteuid"), &[]);
        let theirs = f.ne(f.load_i32(f.at_c(st, STAT_UID)), me);
        let others = f.ne(f.and(f.load_i32(f.at_c(st, STAT_MODE)), f.i32(0o077)), f.i32(0));
        f.if_(f.or(f.ne(stat_ok, f.i32(0)), f.or(theirs, others)), |f| {
            f.call(self.libc("close"), &[fd.into()]);
            f.fail(&format!(
                "the record of the KV cache, {name}, does not belong to this user alone"
            ));
        });
        f.load_i64(f.at_c(st, STAT_SIZE))
    }

    /// Purpose: This function maps `bytes` of the record read-write.
    fn record_mmap(
        &self,
        f: &F<'_, 'ctx>,
        bytes: IntValue<'ctx>,
        flags: i64,
        fd: IntValue<'ctx>,
    ) -> PointerValue<'ctx> {
        let args = [
            f.null().into(),
            bytes.into(),
            f.i32(PROT_READ_WRITE).into(),
            f.i32(flags).into(),
            fd.into(),
            f.i64(0).into(),
        ];
        let p = f.call_ptr(self.objc_fn("mmap"), &args);
        let failed = f.eq(f.b.build_ptr_to_int(p, self.i64t(), "").expect("positioned"), f.i64(-1));
        f.fail_if(failed, "the record of the KV cache could not be mapped");
        p
    }

    /// Purpose: This function says whether the program asks dovata for its
    /// settings on a conversation, keeping it in VRAM and pinning its first
    /// cells, rather than writing them itself: on NVIDIA, where dovata holds
    /// the record. The scripted model, and Apple for now, write them.
    pub(super) fn record_settings_asked(&self) -> bool {
        self.plan().kv_shared.is_some() && self.plan().gpu == Gpu::Nvidia
    }

    /// Purpose: This function asks dovata, before the turn is taken, for the
    /// setting a `kv` operation makes: 16 keeps the sequence in VRAM, 17 lets
    /// it move down, and 8 pins its first `a` cells. dovata makes it with the
    /// turn lock held, in the order programs ask; the operation then does the
    /// rest, such as bringing the pages up.
    ///
    /// Inputs:
    /// - `ps`: the operation's words: what it is, `a`, `b`, and the sequence,
    ///   0 for the one that ran last.
    pub(super) fn record_ask_setting(&self, f: &F<'_, 'ctx>, ps: &[BasicValueEnum<'ctx>]) {
        let Some(shared) = self.plan().kv_shared.as_ref().filter(|_| self.record_settings_asked())
        else {
            return;
        };
        let [op, a, _, seq] = [0, 1, 2, 3].map(|i| ps[i].into_int_value());
        let h = f.select_int(f.eq(seq, f.i64(0)), f.load_i64(self.kv_current()), seq);
        let settings =
            [(16, ASK_RESIDENT, f.i64(1)), (17, ASK_RESIDENT, f.i64(0)), (8, ASK_PIN, a)];
        for (code, kind, value) in settings {
            f.if_(f.eq(op, f.i64(code)), |f| {
                self.record_ask(f, &shared.socket, [f.i64(kind), h, value]);
            });
        }
    }

    /// Purpose: This function sends dovata one request through the record's
    /// socket, its kind and two words, and gives the word it answers: -1 when
    /// dovata could not be reached.
    fn record_ask(
        &self,
        f: &F<'_, 'ctx>,
        socket: &str,
        words: [IntValue<'ctx>; 3],
    ) -> IntValue<'ctx> {
        let answer = f.var(f.i64(-1));
        let fd = f.call_int(self.cu_connect_fn(), &[self.cstr(socket).into()]);
        f.if_(f.sge(fd, f.i32(0)), |f| {
            let message = f.alloca(self.i64t().array_type(4));
            for (i, w) in words.iter().enumerate() {
                f.store(f.at_c(message, i as i64 * 8), *w);
            }
            f.store(f.at_c(message, 24), f.i64(0));
            f.call(self.libc("write"), &[fd.into(), message.into(), f.i64(32).into()]);
            let got = f.call_int(self.libc("read"), &[fd.into(), message.into(), f.i64(8).into()]);
            f.if_(f.eq(got, f.i64(8)), |f| f.store(answer, f.load_i64(message)));
            f.call(self.libc("close"), &[fd.into()]);
        });
        f.load_i64(answer)
    }

    /// Purpose: This function lays out the header of a record of the program's
    /// own, or the scripted model's, which no dovata made: its format, and room
    /// for at least [`SEQS`] sequences, more when another program asked for it.
    fn record_lay_out(&self, f: &F<'_, 'ctx>, p: PointerValue<'ctx>) {
        f.store(f.elem(self.i64t(), p, f.i64(H_FORMAT as i64)), f.i64(FORMAT));
        let count = f.elem(self.i64t(), p, f.i64(H_CONVERSATIONS as i64));
        f.if_(f.slt(f.load_i64(count), f.i64(SEQS)), |f| f.store(count, f.i64(SEQS)));
    }

    /// Purpose: This function readies the record for a program that has just
    /// taken the model's lock: it empties a record the program before left in
    /// the middle of a change, marks it as changing, and maps what another
    /// program grew the pool by.
    pub(super) fn record_enter(&self, f: &F<'_, 'ctx>) {
        let change = self.record_header(f, H_CHANGE);
        f.if_(f.ne(f.load_i64(change), f.i64(0)), |f| {
            f.call(self.record_repair_fn(), &[]);
        });
        let [pid, _] = self.record_owner(f);
        f.store(change, pid);
        f.store(self.record_header(f, H_TOUCHED_N), f.i64(0));
        self.record_catch_up(f);
    }

    /// Purpose: This function lists page `e` as one the change under way
    /// writes into, before it does.
    pub(super) fn record_touch(&self, f: &F<'_, 'ctx>, e: IntValue<'ctx>) {
        if self.plan().kv_shared.is_none() && self.plan().lock_dir.is_empty() {
            return;
        }
        let count = self.record_header(f, H_TOUCHED_N);
        let n = f.load_i64(count);
        // A page copied lists itself for its cells and again for its ids.
        let last = self.record_at(f, f.add(f.i64(H_TOUCHED as i64 - 1), n));
        let again = f.and(f.sgt(n, f.i64(0)), f.eq(f.load_i64(last), e));
        let room = f.and(f.sge(n, f.i64(0)), f.slt(n, f.i64(TOUCHED_MOST as i64)));
        f.if_(f.not(again), |f| {
            f.if_else(
                room,
                |f| {
                    f.store(self.record_at(f, f.add(f.i64(H_TOUCHED as i64), n)), e);
                    f.store(count, f.add(n, f.i64(1)));
                },
                |f| f.store(count, f.i64(-1)),
            );
        });
    }

    /// Purpose: This function returns `jade.infer.record.repair()`, which
    /// repairs a record a program left in the middle of a change: what the
    /// change wrote is let go, and the rest is counted again. A change that
    /// wrote more pages than it could list empties the record.
    fn record_repair_fn(&self) -> FunctionValue<'ctx> {
        self.support("jade.infer.record.repair", None, &[], |f| {
            let cx = f.cx;
            let n = f.load_i64(cx.record_header(f, H_TOUCHED_N));
            f.if_(f.slt(n, f.i64(0)), |f| {
                cx.record_empty(f);
                f.ret_void();
            });
            let r = &cx.plan().kv_record;
            let refs = cx.kv_refs(f);
            let zero = cx.i8t().const_zero();
            f.b.build_memset(refs, 8, zero, f.i64(r.entries() as i64 * 8)).expect("positioned");
            let twins = cx.record_at(f, f.i64(r.twins as i64));
            f.b.build_memset(twins, 8, zero, f.i64(r.pool_pages as i64 * 8)).expect("positioned");
            f.for_range(f.i64(0), cx.kv_count(f), |f, s, _| {
                f.if_(f.ne(f.load_i64(cx.kv_word(f, s, STATE)), f.i64(0)), |f| {
                    cx.kv_cut(f, s, cx.record_first_touched(f, s, n));
                    let held = f.load_i64(cx.kv_word(f, s, NPAGES));
                    f.for_range(f.i64(0), held, |f, i, _| {
                        let at = f.elem(cx.i64t(), refs, f.load_i64(cx.kv_page_at(f, s, i)));
                        f.store(at, f.add(f.load_i64(at), f.i64(1)));
                    });
                });
            });
            f.ret_void();
        })
    }

    /// Purpose: This function gives where in sequence `s`'s table the first of
    /// the `n` pages the header lists is, or how many pages it has.
    fn record_first_touched(
        &self,
        f: &F<'_, 'ctx>,
        s: IntValue<'ctx>,
        n: IntValue<'ctx>,
    ) -> IntValue<'ctx> {
        let held = f.load_i64(self.kv_word(f, s, NPAGES));
        let first = f.var(held);
        f.for_range(f.i64(0), held, |f, i, done| {
            let page = f.load_i64(self.kv_page_at(f, s, i));
            f.for_range(f.i64(0), n, |f, t, _| {
                let listed = f.load_i64(self.record_at(f, f.add(f.i64(H_TOUCHED as i64), t)));
                f.if_(f.eq(listed, page), |f| f.store(first, i));
            });
            f.if_(f.slt(f.load_i64(first), held), |f| f.br(done));
        });
        f.load_i64(first)
    }

    /// Purpose: This function gives the pid and the start time of this
    /// program, which every conversation and row of state it starts records:
    /// field 22 of `/proc/self/stat`, in clock ticks since the machine booted,
    /// as dovata's leases give it, or 0 on a system without one.
    pub(super) fn record_owner(&self, f: &F<'_, 'ctx>) -> [IntValue<'ctx>; 2] {
        let pid = f.sext(f.call_int(self.libc("getpid"), &[]), self.i64t());
        let known = self.infer_global("jade.infer.started", Slot::Word(-1));
        f.if_(f.slt(f.load_i64(known), f.i64(0)), |f| {
            f.store(known, self.record_read_start(f));
        });
        [pid, f.load_i64(known)]
    }

    /// Purpose: This function reads this program's start time from
    /// `/proc/self/stat`, 0 when it cannot.
    pub(super) fn record_read_start(&self, f: &F<'_, 'ctx>) -> IntValue<'ctx> {
        let (i8t, i32t, ptr) = (self.i8t(), self.i32t(), self.ptrt());
        let start = f.var(f.i64(0));
        let buf = f.alloca(i8t.array_type(1024));
        let flags = f.i32(O_CLOEXEC);
        let path = self.cstr("/proc/self/stat");
        let stat = f.call_int(self.objc_fn("open"), &[path.into(), flags.into(), f.i32(0).into()]);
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
                    let format = self.cstr(&format!("{}%llu", "%*s ".repeat(19)));
                    f.call(sscanf, &[f.at_c(close, 1).into(), format.into(), start.into()]);
                });
            });
        });
        f.load_i64(start)
    }

    /// Purpose: This function ends what [`Cx::record_enter`] began, before the
    /// program gives the model's lock back: it says how far the pool has grown,
    /// and that the record is whole.
    pub(super) fn record_leave(&self, f: &F<'_, 'ctx>) {
        for (word, have) in [
            (H_CELLS, self.grown_cells()),
            (H_RAM, self.grown_ram()),
            (H_STATES, self.grown_states()),
        ] {
            let at = self.record_header(f, word);
            let (known, mine) = (f.load_i64(at), f.load_i64(have));
            f.store(at, f.select_int(f.sgt(mine, known), mine, known));
        }
        f.store(self.record_header(f, H_CHANGE), f.i64(0));
    }

    /// Purpose: This function empties the record, but for its header: no
    /// conversation, no page held, no row of state that has read anything. The
    /// clock and the generations go on, so every handle to a conversation is
    /// stale.
    fn record_empty(&self, f: &F<'_, 'ctx>) {
        let r = &self.plan().kv_record;
        let conversations = f.load_i64(self.record_header(f, H_CONVERSATIONS));
        let words = f.add(
            f.i64(r.conversations as i64),
            f.mul(conversations, f.i64(r.conversation_words as i64)),
        );
        let start = self.record_at(f, f.i64(r.refs as i64));
        let bytes = f.mul(f.sub(words, f.i64(r.refs as i64)), f.i64(8));
        f.b.build_memset(start, 8, self.i8t().const_zero(), bytes).expect("positioned");
        f.store(self.kv_pin(), f.i64(0));
    }

    /// Purpose: This function maps what another program grew the pool by, as
    /// the record's header says: every page and row the record may list must be
    /// one this program can reach.
    fn record_catch_up(&self, f: &F<'_, 'ctx>) {
        if self.plan().grows.is_none() {
            return;
        }
        let tiers = [
            (H_CELLS, self.grown_cells()),
            (H_RAM, self.grown_ram()),
            (H_STATES, self.grown_states()),
        ];
        // For each: what the pool has, and whether this program has less.
        let mut wants = Vec::new();
        for (word, have) in tiers {
            let (known, mine) = (f.load_i64(self.record_header(f, word)), f.load_i64(have));
            wants.push((f.select_int(f.sgt(known, mine), known, mine), f.sgt(known, mine), have));
        }
        let [(cells, more_cells, _), (ram, more_ram, _), (states, more_states, _)] = wants[..]
        else {
            unreachable!("three tiers")
        };
        let lost =
            "dovata could not give this program the memory other programs' conversations are in";
        match self.plan().gpu {
            Gpu::Nvidia => {
                f.if_(f.or(more_cells, more_states), |f| {
                    let rc = f.call_int(self.cu_grow_fn(false), &[cells.into(), states.into()]);
                    f.fail_if(f.ne(rc, f.i64(0)), lost);
                });
                if self.plan().spill.is_some() {
                    f.if_(more_ram, |f| {
                        let rc = f.call_int(self.cu_grow_fn(true), &[ram.into(), f.i64(0).into()]);
                        f.fail_if(f.ne(rc, f.i64(0)), lost);
                    });
                }
            }
            // The scripted model's cells are only their ids, which are in the record.
            Gpu::Scripted => {
                for (want, _, have) in wants {
                    f.store(have, want);
                }
            }
            Gpu::Apple => {}
        }
    }
}
