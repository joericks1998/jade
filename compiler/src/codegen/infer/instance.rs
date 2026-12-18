//! Which instance of the model a program runs, and the lock that lets programs
//! share one.
//!
//! dovata may hold a model for several programs at once (`dovata add
//! --instances N`): the weights once, and for each instance a KV cache, its
//! spilled cells and a scratch arena of its own (`infer::plan::InferPlan::
//! instances`). When it maps the model a program claims a free instance, with a
//! lock on `instance-<i>.claim` in the model's directory that it holds until it
//! exits, and maps that instance's regions in place of instance 0's. With every
//! instance claimed it shares one, `pid % N`.
//!
//! Programs that share an instance take turns. A step holds the lock on
//! `instance-<i>.lock`, whose file says which program the cache is for: that
//! program's mark, when its last step ended, when its turn began, and the
//! longest step of the turn. A program that takes the turn forgets what it
//! thought the cache held, and reads its conversation again rather than
//! trusting cells another program wrote.
//!
//! Reading again is what a turn costs, so a turn lasts many steps: passed at
//! every step, two programs would each read their whole prompt for each token.
//! The turn ends when its program's reply does, when the program has run no
//! step for as long as its longest one, at most [`IDLE_MOST_NS`], or, with
//! another waiting, after [`TURN_STEPS`] times its longest step. None of it
//! needs the program that has the turn to do anything, so one that waits for
//! another program's output, or that was killed, holds no one up for long.

use inkwell::values::{FunctionValue, IntValue, PointerValue};

use crate::codegen::libcache::shared::Slot;
use crate::codegen::{Cx, F};
use crate::infer::plan::Gpu;

/// `open`'s flags, which differ between Linux and macOS.
const O_RDWR: i64 = 2;
const O_CREAT: i64 = if cfg!(target_os = "macos") { 0x200 } else { 0o100 };
const O_CLOEXEC: i64 = if cfg!(target_os = "macos") { 0x0100_0000 } else { 0o2000000 };

/// `flock`'s operations, the same on both.
const LOCK_EX: i64 = 2;
const LOCK_NB: i64 = 4;
const LOCK_UN: i64 = 8;

/// The clock turns are timed by, which every program on the machine shares and
/// no one sets.
const CLOCK_MONOTONIC: i64 = if cfg!(target_os = "macos") { 6 } else { 1 };

/// Where the lock file holds each of its words: the mark of the program whose
/// turn it is, when its last step ended, 0 once its reply has, when the turn
/// began, and its longest step, in nanoseconds; and, written without the lock,
/// when a program last waited for the turn.
const MARK: i64 = 0;
const LAST: i64 = 8;
const SINCE: i64 = 16;
const LONGEST: i64 = 24;
const WAITED: i64 = 32;
const TURN_BYTES: i64 = 40;

/// A program with the turn may go this long without a step before another takes
/// it, at least and at most: its longest step in between.
const IDLE_LEAST_NS: i64 = 50_000_000;
const IDLE_MOST_NS: i64 = 2_000_000_000;

/// How long a turn lasts while another program waits: this many times its
/// longest step, and at least this long.
const TURN_STEPS: i64 = 4;
const TURN_LEAST_NS: i64 = 1_000_000_000;

/// How long a program waiting for the turn sleeps between looks, and how long
/// after its last look it still counts as waiting.
const LOOK_NS: i64 = 2_000_000;
const WAITING_NS: i64 = 100_000_000;

impl<'ctx> Cx<'ctx> {
    /// Purpose: This function declares the system calls the lock takes.
    fn inst_fn(&self, name: &str) -> FunctionValue<'ctx> {
        let (i32t, i64t, ptr) = (self.i32t(), self.i64t(), self.ptrt());
        let ty = match name {
            "flock" => i32t.fn_type(&[i32t.into(), i32t.into()], false),
            "pread" | "pwrite" => {
                i64t.fn_type(&[i32t.into(), ptr.into(), i64t.into(), i64t.into()], false)
            }
            other => panic!("the instance lock calls no {other}"),
        };
        self.ext(name, ty)
    }

    /// Purpose: This function opens `instance-<i>.<what>` in the model's
    /// directory, made if it is not there, and gives its descriptor, or -1.
    fn inst_open(&self, f: &F<'_, 'ctx>, i: IntValue<'ctx>, what: &str) -> IntValue<'ctx> {
        let path = f.alloca(self.i8t().array_type(1024));
        let dir = self.plan().lock_dir.clone();
        let n = f.call_int(
            self.libc("snprintf"),
            &[
                path.into(),
                f.i64(1024).into(),
                self.cstr(&format!("%s/instance-%lld.{what}")).into(),
                self.cstr(&dir).into(),
                i.into(),
            ],
        );
        f.fail_if(
            f.or(f.sle(n, f.i32(0)), f.sge(n, f.i32(1024))),
            "the model's directory has too long a path",
        );
        let fd = f.call_int(
            self.objc_fn("open"),
            &[path.into(), f.i32(O_RDWR | O_CREAT | O_CLOEXEC).into(), f.i32(0o600).into()],
        );
        f.sext(fd, self.i64t())
    }

    /// Purpose: This function claims the instance of the model this program runs,
    /// when it maps the model: the first one no other program has claimed, held
    /// until the program exits, or, with every one claimed, instance `pid % N`.
    /// It opens that instance's lock, and makes the program's mark, its pid and
    /// the time, which it writes there after each turn.
    ///
    /// Outputs: the instance, from 0, which it also keeps in
    /// `jade.infer.instance`.
    pub(super) fn infer_claim_instance(&self, f: &F<'_, 'ctx>) -> IntValue<'ctx> {
        let n = (self.plan().instances.len() + 1) as i64;
        let i32t = self.i32t();
        let chosen = f.var(f.i64(-1));
        let flock = self.inst_fn("flock");
        if n > 1 {
            f.for_range(f.i64(0), f.i64(n), |f, i, done| {
                let fd = self.inst_open(f, i, "claim");
                f.if_(f.sge(fd, f.i64(0)), |f| {
                    let got = f.call_int(
                        flock,
                        &[f.trunc(fd, i32t).into(), f.i32(LOCK_EX | LOCK_NB).into()],
                    );
                    f.if_else(
                        f.eq(got, f.i32(0)),
                        |f| {
                            // Held until the program exits: the descriptor stays open.
                            f.store(chosen, i);
                            f.br(done);
                        },
                        |f| {
                            f.call(self.libc("close"), &[f.trunc(fd, i32t).into()]);
                        },
                    );
                });
            });
        }
        let pid = f.sext(f.call_int(self.libc("getpid"), &[]), self.i64t());
        let shared = f.srem(pid, f.i64(n));
        let inst = f.select_int(f.slt(f.load_i64(chosen), f.i64(0)), shared, f.load_i64(chosen));
        f.store(self.infer_global("jade.infer.instance", Slot::Word(0)), inst);
        let fd = self.inst_open(f, inst, "lock");
        f.store(self.infer_global("jade.infer.lock_fd", Slot::Word(-1)), fd);
        // The mark: the pid above the time's low bits, new for each run.
        let ts = f.alloca(self.i64t().array_type(2));
        f.call(self.libc("clock_gettime"), &[f.i32(0).into(), ts.into()]);
        let nsec = f.load_i64(f.at_c(ts, 8));
        let sec = f.load_i64(ts);
        let mark = f.or(
            f.shl(pid, f.i64(40)),
            f.and(f.add(f.mul(sec, f.i64(1_000_000_000)), nsec), f.i64((1 << 40) - 1)),
        );
        f.store(self.infer_global("jade.infer.mark", Slot::Word(0)), f.or(mark, f.i64(1)));
        inst
    }

    /// Purpose: This function gives the time turns are measured by.
    fn turn_now(&self, f: &F<'_, 'ctx>) -> IntValue<'ctx> {
        let ts = f.alloca(self.i64t().array_type(2));
        f.call(self.libc("clock_gettime"), &[f.i32(CLOCK_MONOTONIC).into(), ts.into()]);
        let seconds = f.mul(f.load_i64(ts), f.i64(1_000_000_000));
        f.add(seconds, f.load_i64(f.at_c(ts, 8)))
    }

    /// Purpose: This function returns this program's copy of the lock file's
    /// words, as it last read or wrote them.
    fn turn_word(&self, f: &F<'_, 'ctx>, at: i64) -> PointerValue<'ctx> {
        let words = Slot::Words((TURN_BYTES / 8) as u32);
        f.at_c(self.infer_global("jade.infer.turn", words), at)
    }

    /// Purpose: This function reads or writes the lock file's words from `at`
    /// up to `end`. Words a new file does not have yet read as 0.
    fn turn_file(&self, f: &F<'_, 'ctx>, call: &str, fd: IntValue<'ctx>, (at, end): (i64, i64)) {
        let args =
            [fd.into(), self.turn_word(f, at).into(), f.i64(end - at).into(), f.i64(at).into()];
        f.call(self.inst_fn(call), &args);
    }

    /// Purpose: This function returns `jade.infer.turn.begin()`, which takes the
    /// turn on the instance for a step, waiting while it is another program's,
    /// and returns with the instance's lock held. A turn it did not have already
    /// starts with nothing known of the cache.
    fn turn_begin_fn(&self) -> FunctionValue<'ctx> {
        self.support("jade.infer.turn.begin", None, &[], |f| {
            let cx = f.cx;
            let fd = f.load_i64(cx.infer_global("jade.infer.lock_fd", Slot::Word(-1)));
            f.if_(f.slt(fd, f.i64(0)), |f| f.ret_void());
            let fd = f.trunc(fd, cx.i32t());
            let mark = f.load_i64(cx.infer_global("jade.infer.mark", Slot::Word(0)));
            let word = |f: &F<'_, 'ctx>, at: i64| f.load_i64(cx.turn_word(f, at));
            let ts = f.alloca(cx.i64t().array_type(2));
            f.store(f.at_c(ts, 0), f.i64(0));
            f.store(f.at_c(ts, 8), f.i64(LOOK_NS));
            f.while_(
                |f| f.bool(true),
                |f, _| {
                    let args = [fd.into(), f.i32(LOCK_EX | LOCK_NB).into()];
                    let got = f.eq(f.call_int(cx.inst_fn("flock"), &args), f.i32(0));
                    // Read without the lock too: a program whose steps follow
                    // each other closely is rarely found without it.
                    cx.turn_file(f, "pread", fd, (MARK, TURN_BYTES));
                    let now = cx.turn_now(f);
                    f.if_(got, |f| {
                        let longest = word(f, LONGEST);
                        let lasted = f.sub(now, word(f, SINCE));
                        let most = cx.at_least(f, f.mul(longest, f.i64(TURN_STEPS)), TURN_LEAST_NS);
                        let spent = f.sgt(lasted, most);
                        f.if_else(
                            f.eq(word(f, MARK), mark),
                            |f| {
                                // Its own, unless it is spent and another waits.
                                let waited = word(f, WAITED);
                                let recent = f.slt(f.sub(now, waited), f.i64(WAITING_NS));
                                let wanted = f.and(recent, f.sgt(waited, word(f, SINCE)));
                                f.if_(f.not(f.and(spent, wanted)), |f| {
                                    f.store(cx.turn_word(f, LAST), now);
                                    f.ret_void();
                                });
                            },
                            |f| {
                                let last = word(f, LAST);
                                let still = f.sub(now, last);
                                let idle = cx.at_least(f, longest, IDLE_LEAST_NS);
                                let long = f.sgt(idle, f.i64(IDLE_MOST_NS));
                                let idle = f.select_int(long, f.i64(IDLE_MOST_NS), idle);
                                let over = f.or(f.eq(last, f.i64(0)), f.sgt(still, idle));
                                // A time to come is from before the machine started.
                                let stale = f.slt(still, f.i64(0));
                                f.if_(f.or(f.or(over, stale), spent), |f| {
                                    f.store(cx.turn_word(f, MARK), mark);
                                    f.store(cx.turn_word(f, LAST), now);
                                    f.store(cx.turn_word(f, SINCE), now);
                                    f.store(cx.turn_word(f, LONGEST), f.i64(0));
                                    f.store(cx.turn_word(f, WAITED), f.i64(0));
                                    // Before the cache changes, so no program
                                    // trusts it if this one is killed in the step.
                                    cx.turn_file(f, "pwrite", fd, (MARK, TURN_BYTES));
                                    cx.kv_forget_all(f);
                                    f.ret_void();
                                });
                            },
                        );
                        f.call(cx.inst_fn("flock"), &[fd.into(), f.i32(LOCK_UN).into()]);
                    });
                    // One that gives its turn up is not waiting for it yet.
                    f.if_(f.ne(word(f, MARK), mark), |f| {
                        f.store(cx.turn_word(f, WAITED), now);
                        cx.turn_file(f, "pwrite", fd, (WAITED, TURN_BYTES));
                    });
                    // Waiting is not a step: a signal noted meanwhile acts now.
                    cx.infer_step_leave(f);
                    cx.infer_step_enter(f);
                    f.call(cx.libc("nanosleep"), &[ts.into(), f.null().into()]);
                },
            );
            f.b.build_unreachable().expect("positioned");
        })
    }

    /// Purpose: This function gives `v`, or `least` when it is less.
    fn at_least(&self, f: &F<'_, 'ctx>, v: IntValue<'ctx>, least: i64) -> IntValue<'ctx> {
        f.select_int(f.slt(v, f.i64(least)), f.i64(least), v)
    }

    /// Purpose: This function takes the turn on the instance for a step or an
    /// operation that moves the cache's cells. Called with the model's lock
    /// held, before the model is set up as well as after.
    pub(super) fn infer_turn_begin(&self, f: &F<'_, 'ctx>) {
        self.infer_step_enter(f);
        f.call(self.turn_begin_fn(), &[]);
    }

    /// Purpose: This function writes that the program's step is over, and gives
    /// the instance's lock back. The turn stays the program's.
    pub(super) fn infer_turn_end(&self, f: &F<'_, 'ctx>) {
        if self.plan().gpu == Gpu::Nvidia && self.kv_copies_ahead() {
            self.cu_copies_done(f);
        }
        let fd = f.load_i64(self.infer_global("jade.infer.lock_fd", Slot::Word(-1)));
        f.if_(f.sge(fd, f.i64(0)), |f| {
            let fd = f.trunc(fd, self.i32t());
            let now = self.turn_now(f);
            let (last, longest) = (self.turn_word(f, LAST), self.turn_word(f, LONGEST));
            let took = f.sub(now, f.load_i64(last));
            let most = f.load_i64(longest);
            f.store(longest, f.select_int(f.sgt(took, most), took, most));
            f.store(last, now);
            self.turn_file(f, "pwrite", fd, (MARK, WAITED));
            f.call(self.inst_fn("flock"), &[fd.into(), f.i32(LOCK_UN).into()]);
        });
        self.infer_step_leave(f);
    }

    /// Purpose: This function readies an operation that only looks at what the
    /// program's sequences hold, or lets them go. It waits for no turn: when the
    /// turn is another program's, the sequences hold nothing.
    ///
    /// Outputs: 1 when the turn is this program's, and the instance's lock is
    /// held until [`Cx::infer_look_end`], else 0.
    pub(super) fn infer_look_begin(&self, f: &F<'_, 'ctx>) -> IntValue<'ctx> {
        let held = f.var(f.i64(0));
        let fd = f.load_i64(self.infer_global("jade.infer.lock_fd", Slot::Word(-1)));
        f.if_(f.sge(fd, f.i64(0)), |f| {
            let fd = f.trunc(fd, self.i32t());
            let mark = f.load_i64(self.infer_global("jade.infer.mark", Slot::Word(0)));
            let mine = |f: &F<'_, 'ctx>| {
                self.turn_file(f, "pread", fd, (MARK, TURN_BYTES));
                f.eq(f.load_i64(self.turn_word(f, MARK)), mark)
            };
            // Read before the lock is asked for, which another program's step
            // may hold for long.
            f.if_(mine(f), |f| {
                f.call(self.inst_fn("flock"), &[fd.into(), f.i32(LOCK_EX).into()]);
                f.if_else(
                    mine(f),
                    |f| f.store(held, f.i64(1)),
                    |f| {
                        f.call(self.inst_fn("flock"), &[fd.into(), f.i32(LOCK_UN).into()]);
                    },
                );
            });
            f.if_(f.eq(f.load_i64(held), f.i64(0)), |f| self.kv_forget_all(f));
        });
        f.load_i64(held)
    }

    /// Purpose: This function ends what [`Cx::infer_look_begin`] began.
    ///
    /// Inputs:
    /// - `held`: what it gave.
    /// - `over`: whether a reply ended and no other is going on, so the turn
    ///   does too.
    pub(super) fn infer_look_end(
        &self,
        f: &F<'_, 'ctx>,
        held: IntValue<'ctx>,
        over: IntValue<'ctx>,
    ) {
        f.if_(f.ne(held, f.i64(0)), |f| {
            let fd = f.load_i64(self.infer_global("jade.infer.lock_fd", Slot::Word(-1)));
            let fd = f.trunc(fd, self.i32t());
            f.if_(over, |f| {
                f.store(self.turn_word(f, LAST), f.i64(0));
                self.turn_file(f, "pwrite", fd, (LAST, SINCE));
            });
            f.call(self.inst_fn("flock"), &[fd.into(), f.i32(LOCK_UN).into()]);
        });
    }
}
