//! Signals that would end or stop the program in the middle of a step wait for
//! the step to end.
//!
//! A step holds the model's turn, and on NVIDIA it may be paging experts into
//! VRAM every program shares. A program killed there leaves pages the next step
//! fills again, and one stopped there holds the turn, so every other program on
//! the model waits until it is resumed. So the program handles each signal
//! whose default ends or stops it, where nothing else handles it already: at
//! any other time the handler does what the default would, and during a step it
//! only notes the signal, which the program then acts on as the step ends. An
//! ending signal sent twice in one step acts at once, so a long prompt never
//! keeps a program from being stopped.
//!
//! `SIGKILL` and `SIGSTOP` cannot be handled, and a crash such as `SIGSEGV`
//! comes from the instruction running, so none of them waits.

use inkwell::values::{FunctionValue, IntValue, PointerValue};
use inkwell::{AtomicOrdering, AtomicRMWBinOp};

use crate::codegen::libcache::shared::{Slot, State};
use crate::codegen::{Cx, F};

/// The signals whose default ends the program, by this system's numbers:
/// `SIGHUP`, `SIGINT`, `SIGQUIT`, `SIGPIPE`, `SIGALRM`, `SIGTERM`, `SIGXCPU`,
/// `SIGXFSZ`, `SIGVTALRM`, `SIGPROF`, `SIGUSR1` and `SIGUSR2`, and on Linux
/// `SIGSTKFLT`, `SIGIO`, `SIGPWR` and the real-time signals from 34.
#[cfg(target_os = "macos")]
const ENDING: &[i64] = &[1, 2, 3, 13, 14, 15, 24, 25, 26, 27, 30, 31];
#[cfg(not(target_os = "macos"))]
const ENDING: &[i64] = &[1, 2, 3, 10, 12, 13, 14, 15, 16, 24, 25, 26, 27, 29, 30];
#[cfg(target_os = "macos")]
const REAL_TIME: std::ops::RangeInclusive<i64> = 1..=0;
#[cfg(not(target_os = "macos"))]
const REAL_TIME: std::ops::RangeInclusive<i64> = 34..=64;

/// The signals whose default stops the program: `SIGTSTP`, `SIGTTIN` and
/// `SIGTTOU`.
#[cfg(target_os = "macos")]
const STOPPING: [i64; 3] = [18, 21, 22];
#[cfg(not(target_os = "macos"))]
const STOPPING: [i64; 3] = [20, 21, 22];

/// `SIG_UNBLOCK`, and the bytes of a `sigset_t` on any system this targets.
#[cfg(target_os = "macos")]
const SIG_UNBLOCK: i64 = 2;
#[cfg(not(target_os = "macos"))]
const SIG_UNBLOCK: i64 = 1;
const SIGSET_BYTES: u32 = 128;

/// The bytes `sigaction` may write: a `struct sigaction` on any system this
/// targets, whose handler is its first word.
const SIGACTION_BYTES: u32 = 256;

impl<'ctx> Cx<'ctx> {
    /// Purpose: This function returns one of the words the handler and the
    /// steps share, which every model of the program shares too: `steps`, the
    /// steps under way, and `noted`, the signals noted during them, bit
    /// `sig - 1` for each.
    fn signal_word(&self, what: &str) -> PointerValue<'ctx> {
        self.state(&format!("jade.sig.{what}"), State::aligned(Slot::Word(0))).as_pointer_value()
    }

    /// Purpose: This function returns `jade.infer.signal.install()`, which
    /// installs the handler, once for the program, for each signal whose
    /// default ends or stops it and that nothing handles or ignores yet.
    pub(super) fn signal_install_fn(&self) -> FunctionValue<'ctx> {
        self.support("jade.infer.signal.install", None, &[], |f| {
            let cx = f.cx;
            let installed = cx.signal_word("installed");
            f.if_(f.ne(f.load_i64(installed), f.i64(0)), |f| f.ret_void());
            f.store(installed, f.i64(1));
            let (i32t, ptr) = (cx.i32t(), cx.ptrt());
            let ty = i32t.fn_type(&[i32t.into(), ptr.into(), ptr.into()], false);
            let sigaction = cx.ext("sigaction", ty);
            let handler = cx.signal_held_fn().as_global_value().as_pointer_value();
            let now = f.alloca(cx.i8t().array_type(SIGACTION_BYTES));
            for sig in ENDING.iter().copied().chain(REAL_TIME).chain(STOPPING) {
                f.call(sigaction, &[f.i32(sig).into(), f.null().into(), now.into()]);
                // SIG_DFL is a null handler.
                f.if_(f.is_null(f.load_ptr(now)), |f| {
                    f.call(cx.libc("signal"), &[f.i32(sig).into(), handler.into()]);
                });
            }
            f.ret_void();
        })
    }

    /// Purpose: This function marks a step begun: a signal that would end or
    /// stop the program waits for it.
    pub(super) fn infer_step_enter(&self, f: &F<'_, 'ctx>) {
        f.atomic_add(self.signal_word("steps"), 1);
    }

    /// Purpose: This function marks a step over, and acts on the signals noted
    /// during the steps once none is under way.
    pub(super) fn infer_step_leave(&self, f: &F<'_, 'ctx>) {
        let before = f.atomic_add(self.signal_word("steps"), -1);
        f.if_(f.eq(before, f.i64(1)), |f| {
            f.call(self.signal_noted_fn(), &[]);
        });
    }

    /// Purpose: This function says whether `sig` is one whose default stops
    /// the program.
    fn signal_stops(&self, f: &F<'_, 'ctx>, sig: IntValue<'ctx>) -> IntValue<'ctx> {
        let [a, b, c] = STOPPING.map(|s| f.eq(sig, f.i32(s)));
        f.or(a, f.or(b, c))
    }

    /// Purpose: This function returns `jade.infer.signal.default(sig)`, which
    /// does what the signal's default would: sent again with the default action,
    /// and unblocked, as it is while its own handler runs, it ends the program,
    /// or stops it until it is resumed, or does nothing where the system drops
    /// it, as it does a stop for a program with no shell to resume it. Then the
    /// handler is back.
    fn signal_default_fn(&self) -> FunctionValue<'ctx> {
        self.support("jade.infer.signal.default", None, &[self.i32t().into()], |f| {
            let cx = f.cx;
            let sig = f.param_int(0);
            let (i32t, ptr) = (cx.i32t(), cx.ptrt());
            f.call(cx.libc("signal"), &[sig.into(), f.null().into()]);
            let set = f.alloca(cx.i8t().array_type(SIGSET_BYTES));
            let set_ty = i32t.fn_type(&[ptr.into()], false);
            f.call(cx.ext("sigemptyset", set_ty), &[set.into()]);
            let add_ty = i32t.fn_type(&[ptr.into(), i32t.into()], false);
            f.call(cx.ext("sigaddset", add_ty), &[set.into(), sig.into()]);
            let mask_ty = i32t.fn_type(&[i32t.into(), ptr.into(), ptr.into()], false);
            let args = [f.i32(SIG_UNBLOCK).into(), set.into(), f.null().into()];
            f.call(cx.ext("pthread_sigmask", mask_ty), &args);
            let raise = cx.ext("raise", i32t.fn_type(&[i32t.into()], false));
            f.call(raise, &[sig.into()]);
            let handler = cx.signal_held_fn().as_global_value().as_pointer_value();
            f.call(cx.libc("signal"), &[sig.into(), handler.into()]);
            f.ret_void();
        })
    }

    /// Purpose: This function returns `jade.infer.signal.held(sig)`, the
    /// handler: it notes the signal during a step, and otherwise does what the
    /// default would, as it also does for an ending signal noted already.
    fn signal_held_fn(&self) -> FunctionValue<'ctx> {
        self.support("jade.infer.signal.held", None, &[self.i32t().into()], |f| {
            let cx = f.cx;
            let sig = f.param_int(0);
            let stops = cx.signal_stops(f, sig);
            let steps = f.atomic_add(cx.signal_word("steps"), 0);
            let bit = f.shl(f.i64(1), f.sext(f.sub(sig, f.i32(1)), cx.i64t()));
            f.if_(f.ne(steps, f.i64(0)), |f| {
                let before =
                    f.b.build_atomicrmw(
                        AtomicRMWBinOp::Or,
                        cx.signal_word("noted"),
                        bit,
                        AtomicOrdering::AcquireRelease,
                    )
                    .expect("positioned");
                let again = f.ne(f.and(before, bit), f.i64(0));
                f.if_(f.not(f.and(again, f.not(stops))), |f| f.ret_void());
            });
            f.call(cx.signal_default_fn(), &[sig.into()]);
            f.ret_void();
        })
    }

    /// Purpose: This function returns `jade.infer.signal.noted()`, which does
    /// for each signal noted during the steps what its default would.
    fn signal_noted_fn(&self) -> FunctionValue<'ctx> {
        self.support("jade.infer.signal.noted", None, &[], |f| {
            let cx = f.cx;
            let noted =
                f.b.build_atomicrmw(
                    AtomicRMWBinOp::Xchg,
                    cx.signal_word("noted"),
                    f.i64(0),
                    AtomicOrdering::AcquireRelease,
                )
                .expect("positioned");
            f.if_(f.eq(noted, f.i64(0)), |f| f.ret_void());
            let i = f.var(f.i64(0));
            f.while_(
                |f| f.slt(f.load_i64(i), f.i64(64)),
                |f, _| {
                    let at = f.load_i64(i);
                    f.store(i, f.add(at, f.i64(1)));
                    let bit = f.shl(f.i64(1), at);
                    f.if_(f.ne(f.and(noted, bit), f.i64(0)), |f| {
                        let sig = f.trunc(f.add(at, f.i64(1)), cx.i32t());
                        f.call(cx.signal_default_fn(), &[sig.into()]);
                    });
                },
            );
            f.ret_void();
        })
    }
}
