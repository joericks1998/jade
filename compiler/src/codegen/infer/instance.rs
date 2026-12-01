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
//! Programs that share an instance take turns: each step, and each operation
//! on the cache, holds the lock on `instance-<i>.lock`, whose first 8 bytes say
//! which program used the cache last. A program that finds another's mark
//! there forgets what it thought the cache held, so its next step reads its
//! conversation again rather than trusting cells another program wrote. The
//! system gives a lock back when its program exits, however it exits.

use crate::codegen::libcache::shared::Slot;
use crate::codegen::{Cx, F};

/// `open`'s flags, which differ between Linux and macOS.
const O_RDWR: i64 = 2;
const O_CREAT: i64 = if cfg!(target_os = "macos") { 0x200 } else { 0o100 };
const O_CLOEXEC: i64 = if cfg!(target_os = "macos") { 0x0100_0000 } else { 0o2000000 };

/// `flock`'s operations, the same on both.
const LOCK_EX: i64 = 2;
const LOCK_NB: i64 = 4;
const LOCK_UN: i64 = 8;

impl<'ctx> Cx<'ctx> {
    /// Purpose: This function declares the system calls the lock takes.
    fn inst_fn(&self, name: &str) -> inkwell::values::FunctionValue<'ctx> {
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
    fn inst_open(
        &self,
        f: &F<'_, 'ctx>,
        i: inkwell::values::IntValue<'ctx>,
        what: &str,
    ) -> inkwell::values::IntValue<'ctx> {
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
    pub(super) fn infer_claim_instance(&self, f: &F<'_, 'ctx>) -> inkwell::values::IntValue<'ctx> {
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

    /// Purpose: This function takes the instance's lock for a step or an
    /// operation on the cache, and forgets what the cache held when another
    /// program used it since this one last did. Called with the model's lock
    /// held, before the model is set up as well as after.
    pub(super) fn infer_turn_begin(&self, f: &F<'_, 'ctx>) {
        let fd = f.load_i64(self.infer_global("jade.infer.lock_fd", Slot::Word(-1)));
        f.if_(f.sge(fd, f.i64(0)), |f| {
            let fd = f.trunc(fd, self.i32t());
            f.call(self.inst_fn("flock"), &[fd.into(), f.i32(LOCK_EX).into()]);
            let last = f.var(f.i64(0));
            let got = f.call_int(
                self.inst_fn("pread"),
                &[fd.into(), last.into(), f.i64(8).into(), f.i64(0).into()],
            );
            let mark = f.load_i64(self.infer_global("jade.infer.mark", Slot::Word(0)));
            let other = f.or(f.ne(got, f.i64(8)), f.ne(f.load_i64(last), mark));
            f.if_(other, |f| {
                // Nothing this program wrote is known to be there: the next step
                // reads its conversation from the start.
                for g in [
                    "jade.infer.kv_owner",
                    "jade.infer.kv_len",
                    "jade.infer.kv_pure",
                    "jade.infer.kv_pinned",
                ] {
                    f.store(self.infer_global(g, Slot::Word(0)), f.i64(0));
                }
            });
        });
    }

    /// Purpose: This function marks the cache as this program's and gives the
    /// instance's lock back, after a step or an operation on the cache.
    pub(super) fn infer_turn_end(&self, f: &F<'_, 'ctx>) {
        let fd = f.load_i64(self.infer_global("jade.infer.lock_fd", Slot::Word(-1)));
        f.if_(f.sge(fd, f.i64(0)), |f| {
            let fd = f.trunc(fd, self.i32t());
            let mark = self.infer_global("jade.infer.mark", Slot::Word(0));
            f.call(
                self.inst_fn("pwrite"),
                &[fd.into(), mark.into(), f.i64(8).into(), f.i64(0).into()],
            );
            f.call(self.inst_fn("flock"), &[fd.into(), f.i32(LOCK_UN).into()]);
        });
    }
}
