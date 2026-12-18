//! Handles: the running output of an `async pipe fn`.
//!
//! Calling an `async pipe fn` makes a *channel* and a job that runs the
//! function's body on a thread of its own, outside `max_tasks()`, since a
//! producer such as a child process may run for as long as the program does.
//! The body's `yield` puts a value in the channel's ring buffer and waits
//! while the buffer is full; `?h` takes them out in order. The task lock and
//! condition variable guard the channel, as they guard jobs.
//!
//! A channel is `{ i64 rc, i64 cancel, i64 attached, ptr job, i64 head, i64
//! count, ptr buf }`, its buffer `CAP` values of the element type. It holds
//! its job, so once the producer has finished and the buffer is empty, `?h`
//! settles the job and a raise inside the producer reaches the consumer.
//!
//! See `design/v2-pipe-fns-and-processes.md`.

use inkwell::values::{FunctionValue, IntValue, PointerValue};

use super::{CANCEL as JOB_CANCEL, DONE, STATE};
use crate::codegen::{Cx, F};
use crate::mir::{Ty, is_heap};

/// Byte offsets in a channel.
const CANCEL: i64 = 8;
const ATTACHED: i64 = 16;
const JOB: i64 = 24;
const HEAD: i64 = 32;
const COUNT: i64 = 40;
const BUF: i64 = 48;
const SIZE: i64 = 56;

/// How many 10 ms ticks `stop()` waits for a stopped producer to finish: two
/// seconds, past `sh.spawn`'s one-second grace before `SIGKILL`.
const STOP_WAIT_TICKS: i64 = 200;

/// How many values a producer may run ahead of its consumer.
pub const CAP: i64 = 64;

impl<'ctx> Cx<'ctx> {
    /// Purpose: This function returns `jade.chan.new.<T>() -> chan`: an empty
    /// channel with one reference, and no job yet.
    pub fn chan_new_fn(&self, t: &Ty) -> FunctionValue<'ctx> {
        let name = format!("jade.chan.new.{}", crate::codegen::memory::rc::key(t));
        let t = t.clone();
        self.support(&name, Some(self.ptrt().into()), &[], |f| {
            let ch = f.call_ptr(f.cx.libc("malloc"), &[f.i64(SIZE).into()]);
            f.store(ch, f.i64(1));
            for off in [CANCEL, ATTACHED, HEAD, COUNT] {
                f.store(f.at_c(ch, off), f.i64(0));
            }
            f.store(f.at_c(ch, JOB), f.null());
            let es = f.size_of(f.cx.llty(&t));
            let bytes = f.mul(es, f.i64(CAP));
            let buf = f.call_ptr(f.cx.libc("malloc"), &[bytes.into()]);
            f.store(f.at_c(ch, BUF), buf);
            f.ret(ch);
        })
    }

    /// Purpose: This function returns `jade.chan.send.<T>(chan, v) -> bool`:
    /// put a value in the buffer, waiting while it is full. False, with the
    /// value released, when the handle was stopped.
    pub fn chan_send_fn(&self, t: &Ty) -> FunctionValue<'ctx> {
        let name = format!("jade.chan.send.{}", crate::codegen::memory::rc::key(t));
        let t = t.clone();
        let params = [self.ptrt().into(), self.llty(&t).into()];
        self.support(&name, Some(self.i1t().into()), &params, |f| {
            let ch = f.param_ptr(0);
            let v = f.param(1);
            f.lock();
            f.while_(
                |f| {
                    let full = f.sge(f.load_i64(f.at_c(ch, COUNT)), f.i64(CAP));
                    f.and(full, f.not(f.chan_stopped(ch)))
                },
                |f, _| f.wait(),
            );
            f.if_(f.chan_stopped(ch), |f| {
                f.unlock();
                if is_heap(&t) {
                    f.release(&t, v);
                }
                f.ret(f.bool(false));
            });
            let count = f.load_i64(f.at_c(ch, COUNT));
            let at = f.urem(f.add(f.load_i64(f.at_c(ch, HEAD)), count), f.i64(CAP));
            f.store(f.chan_slot(&t, ch, at), v);
            f.store(f.at_c(ch, COUNT), f.add(count, f.i64(1)));
            f.broadcast();
            f.unlock();
            f.ret(f.bool(true));
        })
    }

    /// Purpose: This function returns `jade.chan.next(chan) -> bool`: wait for
    /// a value; false once the producer has finished and the buffer is empty.
    pub fn chan_next_fn(&self) -> FunctionValue<'ctx> {
        self.support("jade.chan.next", Some(self.i1t().into()), &[self.ptrt().into()], |f| {
            let ch = f.param_ptr(0);
            f.lock();
            f.while_(
                |f| {
                    let empty = f.eq(f.load_i64(f.at_c(ch, COUNT)), f.i64(0));
                    f.and(empty, f.not(f.chan_finished(ch)))
                },
                |f, _| f.wait(),
            );
            let some = f.sgt(f.load_i64(f.at_c(ch, COUNT)), f.i64(0));
            f.unlock();
            f.ret(some);
        })
    }

    /// Purpose: This function returns `jade.chan.take.<T>(chan) -> T`: the
    /// oldest value, owned, after `next` said there is one.
    pub fn chan_take_fn(&self, t: &Ty) -> FunctionValue<'ctx> {
        let name = format!("jade.chan.take.{}", crate::codegen::memory::rc::key(t));
        let t = t.clone();
        self.support(&name, Some(self.llty(&t)), &[self.ptrt().into()], |f| {
            let ch = f.param_ptr(0);
            f.lock();
            let head = f.load_i64(f.at_c(ch, HEAD));
            let v = f.load(f.cx.llty(&t), f.chan_slot(&t, ch, head));
            f.store(f.at_c(ch, HEAD), f.urem(f.add(head, f.i64(1)), f.i64(CAP)));
            f.store(f.at_c(ch, COUNT), f.sub(f.load_i64(f.at_c(ch, COUNT)), f.i64(1)));
            f.broadcast();
            f.unlock();
            f.ret(v);
        })
    }

    /// Purpose: This function returns `jade.chan.attach(chan)`: make the
    /// caller the one consumer, raising `PipeBusy` when another is attached.
    pub fn chan_attach_fn(&self) -> FunctionValue<'ctx> {
        self.support("jade.chan.attach", None, &[self.ptrt().into()], |f| {
            let ch = f.param_ptr(0);
            f.lock();
            let busy = f.ne(f.load_i64(f.at_c(ch, ATTACHED)), f.i64(0));
            f.if_(busy, |f| {
                f.unlock();
                f.raise(
                    "PipeBusy: this handle already has a consumer; one `?h` reads it at a time",
                );
                f.ret_void();
            });
            f.store(f.at_c(ch, ATTACHED), f.i64(1));
            f.unlock();
            f.ret_void();
        })
    }

    /// Purpose: This function returns `jade.chan.detach(chan)`, which lets
    /// another `?h` attach.
    pub fn chan_detach_fn(&self) -> FunctionValue<'ctx> {
        self.support("jade.chan.detach", None, &[self.ptrt().into()], |f| {
            let ch = f.param_ptr(0);
            f.lock();
            f.store(f.at_c(ch, ATTACHED), f.i64(0));
            f.unlock();
            f.ret_void();
        })
    }

    /// Purpose: This function returns `jade.chan.finish(chan)`: after the last
    /// value, raise what the producer raised, if it did.
    pub fn chan_finish_fn(&self) -> FunctionValue<'ctx> {
        self.support("jade.chan.finish", None, &[self.ptrt().into()], |f| {
            let ch = f.param_ptr(0);
            let job = f.load_ptr(f.at_c(ch, JOB));
            // A stopped producer ends with `Cancelled`, which is its own
            // business, not the consumer's.
            f.if_(f.not(f.chan_stopped(ch)), |f| f.settle(job, true));
            f.ret_void();
        })
    }

    /// Purpose: This function returns `jade.chan.stop(chan)`: cancel the
    /// producer. Its next `yield` raises `Cancelled` inside it, so its own
    /// `try` can clean up, and a consumer waiting on it sees the end.
    ///
    /// It returns once the producer has finished, its clean-up included, or
    /// after [`STOP_WAIT_TICKS`] ticks of 10 ms when it has not. Returning at
    /// once let a program end before the clean-up ran: `sh.spawn`'s producer
    /// ends its child there, and on macOS, which has no `PR_SET_PDEATHSIG`,
    /// the child outlived the program.
    pub fn chan_stop_fn(&self) -> FunctionValue<'ctx> {
        self.support("jade.chan.stop", None, &[self.ptrt().into()], |f| {
            let ch = f.param_ptr(0);
            f.lock();
            f.store(f.at_c(ch, CANCEL), f.i64(1));
            let job = f.load_ptr(f.at_c(ch, JOB));
            // Atomic, as the producer reads it without the lock.
            f.if_(f.not(f.is_null(job)), |f| f.store_i64_atomic(f.at_c(job, JOB_CANCEL), f.i64(1)));
            f.broadcast();
            f.unlock();
            f.if_(f.is_null(job), |f| f.ret_void());
            let left = f.var(f.i64(STOP_WAIT_TICKS));
            f.while_(
                |f| f.sgt(f.load_i64(left), f.i64(0)),
                |f, _| {
                    f.lock();
                    let done = f.sge(f.load_i64(f.at_c(job, STATE)), f.i64(DONE));
                    f.unlock();
                    f.if_(done, |f| f.ret_void());
                    f.call(f.cx.sleep_fn(), &[f.f64(0.01).into()]);
                    f.store(left, f.sub(f.load_i64(left), f.i64(1)));
                },
            );
            f.ret_void();
        })
    }

    /// Purpose: This function returns `jade.chan.running(chan) -> bool`:
    /// whether the producer has not finished.
    pub fn chan_running_fn(&self) -> FunctionValue<'ctx> {
        self.support("jade.chan.running", Some(self.i1t().into()), &[self.ptrt().into()], |f| {
            let ch = f.param_ptr(0);
            f.lock();
            let r = f.not(f.chan_finished(ch));
            f.unlock();
            f.ret(r);
        })
    }

    /// Purpose: This function returns `jade.chan.free.<T>(chan)`, which frees
    /// a channel whose count reached zero: the values never taken, the
    /// buffer, and its reference to the job.
    pub fn chan_free_fn(&self, t: &Ty) -> FunctionValue<'ctx> {
        let name = format!("jade.chan.free.{}", crate::codegen::memory::rc::key(t));
        let t = t.clone();
        self.support(&name, None, &[self.ptrt().into()], |f| {
            let ch = f.param_ptr(0);
            if is_heap(&t) {
                let head = f.load_i64(f.at_c(ch, HEAD));
                let count = f.load_i64(f.at_c(ch, COUNT));
                f.for_range(f.i64(0), count, |f, i, _| {
                    let at = f.urem(f.add(head, i), f.i64(CAP));
                    let v = f.load(f.cx.llty(&t), f.chan_slot(&t, ch, at));
                    f.release(&t, v);
                });
            }
            f.call(f.cx.libc("free"), &[f.load_ptr(f.at_c(ch, BUF)).into()]);
            let job = f.load_ptr(f.at_c(ch, JOB));
            f.release(&Ty::Future(Box::new(Ty::Nil)), job.into());
            f.call(f.cx.libc("free"), &[ch.into()]);
            f.ret_void();
        })
    }
}

impl<'a, 'ctx> F<'a, 'ctx> {
    /// Purpose: This function waits on the task condition variable, with the
    /// task lock held.
    fn wait(&self) {
        self.call(
            self.cx.libc("pthread_cond_wait"),
            &[self.cx.task_cond().into(), self.cx.task_mutex().into()],
        );
    }

    /// Purpose: This function gives a buffer slot's address.
    fn chan_slot(&self, t: &Ty, ch: PointerValue<'ctx>, i: IntValue<'ctx>) -> PointerValue<'ctx> {
        let buf = self.load_ptr(self.at_c(ch, BUF));
        self.elem(self.cx.llty(t), buf, i)
    }

    /// Purpose: This function says whether the handle was stopped, with the
    /// task lock held.
    fn chan_stopped(&self, ch: PointerValue<'ctx>) -> IntValue<'ctx> {
        self.ne(self.load_i64(self.at_c(ch, CANCEL)), self.i64(0))
    }

    /// Purpose: This function says whether the producer has finished, with
    /// the task lock held. A stopped handle counts as finished for its
    /// consumer.
    fn chan_finished(&self, ch: PointerValue<'ctx>) -> IntValue<'ctx> {
        let job = self.load_ptr(self.at_c(ch, JOB));
        let done = self.var(self.chan_stopped(ch));
        self.if_(self.not(self.is_null(job)), |f| {
            let ended = f.sge(f.load_i64(f.at_c(job, STATE)), f.i64(DONE));
            f.store(done, f.or(f.load(f.cx.i1t(), done).into_int_value(), ended));
        });
        self.load(self.cx.i1t(), done).into_int_value()
    }

    /// Purpose: This function starts a producer: a job running `entry` on a
    /// thread of its own, which the channel holds.
    ///
    /// Inputs:
    /// - `ch`: the channel.
    /// - `entry`: the job's entry, from `task_entry_fn`.
    /// - `args`: its packed arguments, the channel first.
    pub fn start_producer(
        &self,
        ch: PointerValue<'ctx>,
        entry: FunctionValue<'ctx>,
        args: PointerValue<'ctx>,
    ) {
        let job = self.new_job_unqueued(&Ty::Nil, entry, args);
        self.store(self.at_c(ch, JOB), job);
        let attr = self.alloca(self.cx.i8t().array_type(128));
        let thread = self.alloca(self.cx.i8t().array_type(16));
        self.call(self.cx.libc("pthread_attr_init"), &[attr.into()]);
        self.call(
            self.cx.libc("pthread_attr_setstacksize"),
            &[attr.into(), self.i64(super::WORKER_STACK).into()],
        );
        let body = self.cx.producer_thread_fn().as_global_value().as_pointer_value();
        self.call(
            self.cx.libc("pthread_create"),
            &[thread.into(), attr.into(), body.into(), job.into()],
        );
        self.call(self.cx.libc("pthread_detach"), &[self.load_ptr(thread).into()]);
        self.call(self.cx.libc("pthread_attr_destroy"), &[attr.into()]);
    }
}

impl<'ctx> Cx<'ctx> {
    /// Purpose: This function returns `jade.chan.thread(job)`, a producer
    /// thread's body: run the job, then drop the thread's reference to it.
    fn producer_thread_fn(&self) -> FunctionValue<'ctx> {
        let ptr = self.ptrt();
        self.support("jade.chan.thread", Some(ptr.into()), &[ptr.into()], |f| {
            let job = f.param_ptr(0);
            f.lock();
            f.store(f.at_c(job, STATE), f.i64(super::RUNNING));
            f.unlock();
            f.call(f.cx.task_run_fn(), &[job.into()]);
            f.release(&Ty::Future(Box::new(Ty::Nil)), job.into());
            f.ret(f.null());
        })
    }
}
