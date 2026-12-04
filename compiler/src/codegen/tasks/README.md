# `compiler/src/codegen/tasks/`

## Purpose

tasks is the code behind `async fn`, `await`, `join`, `wait`, `cancel`, the concurrency limit and `async pipe fn`. A call to an async function makes a job, which is also the future it returns, and queues it; worker threads, made as they are needed up to `max_tasks()`, run jobs, and one mutex and one condition variable guard the queue, every job's state and every channel. Awaiting a job that has not started runs it on the awaiting thread, so a chain of tasks each awaiting the next never waits for a free worker.

## Dependencies

- `inkwell`: the LLVM types and builder calls.
- The C library's pthread calls: the worker threads, each with a 256 MiB stack, the mutex and the condition variable.
- [`../libcache/`](../libcache/README.md): `Cx::state`, for the queue, the lock and the limit, which the program defines once so a cached library object uses the program's queue.
- [`../memory/`](../memory/README.md): layouts and reference counting.
- [`../func/`](../func/README.md): `F`, and raising a task's error in the task that settles it.
- [`../sys/`](../sys/README.md): `sleep_fn`, for the job behind `time.after`.

## Files

- `mod.rs`: what a job is: its layout, `{ i64 rc, i64 state, i64 cancel, ptr err, ptr next, ptr entry, ptr args, ptr free, T value }`, the offsets other files read, its states, queued, running, done or failed, the struct its arguments are packed in, and `task_free_fn`, generated per result type so the queue can release a future without knowing what it holds; also the lock, `cancelled` and the limit.
- `spawn.rs`: starts tasks: `new_job` makes a job and queues it, the worker loop and `run` run jobs, and `task_entry_fn` is the function generated for each async function, which unpacks the arguments, calls it, and records the value or the error.
- `wait.rs`: `settle`, which waits for a job and runs it here if it has not started, and `await`, `join`, `join_settled`, `wait` and `after` built on it.
- `chan.rs`: the channel an `async pipe fn` returns: a ring buffer of `CAP` values that `yield` fills and `?h` drains, and the producer job that runs the body on a thread of its own, outside `max_tasks()`.

## Build and test

```sh
cargo test codegen::
./target/debug/jade run examples/async/<name>/<name>.jde
```

## Who uses it

- `../func/mod.rs`: lowers each MIR operation on a task or a channel to a call here, and reads a job's state for `cancel`.
- `../mod.rs`: the C `main` calls `task_init_fn`.
- `../memory/rc.rs`: releases a future through its free function at `tasks::FREE`.
- `../sys/mod.rs`: the `After` hook, behind `time.after` in `src/lib/time.jde`.
