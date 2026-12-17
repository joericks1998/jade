//! Memory that grows, on NVIDIA: the KV cache and the recurrent states a model
//! starts with are less than its addresses are for, and the program asks
//! dovata for more as its conversations need it. See
//! design/dovata-shared-pool.md, and dovata's `host/pool.rs` for what is said
//! on the socket.
//!
//! The program reserves the region's addresses once, when it maps the model, so
//! every cell and state has the address it will always have and a recorded
//! step stays right. Each answer brings the pieces of VRAM the program has not
//! mapped yet, those another program asked for among them. Nothing here may be
//! used before it has memory: the GPU cannot recover from an address with
//! none, so the pages and rows handed out are always ones counted in
//! [`Cx::grown_cells`] and [`Cx::grown_states`].
//!
//! A reply asks for its next piece before it needs it, on a thread that lives
//! for that one request, so no token waits for the answer. One request is under
//! way at a time, by a lock of their own: the model's is held through a step.

use inkwell::values::{FunctionValue, IntValue, PointerValue};

use crate::codegen::libcache::shared::Slot;
use crate::codegen::{Cx, F};

/// A message on the socket: three 64-bit words.
const MESSAGE: i64 = 24;

/// `AF_UNIX`, `SOCK_STREAM | SOCK_CLOEXEC`, and `SOL_SOCKET` and `SCM_RIGHTS`.
const AF_UNIX: i64 = 1;
const STREAM: i64 = 1 | 0o2000000;
const RIGHTS: i64 = 1 | (1 << 32);

/// `MSG_WAITALL | MSG_CMSG_CLOEXEC` and `MSG_NOSIGNAL`.
const WHOLE: i64 = 0x100 | 0x4000_0000;
const NO_SIGNAL: i64 = 0x4000;

/// The bytes of a `sockaddr_un`, whose path starts at 2.
const ADDRESS: i64 = 110;

/// `CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR`, and a `CUmemAccessDesc` for the
/// device, reading and writing: its type and ordinal, then the flags.
const AS_FD: i64 = 1;
const ON_DEVICE: i64 = 1;
const READ_WRITE: i64 = 3;

/// How long after dovata had no more to give the program does not ask again for as
/// much: one that waits for room looks for it many times a second.
const ASK_AGAIN_NS: i64 = 500_000_000;

impl<'ctx> Cx<'ctx> {
    /// Purpose: This function emits the mapping of a region that grows: its
    /// addresses, then the memory it has so far.
    ///
    /// Inputs:
    /// - `f`: the function being written, with the model's context current.
    /// - `id`: the region the addresses stand for.
    /// - `bytes`: the addresses' size.
    /// - `socket`: where dovata answers for it.
    /// - `device`: the GPU's ordinal.
    pub(super) fn cu_map_growing(
        &self,
        f: &F<'_, 'ctx>,
        id: usize,
        (bytes, socket): (i64, &str),
        device: IntValue<'ctx>,
    ) {
        let base = f.var(f.i64(0));
        let model = &self.plan().model;
        self.cu_check(
            f,
            "cuMemAddressReserve",
            &[base.into(), f.i64(bytes).into(), f.i64(0).into(), f.i64(0).into(), f.i64(0).into()],
            &format!("addresses for {model}'s KV cache could not be reserved: "),
        );
        let at = f.b.build_int_to_ptr(f.load_i64(base), self.ptrt(), "").expect("positioned");
        f.store(f.elem(self.ptrt(), self.infer_regions("base"), f.i64(id as i64)), at);
        f.store(self.infer_global("jade.cu.pool.base", Slot::Word(0)), f.load_i64(base));
        f.store(self.infer_global("jade.cu.pool.socket", Slot::Ptr), self.cstr(socket));
        f.store(self.infer_global("jade.cu.pool.device", Slot::Word(0)), device);
        // After the driver's own, which was registered as it was opened, and so run
        // before it.
        // Under this name, since `atexit` itself is only in a C compiler's files.
        let (i32t, ptr) = (self.i32t(), self.ptrt());
        let params = [ptr.into(), ptr.into(), ptr.into()];
        let at_exit = self.ext("__cxa_atexit", i32t.fn_type(&params, false));
        let finish = self.cu_pool_finish_fn().as_global_value().as_pointer_value();
        f.call(at_exit, &[finish.into(), f.null().into(), f.null().into()]);
        let rc = f.call_int(self.cu_grow_fn(), &[f.i64(0).into(), f.i64(0).into()]);
        f.fail_if(
            f.ne(rc, f.i64(0)),
            &format!(
                "dovata did not hand over the memory of {model}'s KV cache; add the model to \
                 dovata again and build the program again"
            ),
        );
    }

    /// Purpose: This function returns the lock a request to dovata is made under.
    fn pool_mutex(&self) -> PointerValue<'ctx> {
        self.infer_global("jade.cu.pool.mutex", Slot::Bytes(64))
    }

    /// Purpose: This function returns `jade.cu.grow(cells, states) -> int`: the
    /// program asks dovata that the first `cells` cells of the cache and
    /// `states` rows of state have memory, and maps every piece it has not.
    /// Called with the model's lock held; it waits for a request under way on
    /// another thread, which may bring what is asked.
    ///
    /// Outputs: 0 when they have, or -3 when the GPU has no more to give or
    /// dovata is gone. What did come is mapped and counted either way.
    pub(in crate::codegen::infer) fn cu_grow_fn(&self) -> FunctionValue<'ctx> {
        let i64t = self.i64t();
        self.support("jade.cu.grow", Some(i64t.into()), &[i64t.into(), i64t.into()], |f| {
            let cx = f.cx;
            let (cells, states) = (f.param_int(0), f.param_int(1));
            f.call(cx.libc("pthread_mutex_lock"), &[cx.pool_mutex().into()]);
            let rc = f.call_int(cx.cu_ask_fn(), &[cells.into(), states.into()]);
            f.call(cx.libc("pthread_mutex_unlock"), &[cx.pool_mutex().into()]);
            f.ret(rc);
        })
    }

    /// Purpose: This function returns `jade.cu.grow.ahead(cells)`: it starts a
    /// thread that asks for `cells` cells of the cache, unless one is asking
    /// already. Called with the model's lock held.
    pub(in crate::codegen::infer) fn cu_grow_ahead_fn(&self) -> FunctionValue<'ctx> {
        let i64t = self.i64t();
        self.support("jade.cu.grow.ahead", None, &[i64t.into()], |f| {
            let cx = f.cx;
            let asking = cx.infer_global("jade.cu.pool.asking", Slot::Word(0));
            f.if_(f.ne(f.atomic_add(asking, 0), f.i64(0)), |f| f.ret_void());
            f.atomic_add(asking, 1);
            f.store(cx.infer_global("jade.cu.pool.ahead", Slot::Word(0)), f.param_int(0));
            let thread = f.alloca(cx.i8t().array_type(16));
            let body = cx.cu_ahead_thread_fn().as_global_value().as_pointer_value();
            let args = [thread.into(), f.null().into(), body.into(), f.null().into()];
            let rc = f.call_int(cx.libc("pthread_create"), &args);
            f.if_else(
                f.eq(rc, f.i32(0)),
                |f| {
                    f.call(cx.libc("pthread_detach"), &[f.load_ptr(thread).into()]);
                },
                |f| {
                    f.atomic_add(asking, -1);
                },
            );
            f.ret_void();
        })
    }

    /// Purpose: This function returns the body of the thread
    /// `jade.cu.grow.ahead` starts.
    fn cu_ahead_thread_fn(&self) -> FunctionValue<'ctx> {
        let ptr = self.ptrt();
        self.support("jade.cu.grow.thread", Some(ptr.into()), &[ptr.into()], |f| {
            let cx = f.cx;
            let cells = f.load_i64(cx.infer_global("jade.cu.pool.ahead", Slot::Word(0)));
            f.call(cx.libc("pthread_mutex_lock"), &[cx.pool_mutex().into()]);
            let states = f.load_i64(cx.grown_states());
            f.call(cx.cu_ask_fn(), &[cells.into(), states.into()]);
            f.call(cx.libc("pthread_mutex_unlock"), &[cx.pool_mutex().into()]);
            f.atomic_add(cx.infer_global("jade.cu.pool.asking", Slot::Word(0)), -1);
            f.ret(f.null());
        })
    }

    /// Purpose: This function returns `jade.cu.pool.finish(_)`, which runs as the
    /// program exits: it waits for a request under way and lets no other start,
    /// since the driver must not be closed under one.
    fn cu_pool_finish_fn(&self) -> FunctionValue<'ctx> {
        self.support("jade.cu.pool.finish", None, &[self.ptrt().into()], |f| {
            f.call(f.cx.libc("pthread_mutex_lock"), &[f.cx.pool_mutex().into()]);
            f.ret_void();
        })
    }

    /// Purpose: This function returns `jade.cu.pool.ask(cells, states) -> int`, which
    /// does what [`Cx::cu_grow_fn`] says, with the pool's lock held.
    fn cu_ask_fn(&self) -> FunctionValue<'ctx> {
        let i64t = self.i64t();
        self.support("jade.cu.pool.ask", Some(i64t.into()), &[i64t.into(), i64t.into()], |f| {
            let cx = f.cx;
            let (i32t, ptr) = (cx.i32t(), cx.ptrt());
            let (cells, states) = (f.param_int(0), f.param_int(1));
            let has_cells = f.sge(f.load_i64(cx.grown_cells()), cells);
            let has_states = f.sge(f.load_i64(cx.grown_states()), states);
            let first =
                f.eq(f.load_i64(cx.infer_global("jade.cu.pool.pieces", Slot::Word(0))), f.i64(0));
            f.if_(f.and(f.not(first), f.and(has_cells, has_states)), |f| f.ret(f.i64(0)));
            cx.cu_current(f);
            let lost = f.i64(-3);
            let [no_cells, no_states, no_at] = ["cells", "states", "at"].map(|word| {
                cx.infer_global(&format!("jade.cu.pool.refused.{word}"), Slot::Word(0))
            });
            let asked = f.load_i64(no_at);
            let soon = f.slt(f.sub(cx.now_ns(f), asked), f.i64(ASK_AGAIN_NS));
            let as_much =
                f.and(f.sge(cells, f.load_i64(no_cells)), f.sge(states, f.load_i64(no_states)));
            f.if_(f.and(f.ne(asked, f.i64(0)), f.and(soon, as_much)), |f| f.ret(lost));
            let socket_ty = i32t.fn_type(&[i32t.into(), i32t.into(), i32t.into()], false);
            let connect_ty = i32t.fn_type(&[i32t.into(), ptr.into(), i32t.into()], false);
            let send_ty = i64t.fn_type(&[i32t.into(), ptr.into(), i64t.into(), i32t.into()], false);
            let fd = f.call_int(
                cx.ext("socket", socket_ty),
                &[f.i32(AF_UNIX).into(), f.i32(STREAM).into(), f.i32(0).into()],
            );
            f.if_(f.slt(fd, f.i32(0)), |f| f.ret(lost));
            let close = |f: &F<'_, 'ctx>, fd: IntValue<'ctx>| {
                f.call(cx.libc("close"), &[fd.into()]);
            };
            let address = f.alloca(cx.i8t().array_type(ADDRESS as u32));
            f.store(address, cx.ctx.i16_type().const_int(AF_UNIX as u64, false));
            let path = f.load_ptr(cx.infer_global("jade.cu.pool.socket", Slot::Ptr));
            let args = [
                f.at_c(address, 2).into(),
                f.i64(ADDRESS - 2).into(),
                cx.cstr("%s").into(),
                path.into(),
            ];
            f.call(cx.libc("snprintf"), &args);
            let args = [fd.into(), address.into(), f.i32(ADDRESS).into()];
            let rc = f.call_int(cx.ext("connect", connect_ty), &args);
            f.if_(f.ne(rc, f.i32(0)), |f| {
                close(f, fd);
                f.ret(lost);
            });
            let have = cx.infer_global("jade.cu.pool.pieces", Slot::Word(0));
            let message = f.alloca(i64t.array_type(3));
            f.store(f.at_c(message, 0), f.load_i64(have));
            f.store(f.at_c(message, 8), cells);
            f.store(f.at_c(message, 16), states);
            let args = [fd.into(), message.into(), f.i64(MESSAGE).into(), f.i32(NO_SIGNAL).into()];
            f.call(cx.ext("send", send_ty), &args);
            f.while_(
                |f| f.bool(true),
                |f, _| {
                    let piece = f.call_int(cx.cu_receive_fn(), &[fd.into(), message.into()]);
                    let (a, bytes) =
                        (f.load_i64(f.at_c(message, 0)), f.load_i64(f.at_c(message, 8)));
                    // The last message says what has memory now.
                    f.if_(f.and(f.eq(piece, f.i32(-1)), f.eq(bytes, f.i64(0))), |f| {
                        close(f, fd);
                        let now = f.load_i64(f.at_c(message, 16));
                        f.store(cx.grown_cells(), a);
                        f.store(cx.grown_states(), now);
                        let enough = f.and(f.sge(a, cells), f.sge(now, states));
                        f.if_(enough, |f| f.ret(f.i64(0)));
                        f.store(no_cells, cells);
                        f.store(no_states, states);
                        f.store(no_at, cx.now_ns(f));
                        f.ret(lost);
                    });
                    let mapped = f.var(f.i64(-1));
                    f.if_(f.sge(piece, f.i32(0)), |f| {
                        let args = [piece.into(), a.into(), bytes.into()];
                        f.store(mapped, f.call_int(cx.cu_map_piece_fn(), &args));
                        close(f, piece);
                    });
                    f.if_(f.ne(f.load_i64(mapped), f.i64(0)), |f| {
                        close(f, fd);
                        f.ret(lost);
                    });
                    f.store(have, f.add(f.load_i64(have), f.i64(1)));
                },
            );
            f.b.build_unreachable().expect("positioned");
        })
    }

    /// Purpose: This function returns `jade.cu.pool.receive(socket, message) ->
    /// int`: it reads one message, and gives the file descriptor that came
    /// with it, -1 when none did, or -2 when the socket closed, with a message
    /// whose bytes are not 0.
    fn cu_receive_fn(&self) -> FunctionValue<'ctx> {
        let (i32t, i64t, ptr) = (self.i32t(), self.i64t(), self.ptrt());
        let params = [i32t.into(), ptr.into()];
        self.support("jade.cu.pool.receive", Some(i32t.into()), &params, |f| {
            let cx = f.cx;
            let (fd, message) = (f.param_int(0), f.param_ptr(1));
            // A `msghdr`: no name, one `iovec`, and room for a descriptor.
            let part = f.alloca(i64t.array_type(2));
            f.store(f.at_c(part, 0), message);
            f.store(f.at_c(part, 8), f.i64(MESSAGE));
            let control = f.alloca(i64t.array_type(4));
            let header = f.alloca(i64t.array_type(7));
            for (at, v) in [(8, 0), (24, 1), (40, 32), (48, 0)] {
                f.store(f.at_c(header, at), f.i64(v));
            }
            f.store(f.at_c(header, 0), f.null());
            f.store(f.at_c(header, 16), part);
            f.store(f.at_c(header, 32), control);
            f.store(f.at_c(control, 8), f.i64(0));
            let ty = i64t.fn_type(&[i32t.into(), ptr.into(), i32t.into()], false);
            let args = [fd.into(), header.into(), f.i32(WHOLE).into()];
            let got = f.call_int(cx.ext("recvmsg", ty), &args);
            f.if_(f.ne(got, f.i64(MESSAGE)), |f| f.ret(f.i32(-2)));
            // The control message: its length, then `SOL_SOCKET` and `SCM_RIGHTS`
            // side by side, then the descriptor.
            let carried = f.and(
                f.sgt(f.load_i64(f.at_c(header, 40)), f.i64(0)),
                f.eq(f.load_i64(f.at_c(control, 8)), f.i64(RIGHTS)),
            );
            f.if_(carried, |f| f.ret(f.load_i32(f.at_c(control, 16))));
            f.ret(f.i32(-1));
        })
    }

    /// Purpose: This function returns `jade.cu.pool.map(piece, offset, bytes) ->
    /// int`: the piece of VRAM behind file descriptor `piece` goes at `offset` of
    /// the region's addresses; 0, or the driver's error.
    fn cu_map_piece_fn(&self) -> FunctionValue<'ctx> {
        let (i32t, i64t) = (self.i32t(), self.i64t());
        let params = [i32t.into(), i64t.into(), i64t.into()];
        self.support("jade.cu.pool.map", Some(i64t.into()), &params, |f| {
            let cx = f.cx;
            let (piece, offset, bytes) = (f.param_int(0), f.param_int(1), f.param_int(2));
            let base = f.load_i64(cx.infer_global("jade.cu.pool.base", Slot::Word(0)));
            let at = f.add(base, offset);
            let call = |f: &F<'_, 'ctx>, name: &str, args: &[_]| {
                let r = cx.cu_call(f, name, args);
                f.if_(f.ne(r, f.i32(0)), |f| f.ret(f.sext(r, i64t)));
            };
            let handle = f.var(f.i64(0));
            let as_ptr =
                f.b.build_int_to_ptr(f.sext(piece, i64t), cx.ptrt(), "").expect("positioned");
            let args = [handle.into(), as_ptr.into(), f.i32(AS_FD).into()];
            call(f, "cuMemImportFromShareableHandle", &args);
            let handle = f.load_i64(handle);
            let zero = f.i64(0);
            call(
                f,
                "cuMemMap",
                &[at.into(), bytes.into(), zero.into(), handle.into(), zero.into()],
            );
            let access = f.alloca(i32t.array_type(3));
            let device = f.load_i64(cx.infer_global("jade.cu.pool.device", Slot::Word(0)));
            f.store(f.at_c(access, 0), f.i32(ON_DEVICE));
            f.store(f.at_c(access, 4), f.trunc(device, i32t));
            f.store(f.at_c(access, 8), f.i32(READ_WRITE));
            call(f, "cuMemSetAccess", &[at.into(), bytes.into(), access.into(), f.i64(1).into()]);
            f.ret(zero);
        })
    }
}
