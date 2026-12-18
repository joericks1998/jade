//! Author: Joe Ricks
//! File: src/host/memory.rs
//! Description: Maps files and shared memory, reads a mapping into physical memory, and
//! reports how much of it is there. The host's unsafe memory calls are all in this file.

use std::io;
use std::os::fd::{AsFd, AsRawFd, BorrowedFd, FromRawFd, OwnedFd};
use std::os::unix::fs::MetadataExt as _;
use std::path::Path;
use std::ptr::NonNull;

/// Purpose: This struct holds one memory mapping, unmapped when it is dropped.
#[derive(Debug)]
pub(crate) struct Map {
    /// The mapping's first byte. Always a multiple of the page size.
    ptr: NonNull<u8>,
    /// The mapping's length in bytes, as asked for.
    len: usize,
    /// Whether it was mapped read-write.
    writable: bool,
}

// SAFETY: a `Map` owns its mapping, and nothing in it is tied to the thread that made
// it. Its methods only read page state or touch bytes one at a time.
unsafe impl Send for Map {}
// SAFETY: as for `Send` above.
unsafe impl Sync for Map {}

impl Drop for Map {
    /// Purpose: This function unmaps the mapping.
    ///
    /// Inputs: none.
    ///
    /// Outputs: none.
    fn drop(&mut self)
    {
        // SAFETY: `ptr` and `len` are exactly what mmap returned and was given, and a
        // map is dropped once, so it is unmapped once.
        unsafe { libc::munmap(self.ptr.as_ptr().cast(), self.len.max(1)) };
    }
}

impl Map {
    /// Purpose: This function maps part of a file or a shared memory object.
    ///
    /// Inputs:
    /// - `fd`: the file or object.
    /// - `offset`: where the mapping starts in it; a multiple of the page size.
    /// - `len`: the mapping's length in bytes.
    /// - `writable`: map it read-write rather than read-only. Either way the mapping is
    ///   shared, so every process that maps the object sees the same bytes.
    ///
    /// Outputs: the [`Map`], or the system's error.
    pub(crate) fn new(
        fd: BorrowedFd<'_>,
        offset: u64,
        len: usize,
        writable: bool,
    ) -> io::Result<Map>
    {
        let prot = if writable { libc::PROT_READ | libc::PROT_WRITE } else { libc::PROT_READ };
        let off = libc::off_t::try_from(offset).map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "the offset is too large"))?;
        // SAFETY: a new mapping at an address the system picks touches no existing
        // memory. An empty one is asked for as one byte, since mmap refuses length 0.
        let p = unsafe { libc::mmap(std::ptr::null_mut(), len.max(1), prot, libc::MAP_SHARED, fd.as_raw_fd(), off) };
        if p == libc::MAP_FAILED {
            return Err(io::Error::last_os_error());
        }
        let ptr = NonNull::new(p.cast::<u8>()).ok_or_else(|| io::Error::other("mmap returned address 0"))?;
        Ok(Map { ptr, len, writable })
    }

    /// Purpose: This function maps a range of a file whose start need not be a multiple
    /// of the page size.
    ///
    /// Inputs:
    /// - `fd`: the file or object.
    /// - `offset`: where the range starts in it.
    /// - `len`: the range's length in bytes.
    /// - `writable`: map it read-write rather than read-only.
    ///
    /// Outputs: the [`Map`] and how far into it the range starts, or the system's error.
    pub(crate) fn range(
        fd: BorrowedFd<'_>,
        offset: u64,
        len: usize,
        writable: bool,
    ) -> io::Result<(Map, usize)>
    {
        let page = page_size() as u64;
        let start = offset - offset % page;
        let delta = (offset - start) as usize;
        let total = delta.checked_add(len).ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "the range is too large"))?;
        let map = Map::new(fd, start, total, writable)?;
        Ok((map, delta))
    }

    /// Purpose: This function stores one word into a writable mapping at once, so a process
    /// that reads the same word through its own mapping sees either the old value or the new.
    ///
    /// Inputs:
    /// - `word`: which word, counted in 8-byte words from the mapping's start.
    /// - `value`: what to store.
    ///
    /// Outputs: `Ok(())`, or an error for a read-only mapping or a word past its end.
    #[cfg_attr(not(all(feature = "host", unix)), allow(dead_code))]
    pub(crate) fn store_word(
        &self,
        word: usize,
        value: i64,
    ) -> io::Result<()>
    {
        let end = word.checked_add(1).and_then(|w| w.checked_mul(8));
        if !self.writable || end.is_none_or(|e| e > self.len) {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "the word is not in a writable part of the mapping"));
        }
        // SAFETY: the word lies inside this live, writable mapping, which starts on a page and
        // so keeps every word 8-byte aligned; other processes reach it only through atomics.
        let at = unsafe { std::sync::atomic::AtomicI64::from_ptr(self.ptr.as_ptr().cast::<i64>().add(word)) };
        at.store(value, std::sync::atomic::Ordering::Release);
        Ok(())
    }

    /// Purpose: This function loads one word of the mapping at once, as another process may
    /// be storing it with [`Map::store_word`].
    ///
    /// Inputs:
    /// - `word`: which word, counted in 8-byte words from the mapping's start.
    ///
    /// Outputs: the word, or an error for a word past the mapping's end.
    #[cfg_attr(not(all(feature = "host", unix)), allow(dead_code))]
    pub(crate) fn load_word(
        &self,
        word: usize,
    ) -> io::Result<i64>
    {
        let end = word.checked_add(1).and_then(|w| w.checked_mul(8));
        if end.is_none_or(|e| e > self.len) {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "the word is past the mapping's end"));
        }
        // SAFETY: the word lies inside this live mapping, which starts on a page and so keeps
        // every word 8-byte aligned; other processes reach it only through atomics.
        let at = unsafe { std::sync::atomic::AtomicI64::from_ptr(self.ptr.as_ptr().cast::<i64>().add(word)) };
        Ok(at.load(std::sync::atomic::Ordering::Acquire))
    }

    /// Purpose: This function gives the mapping's length.
    ///
    /// Inputs: none.
    ///
    /// Outputs: its length in bytes, as asked for.
    pub(crate) fn len(&self) -> usize
    {
        self.len
    }

    /// Purpose: This function gives the mapping's first byte.
    ///
    /// Inputs: none.
    ///
    /// Outputs: the address.
    pub(crate) fn as_ptr(&self) -> NonNull<u8>
    {
        self.ptr
    }

    /// Purpose: This function counts the bytes of part of the mapping that are in
    /// physical memory.
    ///
    /// Inputs:
    /// - `start`: where the part starts, in bytes from the mapping's start.
    /// - `len`: the part's length.
    ///
    /// Outputs: the resident bytes, counting each resident page's bytes that lie in the
    /// part; or the system's error.
    pub(crate) fn resident(
        &self,
        start: usize,
        len: usize,
    ) -> io::Result<u64>
    {
        let end = start.checked_add(len).filter(|e| *e <= self.len).ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "the range is outside the mapping"))?;
        if len == 0 {
            return Ok(0);
        }
        let page = page_size();
        let first = start / page * page;
        let last = end.div_ceil(page) * page;
        let mut vec = vec![0u8; (last - first) / page];
        // SAFETY: `first..last` is whole pages of this mapping: `first` is a page
        // multiple at or after its start, and `last` is at most its length rounded up to
        // a page, which the system maps in whole pages. `vec` has one byte per page.
        let rc = unsafe { libc::mincore(self.ptr.as_ptr().add(first).cast(), last - first, vec.as_mut_ptr().cast()) };
        if rc != 0 {
            return Err(io::Error::last_os_error());
        }
        let mut bytes = 0u64;
        for (i, v) in vec.iter().enumerate() {
            if v & 1 != 0 {
                let lo = (first + i * page).max(start);
                let hi = (first + (i + 1) * page).min(end);
                bytes += (hi - lo) as u64;
            }
        }
        Ok(bytes)
    }

    /// Purpose: This function brings every page of a mapping into physical memory: a
    /// read of each page for a read-only mapping, and for a writable one an atomic add of
    /// nothing, which makes the page without changing a byte a program may already have
    /// written there.
    ///
    /// Inputs:
    /// - `progress`: called with the bytes done since its last call, every 64 MiB and at
    ///   the end.
    ///
    /// Outputs: none.
    pub(crate) fn touch(
        &self,
        mut progress: impl FnMut(u64),
    )
    {
        const CHUNK: usize = 64 << 20;
        let page = page_size();
        // A hint to read ahead; a system that ignores it only loads more slowly.
        // SAFETY: the range is this whole mapping.
        unsafe { libc::madvise(self.ptr.as_ptr().cast(), self.len.max(1), libc::MADV_WILLNEED) };
        let mut done = 0usize;
        while done < self.len {
            let end = (done + CHUNK).min(self.len);
            let mut at = done;
            while at < end {
                // SAFETY: `at` is less than the mapping's length, so the byte is mapped.
                // Shared memory has a name as soon as it is made, so a program may map it
                // and write it while it loads; an atomic `or` of zero is a write the page
                // needs and leaves the byte as that program left it.
                unsafe {
                    let p = self.ptr.as_ptr().add(at);
                    if self.writable {
                        std::sync::atomic::AtomicU8::from_ptr(p).fetch_or(0, std::sync::atomic::Ordering::Relaxed);
                    } else {
                        std::ptr::read_volatile(p);
                    }
                }
                at += page;
            }
            progress((end - done) as u64);
            done = end;
        }
    }
}

/// Purpose: This function gives the system's page size.
///
/// Inputs: none.
///
/// Outputs: the page size in bytes, such as 16384 on Apple silicon.
pub(crate) fn page_size() -> usize
{
    // SAFETY: sysconf reads a constant of the system.
    let p = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    usize::try_from(p).ok().filter(|p| p.is_power_of_two()).unwrap_or(4096)
}

/// Purpose: This function makes a named shared memory object, readable and writable by
/// this user only, replacing one a stopped process left under the same name. The object
/// stays until its name is removed and every process that holds or maps it is done.
///
/// Inputs:
/// - `name`: its name, such as `/dovata.1f2e3d4c5b6a7980.2`.
/// - `len`: its size in bytes.
///
/// Outputs: the object's file descriptor, or the system's error.
pub(crate) fn create_shared(
    name: &str,
    len: u64,
) -> io::Result<OwnedFd>
{
    let fd = create_empty(name, len)?;
    // On Linux a named object lives on the /dev/shm file system, which holds half the
    // machine's memory by default and 64 MiB in a default container. A size past that is
    // allowed, and the first write past it would end dovata with SIGBUS; taking every page
    // now refuses the model instead.
    #[cfg(target_os = "linux")]
    if let Err(e) = take(fd.as_fd(), 0, len) {
        unlink_shared(name);
        return Err(e);
    }
    Ok(fd)
}

/// Purpose: This function makes a named shared memory object as [`create_shared`] does, but
/// with none of its memory, only its size: it is taken a part at a time with [`take`].
pub(crate) fn create_empty(
    name: &str,
    len: u64,
) -> io::Result<OwnedFd>
{
    unlink_shared(name);
    let fd = shm_open(name, libc::O_RDWR | libc::O_CREAT | libc::O_EXCL)?;
    // SAFETY: `fd` is a valid descriptor that this function owns.
    if unsafe { libc::ftruncate(fd.as_raw_fd(), file_size(len)?) } != 0 {
        let e = io::Error::last_os_error();
        unlink_shared(name);
        return Err(e);
    }
    Ok(fd)
}

/// Purpose: This function gives a size as the system takes one.
fn file_size(
    len: u64,
) -> io::Result<libc::off_t>
{
    libc::off_t::try_from(len).map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "the size is too large"))
}

/// Purpose: This function takes the memory for part of a shared memory object, zeroed.
///
/// Inputs:
/// - `fd`: the object.
/// - `offset`, `len`: the part, in bytes.
///
/// Outputs: `Ok(())`, or the system's error when there is not that much.
#[cfg(target_os = "linux")]
pub(crate) fn take(
    fd: BorrowedFd<'_>,
    offset: u64,
    len: u64,
) -> io::Result<()>
{
    // SAFETY: `fd` is open for the call. posix_fallocate returns the error rather than
    // setting errno.
    let rc = unsafe { libc::posix_fallocate(fd.as_raw_fd(), file_size(offset)?, file_size(len)?) };
    if rc == 0 {
        return Ok(());
    }
    let e = io::Error::from_raw_os_error(rc);
    if rc == libc::ENOSPC {
        return Err(io::Error::new(e.kind(), format!("{e}; /dev/shm has no room for {len} more bytes, so make it larger or hold the model with less KV cache")));
    }
    Err(e)
}

/// Purpose: This function gives back the memory [`take`] took for part of an object. The part
/// reads as zeros if it is used again.
#[cfg(target_os = "linux")]
pub(crate) fn give_back(
    fd: BorrowedFd<'_>,
    offset: u64,
    len: u64,
) -> io::Result<()>
{
    let how = libc::FALLOC_FL_PUNCH_HOLE | libc::FALLOC_FL_KEEP_SIZE;
    // SAFETY: `fd` is open for the call.
    match unsafe { libc::fallocate(fd.as_raw_fd(), how, file_size(offset)?, file_size(len)?) } {
        0 => Ok(()),
        _ => Err(io::Error::last_os_error()),
    }
}

/// On a Mac shared memory is taken as it is touched, and only an NVIDIA GPU's cache grows.
#[cfg(not(target_os = "linux"))]
pub(crate) fn take(
    _fd: BorrowedFd<'_>,
    _offset: u64,
    _len: u64,
) -> io::Result<()>
{
    Ok(())
}

/// As [`take`] on a Mac.
#[cfg(not(target_os = "linux"))]
pub(crate) fn give_back(
    _fd: BorrowedFd<'_>,
    _offset: u64,
    _len: u64,
) -> io::Result<()>
{
    Ok(())
}

/// Purpose: This function checks that a shared memory object belongs to this user and
/// that no one else may read or write it. Names are shared by every user of a machine, so
/// another user could make an object under a name before dovata does.
///
/// Inputs:
/// - `fd`: the object.
///
/// Outputs: `Ok(true)` when the object is this user's alone, or the system's error.
pub(crate) fn private_to_me(
    fd: BorrowedFd<'_>,
) -> io::Result<bool>
{
    // SAFETY: a zeroed stat is a valid one to fill in.
    let mut st: libc::stat = unsafe { std::mem::zeroed() };
    // SAFETY: `fd` is a valid descriptor and `st` lives through the call.
    if unsafe { libc::fstat(fd.as_raw_fd(), &mut st) } != 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: geteuid only reads this process's user id.
    let me = unsafe { libc::geteuid() };
    Ok(st.st_uid == me && st.st_mode & 0o077 == 0)
}

/// Purpose: This function opens a named shared memory object the dovata process made.
///
/// Inputs:
/// - `name`: its name.
/// - `writable`: open it for writing as well as reading.
///
/// Outputs: the object's file descriptor, or the system's error, such as no object of
/// that name.
pub(crate) fn open_shared(
    name: &str,
    writable: bool,
) -> io::Result<OwnedFd>
{
    shm_open(name, if writable { libc::O_RDWR } else { libc::O_RDONLY })
}

/// Purpose: This function removes a shared memory object's name. Programs that opened or
/// mapped it keep it; nobody can open it by name again.
///
/// Inputs:
/// - `name`: its name.
///
/// Outputs: none; a name that does not exist is not an error.
pub(crate) fn unlink_shared(
    name: &str,
)
{
    if let Ok(c) = std::ffi::CString::new(name) {
        // SAFETY: `c` is a NUL-terminated string that lives through the call.
        unsafe { libc::shm_unlink(c.as_ptr()) };
    }
}

/// Purpose: This function gives the size of a file or shared memory object.
///
/// Inputs:
/// - `fd`: the file or object.
///
/// Outputs: its size in bytes, or the system's error.
pub(crate) fn object_size(
    fd: BorrowedFd<'_>,
) -> io::Result<u64>
{
    // SAFETY: a zeroed stat is a valid one to fill in.
    let mut st: libc::stat = unsafe { std::mem::zeroed() };
    // SAFETY: `fd` is a valid descriptor and `st` lives through the call.
    if unsafe { libc::fstat(fd.as_raw_fd(), &mut st) } != 0 {
        return Err(io::Error::last_os_error());
    }
    u64::try_from(st.st_size).map_err(|_| io::Error::other("a negative size"))
}

/// Purpose: This function opens a POSIX shared memory object, making it readable and
/// writable by this user only when it is made. The object's descriptor is closed when a
/// program dovata starts runs: shm_open sets close-on-exec on Linux and macOS alike.
///
/// Inputs:
/// - `name`: its name.
/// - `flags`: the open flags.
///
/// Outputs: the object's file descriptor, or the system's error.
#[cfg(any(target_os = "linux", target_vendor = "apple"))]
fn shm_open(
    name: &str,
    flags: libc::c_int,
) -> io::Result<OwnedFd>
{
    let c = std::ffi::CString::new(name).map_err(io::Error::other)?;
    // SAFETY: `c` is a NUL-terminated string that lives through the call. macOS declares
    // shm_open variadic, so its mode is passed as an unsigned int, the type a variadic
    // argument is promoted to; Linux takes a mode_t.
    #[cfg(target_vendor = "apple")]
    let fd = unsafe { libc::shm_open(c.as_ptr(), flags, 0o600 as libc::c_uint) };
    #[cfg(target_os = "linux")]
    let fd = unsafe { libc::shm_open(c.as_ptr(), flags, 0o600 as libc::mode_t) };
    if fd < 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: `fd` was just opened and nothing else owns it.
    Ok(unsafe { OwnedFd::from_raw_fd(fd) })
}

/// Purpose: This function refuses shared memory on a system dovata has not been built
/// for, whose `shm_open` takes its mode differently.
///
/// Inputs:
/// - `name`: unused.
/// - `flags`: unused.
///
/// Outputs: always an error.
#[cfg(not(any(target_os = "linux", target_vendor = "apple")))]
fn shm_open(
    name: &str,
    flags: libc::c_int,
) -> io::Result<OwnedFd>
{
    let _ = (name, flags);
    Err(io::Error::new(io::ErrorKind::Unsupported, "dovata makes shared memory on Linux and macOS only"))
}

/// Purpose: This function says whether a process is still running. A zombie, which has
/// exited and waits only for its parent to read how, is not: it holds no memory and no lock.
///
/// Inputs:
/// - `pid`: the process id.
///
/// Outputs: `true` when a process with that id exists and is not a zombie.
pub(crate) fn alive(
    pid: u32,
) -> bool
{
    let Ok(id) = libc::pid_t::try_from(pid) else { return false };
    // SAFETY: signal 0 sends nothing; it only checks that the process exists.
    let rc = unsafe { libc::kill(id, 0) };
    let exists = rc == 0 || io::Error::last_os_error().raw_os_error() == Some(libc::EPERM);
    exists && !zombie(pid)
}

/// Purpose: This function says whether a process has exited and not yet been waited for, as
/// `/proc/<pid>/stat` gives its state: `Z`, or `X` as it goes.
///
/// Inputs:
/// - `pid`: the process id.
///
/// Outputs: `true` for a zombie; `false` otherwise, or on a system without `/proc`.
fn zombie(
    pid: u32,
) -> bool
{
    let Ok(stat) = std::fs::read_to_string(format!("/proc/{pid}/stat")) else { return false };
    // The state follows the program's name, which may itself hold `)`.
    let state = stat.rsplit_once(')').and_then(|(_, rest)| rest.split_whitespace().next());
    matches!(state, Some("Z" | "X"))
}

/// Purpose: This function reads when a process started, which tells a process apart from
/// a later one the system gives the same id.
///
/// Inputs:
/// - `pid`: the process id.
///
/// Outputs: the start time in clock ticks since the machine booted, field 22 of
/// `/proc/<pid>/stat`, or `None` when the process is gone or the system has no `/proc`.
pub(crate) fn started(
    pid: u32,
) -> Option<u64>
{
    let stat = std::fs::read_to_string(format!("/proc/{pid}/stat")).ok()?;
    parse_started(&stat)
}

/// Purpose: This function finds a process's start time in the text of its
/// `/proc/<pid>/stat`.
///
/// Inputs:
/// - `stat`: the file's text.
///
/// Outputs: the start time, or `None` for text not in that form.
fn parse_started(
    stat: &str,
) -> Option<u64>
{
    // The second field is the program's name in parentheses, which may itself hold
    // spaces and parentheses, so the fields are counted from the last `)`. The field
    // after it is the third, so the 22nd is the 20th after it.
    let rest = &stat[stat.rfind(')')? + 1..];
    rest.split_whitespace().nth(19)?.parse().ok()
}

/// Purpose: This function sends one message over a Unix socket, with a file descriptor the
/// other process gets a copy of.
///
/// Inputs:
/// - `socket`: the connected socket.
/// - `bytes`: the message, short enough for the system to take at once.
/// - `fd`: the descriptor to send with it, or `None`.
///
/// Outputs: `Ok(())`, or the system's error.
pub(crate) fn send_with_fd(
    socket: BorrowedFd<'_>,
    bytes: &[u8],
    fd: Option<BorrowedFd<'_>>,
) -> io::Result<()>
{
    let mut part = libc::iovec { iov_base: bytes.as_ptr().cast_mut().cast(), iov_len: bytes.len() };
    // Eight-byte words, as a control message's header is aligned; more than one needs.
    let mut control = [0u64; 8];
    // SAFETY: a message header of zeros is a valid empty one.
    let mut message: libc::msghdr = unsafe { std::mem::zeroed() };
    message.msg_iov = &mut part;
    message.msg_iovlen = 1;
    if let Some(fd) = fd {
        let size = std::mem::size_of::<libc::c_int>() as libc::c_uint;
        message.msg_control = control.as_mut_ptr().cast();
        // SAFETY: these compute sizes only.
        message.msg_controllen = unsafe { libc::CMSG_SPACE(size) } as _;
        // SAFETY: `msg_control` is 64 aligned bytes, room for the header and one descriptor,
        // so the first header and its data are inside it.
        unsafe {
            let head = libc::CMSG_FIRSTHDR(&message);
            (*head).cmsg_level = libc::SOL_SOCKET;
            (*head).cmsg_type = libc::SCM_RIGHTS;
            (*head).cmsg_len = libc::CMSG_LEN(size) as _;
            libc::CMSG_DATA(head).cast::<libc::c_int>().write_unaligned(fd.as_raw_fd());
        }
    }
    // SAFETY: the header names the message and the control bytes, which live past the call.
    let sent = unsafe { libc::sendmsg(socket.as_raw_fd(), &message, NO_SIGNAL) };
    match usize::try_from(sent) {
        Ok(n) if n == bytes.len() => Ok(()),
        Ok(n) => Err(io::Error::new(io::ErrorKind::WriteZero, format!("sent {n} of {} bytes", bytes.len()))),
        Err(_) => Err(io::Error::last_os_error()),
    }
}

/// Purpose: This function reads one message from a Unix socket, and the file descriptor
/// that came with it.
///
/// Inputs:
/// - `socket`: the connected socket.
/// - `bytes`: where the message goes, as long as the message is.
///
/// Outputs: the descriptor, or `None` when the message carried none, or the system's
/// error, also for a socket closed before the whole message came.
pub(crate) fn receive_with_fd(
    socket: BorrowedFd<'_>,
    bytes: &mut [u8],
) -> io::Result<Option<OwnedFd>>
{
    let mut part = libc::iovec { iov_base: bytes.as_mut_ptr().cast(), iov_len: bytes.len() };
    let mut control = [0u64; 8];
    // SAFETY: a message header of zeros is a valid empty one.
    let mut message: libc::msghdr = unsafe { std::mem::zeroed() };
    message.msg_iov = &mut part;
    message.msg_iovlen = 1;
    message.msg_control = control.as_mut_ptr().cast();
    message.msg_controllen = std::mem::size_of_val(&control) as _;
    // SAFETY: the header names the message's room and the control bytes, which live past
    // the call.
    let got = unsafe { libc::recvmsg(socket.as_raw_fd(), &mut message, libc::MSG_WAITALL | KEEP_PRIVATE) };
    match usize::try_from(got) {
        Ok(n) if n == bytes.len() => {}
        Ok(n) => return Err(io::Error::new(io::ErrorKind::UnexpectedEof, format!("got {n} of {} bytes", bytes.len()))),
        Err(_) => return Err(io::Error::last_os_error()),
    }
    // SAFETY: the system filled the header; a control message, if any, is inside `control`.
    let head = unsafe { libc::CMSG_FIRSTHDR(&message) };
    if head.is_null() {
        return Ok(None);
    }
    // SAFETY: `head` points at a control message inside `control`.
    let (level, kind) = unsafe { ((*head).cmsg_level, (*head).cmsg_type) };
    if level != libc::SOL_SOCKET || kind != libc::SCM_RIGHTS {
        return Ok(None);
    }
    // SAFETY: an `SCM_RIGHTS` message carries at least one descriptor, which the system
    // made for this process and nothing else holds.
    let fd = unsafe { libc::CMSG_DATA(head).cast::<libc::c_int>().read_unaligned() };
    // SAFETY: as above; this process now owns it.
    Ok(Some(unsafe { OwnedFd::from_raw_fd(fd) }))
}

/// A descriptor received is closed in any program this one starts.
#[cfg(not(target_os = "macos"))]
const KEEP_PRIVATE: libc::c_int = libc::MSG_CMSG_CLOEXEC;
#[cfg(target_os = "macos")]
const KEEP_PRIVATE: libc::c_int = 0;

/// A program that goes away while dovata answers it is an error, not a SIGPIPE.
#[cfg(not(target_os = "macos"))]
const NO_SIGNAL: libc::c_int = libc::MSG_NOSIGNAL;
#[cfg(target_os = "macos")]
const NO_SIGNAL: libc::c_int = 0;

/// Purpose: This function says whether the process a lease names still runs.
///
/// Inputs:
/// - `pid`: the process id.
/// - `started`: when the process started, as its lease gives it, or `None` when the lease
///   does not say.
///
/// Outputs: `true` when a process with that id runs and, when the lease gives a start
/// time this system can check, started at that time.
pub(crate) fn holder_alive(
    pid: u32,
    started: Option<u64>,
) -> bool
{
    if !alive(pid) {
        return false;
    }
    match (started, self::started(pid)) {
        (Some(leased), Some(now)) => leased == now,
        _ => true,
    }
}

/// Purpose: This function gives the processes that hold a lock taken with `flock` on a
/// file, as Linux lists them in `/proc/locks`.
///
/// Inputs:
/// - `path`: the file.
///
/// Outputs: their process ids; none for a file that is not there, or a system with no
/// `/proc/locks`.
pub(crate) fn flock_holders(
    path: &Path,
) -> Vec<u32>
{
    let Ok(meta) = std::fs::metadata(path) else { return Vec::new() };
    let Ok(locks) = std::fs::read_to_string("/proc/locks") else { return Vec::new() };
    // The device's major and minor numbers, as glibc's `major` and `minor` split them.
    let dev = meta.dev();
    let major = ((dev >> 8) & 0xfff) | ((dev >> 32) & !0xfff);
    let minor = (dev & 0xff) | ((dev >> 12) & !0xff);
    parse_locks(&locks, (major, minor, meta.ino()))
}

/// Purpose: This function finds the holders of `flock` locks on one file in the text of
/// `/proc/locks`, whose lines read `1: FLOCK  ADVISORY  WRITE 4242 fd:01:131 0 EOF`. A
/// process waiting for a lock has a line with `->` after the number, and is not a holder.
///
/// Inputs:
/// - `text`: the file's text.
/// - `file`: the file's device, as major and minor numbers, and its inode.
///
/// Outputs: the holders' process ids.
fn parse_locks(
    text: &str,
    (major, minor, inode): (u64, u64, u64),
) -> Vec<u32>
{
    let mut out = Vec::new();
    for line in text.lines() {
        let fields: Vec<&str> = line.split_whitespace().collect();
        let [_, kind, _, _, pid, at, ..] = fields.as_slice() else { continue };
        if *kind != "FLOCK" {
            continue;
        }
        let Ok(pid) = pid.parse::<u32>() else { continue };
        let mut parts = at.split(':');
        let (Some(a), Some(b), Some(c)) = (parts.next(), parts.next(), parts.next()) else { continue };
        if u64::from_str_radix(a, 16) != Ok(major) || u64::from_str_radix(b, 16) != Ok(minor) {
            continue;
        }
        if c.parse::<u64>() == Ok(inode) {
            out.push(pid);
        }
    }
    out
}

/// Purpose: This function says whether a process is stopped: by a signal, by a debugger,
/// or with the rest of its control group, as `docker pause` stops one.
///
/// Inputs:
/// - `pid`: the process id.
///
/// Outputs: `true` when it is stopped; `false` when it runs, is gone, or the system does
/// not say.
pub(crate) fn stopped(
    pid: u32,
) -> bool
{
    let Ok(stat) = std::fs::read_to_string(format!("/proc/{pid}/stat")) else { return false };
    // The state follows the program's name, which may itself hold `)`.
    let state = stat.rsplit_once(')').and_then(|(_, rest)| rest.split_whitespace().next());
    if matches!(state, Some("T" | "t")) {
        return true;
    }
    let Ok(groups) = std::fs::read_to_string(format!("/proc/{pid}/cgroup")) else { return false };
    let Some(group) = groups.lines().find_map(|l| l.strip_prefix("0::")) else { return false };
    let events = std::fs::read_to_string(format!("/sys/fs/cgroup{group}/cgroup.events")).unwrap_or_default();
    events.lines().any(|l| l == "frozen 1")
}

/// Purpose: This function ends a process at once, with `SIGKILL`, which it cannot handle
/// or wait out, stopped or not.
///
/// Inputs:
/// - `pid`: the process id.
///
/// Outputs: `Ok(())`, or the system's error.
pub(crate) fn end_now(
    pid: u32,
) -> io::Result<()>
{
    let pid = libc::pid_t::try_from(pid).map_err(|_| io::Error::other("no such process"))?;
    // SAFETY: `kill` takes two integers and touches no memory of this process.
    if unsafe { libc::kill(pid, libc::SIGKILL) } != 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_holder_of_a_flock_is_read_from_proc_locks()
    {
        let text = "1: POSIX  ADVISORY  WRITE 11 fd:01:131 0 EOF\n\
                    2: FLOCK  ADVISORY  WRITE 4242 fd:01:131 0 EOF\n\
                    2: -> FLOCK  ADVISORY  WRITE 4343 fd:01:131 0 EOF\n\
                    3: FLOCK  ADVISORY  WRITE 4444 fd:01:999 0 EOF\n\
                    4: FLOCK  ADVISORY  WRITE 4545 08:01:131 0 EOF";
        assert_eq!(parse_locks(text, (0xfd, 1, 131)), vec![4242]);
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn a_zombie_is_not_alive_and_a_running_child_is()
    {
        let mut child = std::process::Command::new("sleep").arg("30").spawn().unwrap();
        assert!(alive(child.id()), "a running child is alive");
        let mut quick = std::process::Command::new("true").spawn().unwrap();
        // Not waited for, it stays a zombie once it exits.
        let mut tries = 0;
        while alive(quick.id()) && tries < 500 {
            std::thread::sleep(std::time::Duration::from_millis(10));
            tries += 1;
        }
        if cfg!(target_os = "linux") {
            assert!(!alive(quick.id()), "a zombie is not alive");
        }
        quick.wait().unwrap();
        child.kill().unwrap();
        child.wait().unwrap();
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn this_process_holds_the_flock_it_took()
    {
        let dir = std::env::temp_dir().join(format!("dovata-flock-{}", std::process::id()));
        let file = std::fs::File::create(&dir).unwrap();
        // SAFETY: the descriptor is this file's, open for the call.
        assert_eq!(unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX) }, 0);
        assert_eq!(flock_holders(&dir), vec![std::process::id()]);
        drop(file);
        // A test on another thread that starts a process holds a copy of the
        // descriptor between its fork and its exec, so the lock may linger a moment.
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while !flock_holders(&dir).is_empty() && std::time::Instant::now() < deadline {
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        assert!(flock_holders(&dir).is_empty());
        std::fs::remove_file(&dir).unwrap();
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn a_process_stopped_by_a_signal_is_stopped_until_it_is_resumed()
    {
        let mut child = std::process::Command::new("sleep").arg("30").spawn().unwrap();
        let pid = child.id();
        assert!(!stopped(pid));
        let signal = |sig: &str| std::process::Command::new("kill").args([sig, &pid.to_string()]).status().unwrap();
        signal("-STOP");
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while !stopped(pid) && std::time::Instant::now() < deadline {
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        assert!(stopped(pid));
        signal("-CONT");
        while stopped(pid) && std::time::Instant::now() < deadline {
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        assert!(!stopped(pid));
        end_now(pid).unwrap();
        child.wait().unwrap();
        assert!(!stopped(pid));
    }

    #[test]
    fn a_start_time_is_read_past_a_name_with_spaces()
    {
        let stat = "4242 (a (weird) name) S 1 4242 4242 0 -1 4194560 100 0 0 0 1 2 0 0 20 0 1 0 987654 12345678 300";
        assert_eq!(parse_started(stat), Some(987654));
        assert_eq!(parse_started("4242 (short) S 1"), None);
    }

    #[test]
    fn this_process_is_alive_under_its_own_start_time()
    {
        let me = std::process::id();
        let t = started(me);
        assert!(holder_alive(me, t));
        if let Some(t) = t {
            assert!(!holder_alive(me, Some(t + 1)), "another start time is another process");
        }
    }
}
