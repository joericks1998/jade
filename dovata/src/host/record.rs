//! The record of a model's KV cache and recurrent state that every program shares: a
//! shared memory object dovata makes when the model is added, laid out as
//! [`crate::memplan::record`] says, and grows as programs start conversations. See
//! design/dovata-shared-kv.md.
//!
//! Beside it is the model's swap file, the cache's slowest tier, which every program opens: a
//! page's place in it is its place among the swap file's pages in the record, so a page one
//! program moved there is read back by whichever program needs it.
//!
//! A program connects to the record's socket and sends a [`MESSAGE`], four words, the first of
//! which says what it asks:
//!
//! - *Room for more conversations* ([`ASK_GROW`]): dovata takes memory for them, a
//!   [`START_CONVERSATIONS`] at a time, writes the count to the header, and answers with it:
//!   fewer than asked when the machine has no more, or the object spans no more.
//! - *A setting on a conversation*, keeping it in VRAM ([`ASK_RESIDENT`]) or pinning its first
//!   cells ([`ASK_PIN`]): dovata takes the model's turn lock, as a program's step does, makes
//!   the setting if the handle still names the conversation, and answers 1, or 0 when it does
//!   not. Settings are made in the order programs ask, and none is capped: programs of one user
//!   that ask for more than fits are the programmer's to sort out.

use std::fs::OpenOptions;
use std::io::{self, Read as _, Write as _};
use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt};
use std::os::fd::{AsFd, OwnedFd};
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, MutexGuard};
use std::time::Duration;

use crate::memplan::record::{
    ASK_GROW, ASK_PIN, ASK_RESIDENT, C_GEN, C_LEN, C_PINNED, C_PURE, C_RESIDENT, C_PID, C_REPLY, C_START, C_STATE, ENDED, FORMAT, HEADER_WORDS, H_CELLS, H_CHANGE, H_CONVERSATIONS, H_FORMAT, H_GEN, H_RAM, H_STATES, H_TICK, LIVE, MOST_CONVERSATIONS, ROW_HEAD, R_BUSY,
    R_PID, R_START, START_CONVERSATIONS,
};
use crate::memplan::KvRecord;

use super::memory::{self, Map};

/// A request and its answer: one `i64` in the machine's order.
const MESSAGE: usize = 32;

/// How long a program may take to send its request or take its answer.
const PATIENCE: Duration = Duration::from_secs(2);

/// Purpose: This struct holds one model's record.
pub(crate) struct Record {
    /// The shared memory object's name, which programs open it by.
    name: String,
    /// Where programs ask for more conversations.
    socket: PathBuf,
    /// The model's turn lock, `instance-0.lock` in its directory, which a setting is made
    /// with.
    turn: PathBuf,
    /// The swap file, for a cache whose pages can be moved and a `--kv-disk` that is not 0.
    swap: Option<PathBuf>,
    /// The object.
    fd: OwnedFd,
    /// The whole object, mapped, which dovata reads and writes a word at a time. Only the
    /// part with memory is touched.
    map: Map,
    /// Its layout.
    layout: KvRecord,
    /// The conversations that have memory.
    conversations: Mutex<u64>,
}

impl Record {
    /// Purpose: This function makes a model's record, with memory for
    /// [`START_CONVERSATIONS`] and every other part.
    ///
    /// Inputs:
    /// - `name`: the shared memory object's name.
    /// - `socket`: where programs will ask for more conversations.
    /// - `layout`: the plan's record.
    /// - `swap`: where its swap file goes, in the model's directory.
    ///
    /// Outputs: the record, or the system's error, after which no name or file is left behind.
    pub(crate) fn new(
        name: &str,
        socket: PathBuf,
        layout: KvRecord,
        swap: &Path,
    ) -> io::Result<Record>
    {
        let made_swap = match layout.disk_pages * layout.page_bytes {
            0 => None,
            bytes => Some(make_swap(swap, bytes)?),
        };
        let made = memory::create_empty(name, span(&layout));
        let fd = match made {
            Ok(fd) => fd,
            Err(e) => {
                remove_swap(made_swap.as_deref());
                return Err(e);
            }
        };
        let len = usize::try_from(span(&layout)).map_err(|_| io::Error::other("the record is larger than this machine's addresses"));
        let made = len.and_then(|len| take(&fd, 0, HEADER_WORDS * 8).and_then(|()| Map::new(fd.as_fd(), 0, len, true)));
        let map = match made {
            Ok(map) => map,
            Err(e) => {
                memory::unlink_shared(name);
                remove_swap(made_swap.as_deref());
                return Err(e);
            }
        };
        let turn = swap.with_file_name("instance-0.lock");
        let record = Record { name: name.to_owned(), socket, turn, swap: made_swap, fd, map, layout, conversations: Mutex::new(0) };
        let made = record.map.store_word(H_FORMAT as usize, FORMAT).and_then(|()| record.grow(START_CONVERSATIONS).map(|_| ()));
        if let Err(e) = made {
            memory::unlink_shared(name);
            remove_swap(record.swap.as_deref());
            return Err(e);
        }
        Ok(record)
    }

    /// Purpose: This function gives the shared memory object's name.
    pub(crate) fn name(&self) -> &str
    {
        &self.name
    }

    /// Purpose: This function gives the path of the record's socket.
    pub(crate) fn socket(&self) -> &Path
    {
        &self.socket
    }

    /// Purpose: This function gives the path of the swap file, when the model has one.
    pub(crate) fn swap(&self) -> Option<&Path>
    {
        self.swap.as_deref()
    }

    /// Purpose: This function gives the bytes of the record that have memory.
    pub(crate) fn taken(&self) -> u64
    {
        self.layout.bytes_for(*self.lock())
    }

    /// Purpose: This function locks the count of conversations with memory.
    fn lock(&self) -> MutexGuard<'_, u64>
    {
        self.conversations.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Purpose: This function takes memory for `want` conversations, when they have none yet.
    ///
    /// Inputs:
    /// - `want`: the conversations a program needs.
    ///
    /// Outputs: the conversations with memory now, which are fewer than `want` when the
    /// object spans no more; or the system's error when the machine has no more memory.
    pub(crate) fn grow(
        &self,
        want: u64,
    ) -> io::Result<u64>
    {
        let mut have = self.lock();
        let most = (span(&self.layout) / 8 - self.layout.conversations) / self.layout.conversation_words;
        let next = want.div_ceil(START_CONVERSATIONS).saturating_mul(START_CONVERSATIONS).min(most);
        if next <= *have {
            return Ok(*have);
        }
        let from = match *have {
            0 => HEADER_WORDS * 8,
            n => self.layout.bytes_for(n),
        };
        take(&self.fd, from, self.layout.bytes_for(next) - from)?;
        self.map.store_word(H_CONVERSATIONS as usize, next as i64)?;
        *have = next;
        Ok(next)
    }

    /// Purpose: This function empties the record but for its format and how many
    /// conversations have memory, when the pool it lists pages of has gone back to what it
    /// started with. Called with the model's turn lock held and no program holding the model.
    ///
    /// Outputs: `Ok(())`, or the system's error, after which the record is as it was.
    pub(crate) fn reset(&self) -> io::Result<()>
    {
        let have = *self.lock();
        let from = HEADER_WORDS * 8;
        clear(&self.fd, from, self.layout.bytes_for(have) - from)?;
        for word in [H_TICK, H_GEN, H_CHANGE, H_CELLS, H_RAM, H_STATES] {
            self.map.store_word(word as usize, 0)?;
        }
        Ok(())
    }

    /// Purpose: This function ends the conversations of programs that are gone, and frees the
    /// rows of state they had replies under way in. A conversation's pages stay cached for
    /// any prompt that starts the same way, and a row stays as a saved state. Called with the
    /// model's turn lock held.
    ///
    /// Outputs: how many conversations it ended, or the system's error.
    pub(crate) fn end_gone(&self) -> io::Result<u64>
    {
        let have = *self.lock();
        let l = &self.layout;
        let mut gone = Gone::default();
        let mut ended = 0;
        for c in 0..have {
            let at = |k: u64| (l.conversations + c * l.conversation_words + k) as usize;
            if self.map.load_word(at(C_STATE))? != LIVE {
                continue;
            }
            if gone.is(self.map.load_word(at(C_PID))?, self.map.load_word(at(C_START))?) {
                self.map.store_word(at(C_STATE), ENDED)?;
                self.map.store_word(at(C_REPLY), 0)?;
                self.map.store_word(at(C_PID), 0)?;
                ended += 1;
            }
        }
        for row in 0..l.rows {
            let at = |k: u64| (l.row_heads + row * ROW_HEAD + k) as usize;
            if gone.is(self.map.load_word(at(R_PID))?, self.map.load_word(at(R_START))?) {
                self.map.store_word(at(R_BUSY), 0)?;
                self.map.store_word(at(R_PID), 0)?;
            }
        }
        Ok(ended)
    }

    /// Purpose: This function answers the programs that ask for more conversations, one
    /// after another, until `cancelled` is set and the socket is woken.
    ///
    /// Inputs:
    /// - `listener`: the record's socket.
    /// - `cancelled`: set when the model is removed.
    /// - `model`: the model's name, for the log.
    ///
    /// Outputs: none.
    pub(crate) fn serve(
        &self,
        listener: &UnixListener,
        cancelled: &AtomicBool,
        model: &str,
    )
    {
        for program in listener.incoming() {
            if cancelled.load(Ordering::Acquire) {
                return;
            }
            let Ok(mut program) = program else { continue };
            if let Err(e) = self.answer(&mut program) {
                // It went away, or sent something else; the next one is not its concern.
                eprintln!("dovata: a program asking for conversations of {model}: {e}");
            }
        }
    }

    /// Purpose: This function answers one program's request.
    fn answer(
        &self,
        program: &mut UnixStream,
    ) -> io::Result<()>
    {
        program.set_read_timeout(Some(PATIENCE))?;
        program.set_write_timeout(Some(PATIENCE))?;
        let mut ask = [0u8; MESSAGE];
        program.read_exact(&mut ask)?;
        let word = |i: usize| i64::from_ne_bytes(ask[i * 8..(i + 1) * 8].try_into().expect("eight bytes"));
        let answer = match word(0) {
            ASK_GROW => {
                let want = u64::try_from(word(1)).unwrap_or(0);
                match self.grow(want) {
                    Ok(n) => n as i64,
                    Err(e) => {
                        eprintln!("dovata: no memory for {want} conversations in {}: {e}", self.name);
                        *self.lock() as i64
                    }
                }
            }
            kind => i64::from(self.set(kind, word(1), word(2))?),
        };
        program.write_all(&answer.to_ne_bytes())
    }

    /// Purpose: This function makes a setting a program asked for on one conversation, with the
    /// model's turn lock held, as a program's step holds it.
    ///
    /// Inputs:
    /// - `kind`: [`ASK_RESIDENT`] or [`ASK_PIN`].
    /// - `handle`: the conversation, as programs name it: its generation above its slot plus one.
    /// - `value`: 1 to keep it in VRAM or 0 to let it move down; or the cells to pin, which it
    ///   must hold whole.
    ///
    /// Outputs: `true` when the setting was made; `false` when the handle names no conversation
    /// any more, or it holds fewer cells than are to be pinned; or the system's error.
    pub(crate) fn set(
        &self,
        kind: i64,
        handle: i64,
        value: i64,
    ) -> io::Result<bool>
    {
        let file = OpenOptions::new().read(true).write(true).create(true).truncate(false).mode(0o600).open(&self.turn)?;
        file.lock()?;
        let have = *self.lock();
        let slot = (handle & 0xffff_ffff) - 1;
        if handle <= 0 || slot < 0 || slot as u64 >= have {
            return Ok(false);
        }
        let l = &self.layout;
        let at = |k: u64| (l.conversations + slot as u64 * l.conversation_words + k) as usize;
        let named = self.map.load_word(at(C_STATE))? != 0 && self.map.load_word(at(C_GEN))? == handle >> 32;
        if !named {
            return Ok(false);
        }
        match kind {
            ASK_RESIDENT => self.map.store_word(at(C_RESIDENT), i64::from(value != 0))?,
            ASK_PIN => {
                let held = self.map.load_word(at(C_LEN))?.min(self.map.load_word(at(C_PURE))?);
                if held < value {
                    return Ok(false);
                }
                self.map.store_word(at(C_PINNED), value)?;
            }
            _ => return Err(io::Error::new(io::ErrorKind::InvalidData, format!("a program asked for setting {kind}, which dovata does not know"))),
        }
        Ok(true)
    }

    /// Purpose: This function removes the record's names, so no program opens it again, and
    /// wakes the thread that serves its socket, which then ends. Programs that mapped it
    /// keep it.
    pub(crate) fn unlink(&self)
    {
        let _ = UnixStream::connect(&self.socket);
        let _ = std::fs::remove_file(&self.socket);
        memory::unlink_shared(&self.name);
        remove_swap(self.swap.as_deref());
    }
}

/// Purpose: This function makes a model's swap file, readable and writable by this user only,
/// as long as its pages but with no disk taken: a page takes its bytes when one is first moved
/// there.
///
/// Inputs:
/// - `path`: where it goes; its directory is made when it is not there.
/// - `bytes`: its length.
///
/// Outputs: the path, or the system's error.
fn make_swap(
    path: &Path,
    bytes: u64,
) -> io::Result<PathBuf>
{
    if let Some(dir) = path.parent() {
        std::fs::DirBuilder::new().recursive(true).mode(0o700).create(dir)?;
    }
    let file = OpenOptions::new().read(true).write(true).create(true).truncate(true).mode(0o600).open(path)?;
    if let Err(e) = file.set_len(bytes) {
        let _ = std::fs::remove_file(path);
        return Err(e);
    }
    Ok(path.to_path_buf())
}

/// Purpose: This function removes a swap file, when there is one.
fn remove_swap(
    path: Option<&Path>,
)
{
    if let Some(path) = path {
        let _ = std::fs::remove_file(path);
    }
}

/// Purpose: This struct holds which programs [`Record::end_gone`] found gone or running, so
/// each is looked up once.
#[derive(Default)]
struct Gone {
    /// Each program asked about, by pid and start time, and whether it is gone.
    known: std::collections::HashMap<(i64, i64), bool>,
}

impl Gone {
    /// Purpose: This function says whether the program that started a conversation or row is
    /// gone: no process with its pid runs, or one that started at another time.
    ///
    /// Inputs:
    /// - `pid`, `start`: the words the program wrote, 0 for none.
    ///
    /// Outputs: `true` when it is gone; `false` for no program, or one still running.
    fn is(
        &mut self,
        pid: i64,
        start: i64,
    ) -> bool
    {
        if pid <= 0 {
            return false;
        }
        *self.known.entry((pid, start)).or_insert_with(|| {
            let started = u64::try_from(start).ok().filter(|s| *s > 0);
            !memory::holder_alive(pid as u32, started)
        })
    }
}

/// The conversations a record has addresses for on macOS, whose shared memory objects cannot
/// change size once made. A page of one gets memory only when it is first touched, so the
/// addresses cost nothing until conversations use them.
const MAC_MOST: u64 = 16_384;

/// Purpose: This function gives the bytes of addresses a record's object spans: on Linux, room
/// for [`MOST_CONVERSATIONS`], taken a part at a time; elsewhere for [`MAC_MOST`].
fn span(
    layout: &KvRecord,
) -> u64
{
    match cfg!(target_os = "linux") {
        true => layout.bytes_for(MOST_CONVERSATIONS),
        false => layout.bytes_for(MAC_MOST),
    }
}

/// Purpose: This function takes memory for part of the record, zeroed.
#[cfg(target_os = "linux")]
fn take(
    fd: &OwnedFd,
    offset: u64,
    bytes: u64,
) -> io::Result<()>
{
    memory::take(fd.as_fd(), offset, bytes)
}

/// Purpose: This function zeroes part of the record, giving its memory back and taking it
/// again.
#[cfg(target_os = "linux")]
fn clear(
    fd: &OwnedFd,
    offset: u64,
    bytes: u64,
) -> io::Result<()>
{
    memory::give_back(fd.as_fd(), offset, bytes)?;
    memory::take(fd.as_fd(), offset, bytes)
}

/// Purpose: This function zeroes part of the record: outside Linux no pool grows, so a
/// record is never emptied.
#[cfg(not(target_os = "linux"))]
fn clear(
    _fd: &OwnedFd,
    _offset: u64,
    _bytes: u64,
) -> io::Result<()>
{
    Ok(())
}

/// Purpose: This function takes memory for part of the record: an object outside Linux has
/// it already.
#[cfg(not(target_os = "linux"))]
fn take(
    _fd: &OwnedFd,
    _offset: u64,
    _bytes: u64,
) -> io::Result<()>
{
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memplan::record::CONVERSATION_HEAD;

    /// Purpose: This function gives a small layout: one page of 16 cells and two rows.
    fn small() -> KvRecord
    {
        KvRecord {
            page: 16,
            n_ctx: 16,
            vram_pages: 1,
            pool_pages: 1,
            disk_pages: 0,
            page_bytes: 0,
            rows: 2,
            refs: 128,
            twins: 129,
            ids: 130,
            row_heads: 146,
            row_ids: 158,
            conversations: 190,
            conversation_words: CONVERSATION_HEAD + 1,
        }
    }

    /// Purpose: This function reads one word of a record the way a program does, through
    /// the object's name.
    fn read_word(
        name: &str,
        word: u64,
    ) -> i64
    {
        let fd = memory::open_shared(name, false).unwrap();
        let map = Map::new(fd.as_fd(), 0, (word as usize + 1) * 8, false).unwrap();
        map.load_word(word as usize).unwrap()
    }

    #[test]
    fn a_record_starts_with_its_format_and_conversations_and_grows_in_steps()
    {
        let name = format!("/dovata.{:016x}.record", u64::from(std::process::id()) << 12);
        let dir = std::env::temp_dir();
        let r = Record::new(&name, dir.join("record-test.sock"), small(), &dir.join("no-swap")).unwrap();
        assert!(r.swap().is_none(), "no swap file without pages for one");
        assert_eq!(read_word(&name, H_FORMAT), FORMAT);
        assert_eq!(read_word(&name, H_CONVERSATIONS), START_CONVERSATIONS as i64);
        assert_eq!(r.taken(), small().bytes_for(START_CONVERSATIONS));
        assert_eq!(r.grow(5).unwrap(), START_CONVERSATIONS, "fewer than it has takes nothing");
        assert_eq!(r.grow(START_CONVERSATIONS + 1).unwrap(), 2 * START_CONVERSATIONS);
        assert_eq!(read_word(&name, H_CONVERSATIONS), 2 * START_CONVERSATIONS as i64);
        let most = if cfg!(target_os = "linux") { MOST_CONVERSATIONS } else { MAC_MOST };
        assert_eq!(r.grow(u64::MAX).unwrap(), most, "no more than it spans");
        r.unlink();
        assert!(memory::open_shared(&name, false).is_err(), "the name is gone");
    }

    #[test]
    fn emptying_a_record_keeps_its_format_and_conversations_and_clears_the_rest()
    {
        let name = format!("/dovata.{:016x}.record", (u64::from(std::process::id()) << 12) + 3);
        let dir = std::env::temp_dir();
        let r = Record::new(&name, dir.join("reset.sock"), small(), &dir.join("no-swap")).unwrap();
        let map = &r.map;
        for word in [H_CHANGE, H_GEN, small().refs, small().conversations] {
            map.store_word(word as usize, 7).unwrap();
        }
        r.reset().unwrap();
        assert_eq!(map.load_word(H_FORMAT as usize).unwrap(), FORMAT);
        assert_eq!(map.load_word(H_CONVERSATIONS as usize).unwrap(), START_CONVERSATIONS as i64);
        for word in [H_CHANGE, H_GEN, small().refs, small().conversations] {
            let left = map.load_word(word as usize).unwrap();
            if cfg!(target_os = "linux") {
                assert_eq!(left, 0, "word {word}");
            }
        }
        r.unlink();
    }

    #[test]
    fn the_conversations_and_rows_of_a_program_that_is_gone_are_ended_and_freed()
    {
        let name = format!("/dovata.{:016x}.record", (u64::from(std::process::id()) << 12) + 4);
        let dir = std::env::temp_dir();
        let l = small();
        let r = Record::new(&name, dir.join("gone.sock"), l, &dir.join("no-swap")).unwrap();
        let mut child = std::process::Command::new("true").spawn().unwrap();
        child.wait().unwrap();
        let (dead, me) = (i64::from(child.id()), i64::from(std::process::id()));
        let conversation = |c: u64, k: u64| (l.conversations + c * l.conversation_words + k) as usize;
        let row = |n: u64, k: u64| (l.row_heads + n * ROW_HEAD + k) as usize;
        for (c, pid) in [(0, dead), (1, me)] {
            r.map.store_word(conversation(c, C_STATE), LIVE).unwrap();
            r.map.store_word(conversation(c, C_REPLY), 1).unwrap();
            r.map.store_word(conversation(c, C_PID), pid).unwrap();
            r.map.store_word(row(c, R_BUSY), 1).unwrap();
            r.map.store_word(row(c, R_PID), pid).unwrap();
        }
        assert_eq!(r.end_gone().unwrap(), 1);
        assert_eq!(r.map.load_word(conversation(0, C_STATE)).unwrap(), ENDED);
        assert_eq!(r.map.load_word(conversation(0, C_REPLY)).unwrap(), 0);
        assert_eq!(r.map.load_word(conversation(1, C_STATE)).unwrap(), LIVE, "this process runs");
        assert_eq!(r.map.load_word(row(0, R_BUSY)).unwrap(), 0);
        assert_eq!(r.map.load_word(row(1, R_BUSY)).unwrap(), 1);
        assert_eq!(r.end_gone().unwrap(), 0, "nothing more to end");
        r.unlink();
    }

    #[test]
    fn a_setting_is_made_on_the_conversation_a_handle_names_and_no_other()
    {
        let name = format!("/dovata.{:016x}.record", (u64::from(std::process::id()) << 12) + 5);
        let dir = std::env::temp_dir().join(format!("dovata-set-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let l = small();
        let r = Record::new(&name, dir.join("set.sock"), l, &dir.join("kv-swap")).unwrap();
        let at = |c: u64, k: u64| (l.conversations + c * l.conversation_words + k) as usize;
        // Conversation 3, of generation 9, holds 40 cells, all pure.
        for (k, v) in [(C_STATE, LIVE), (C_GEN, 9), (C_LEN, 40), (C_PURE, 40)] {
            r.map.store_word(at(3, k), v).unwrap();
        }
        let handle = (9 << 32) | 4;
        assert!(r.set(ASK_RESIDENT, handle, 1).unwrap());
        assert_eq!(r.map.load_word(at(3, C_RESIDENT)).unwrap(), 1);
        assert!(r.set(ASK_PIN, handle, 32).unwrap());
        assert_eq!(r.map.load_word(at(3, C_PINNED)).unwrap(), 32);
        assert!(!r.set(ASK_PIN, handle, 41).unwrap(), "more than it holds");
        assert!(!r.set(ASK_RESIDENT, (8 << 32) | 4, 0).unwrap(), "a stale handle");
        assert_eq!(r.map.load_word(at(3, C_RESIDENT)).unwrap(), 1);
        assert!(!r.set(ASK_RESIDENT, (9 << 32) | 1000, 1).unwrap(), "a slot past the table");
        assert!(r.set(ASK_RESIDENT, handle, 0).unwrap());
        assert_eq!(r.map.load_word(at(3, C_RESIDENT)).unwrap(), 0);
        r.unlink();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_swap_file_is_made_as_long_as_its_pages_and_goes_with_the_record()
    {
        let name = format!("/dovata.{:016x}.record", (u64::from(std::process::id()) << 12) + 2);
        let dir = std::env::temp_dir().join(format!("dovata-swap-{}", std::process::id()));
        let path = dir.join("m").join("kv-swap");
        let layout = KvRecord { disk_pages: 3, page_bytes: 4096, ..small() };
        let r = Record::new(&name, dir.join("s.sock"), layout, &path).unwrap();
        assert_eq!(r.swap(), Some(path.as_path()));
        let meta = std::fs::metadata(&path).unwrap();
        assert_eq!(meta.len(), 3 * 4096);
        assert_eq!(std::os::unix::fs::MetadataExt::mode(&meta) & 0o777, 0o600);
        r.unlink();
        assert!(!path.exists(), "the swap file goes with the record");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_program_asks_over_the_socket_and_hears_the_count()
    {
        let name = format!("/dovata.{:016x}.record", (u64::from(std::process::id()) << 12) + 1);
        let socket = std::env::temp_dir().join(format!("dovata-record-{}.sock", std::process::id()));
        let _ = std::fs::remove_file(&socket);
        let r = std::sync::Arc::new(Record::new(&name, socket.clone(), small(), &socket.with_extension("swap")).unwrap());
        let listener = UnixListener::bind(&socket).unwrap();
        let cancelled = std::sync::Arc::new(AtomicBool::new(false));
        let (served, stop) = (std::sync::Arc::clone(&r), std::sync::Arc::clone(&cancelled));
        let thread = std::thread::spawn(move || served.serve(&listener, &stop, "test"));
        let mut program = UnixStream::connect(&socket).unwrap();
        let ask: Vec<u8> = [ASK_GROW, 300, 0, 0].iter().flat_map(|w| w.to_ne_bytes()).collect();
        program.write_all(&ask).unwrap();
        let mut answer = [0u8; 8];
        program.read_exact(&mut answer).unwrap();
        assert_eq!(i64::from_ne_bytes(answer), 3 * START_CONVERSATIONS as i64);
        cancelled.store(true, Ordering::Release);
        r.unlink();
        thread.join().unwrap();
    }
}
