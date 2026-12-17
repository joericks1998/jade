//! A region that grows, in VRAM or in RAM: its addresses, the pieces of memory behind them,
//! and the socket programs ask for more through. See design/dovata-shared-pool.md.
//!
//! A program connects to the pool's socket and sends a [`REQUEST`]: how many pieces it has
//! mapped, then the cells and the states it needs. The answer is a [`REPLY`] for each piece
//! it has not mapped, its offset and bytes, carrying a piece of VRAM as a file descriptor, then
//! one of no bytes with the cells and states that have memory. They are fewer than it asked
//! for when the machine has no more to give. RAM comes with no descriptor: the program maps the
//! region's shared memory object itself, whole, and uses only the pieces it was told of.
//!
//! When no program holds the model, a pool goes back to what it started with.

use std::io::{self, Read as _};
use std::os::fd::{AsFd, OwnedFd};
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Duration;

use crate::memplan::{Grown, Plan, Region, VRAM_KEPT};
use crate::target::RegionKind;

use super::cuda::{Gpu, Locked, Span};
use super::memory::{self, Map};

/// A request: pieces mapped, cells and states, each an `i64` in the machine's order.
const REQUEST: usize = 24;

/// One message of an answer: offset, bytes and 0 for a piece; cells, 0 and states last.
const REPLY: usize = 24;

/// How long a program may take to send its request or take its answer.
const PATIENCE: Duration = Duration::from_secs(2);

/// The RAM a pool leaves the rest of the machine when it grows.
const RAM_KEPT: u64 = 1 << 30;

/// Purpose: This struct holds one growing region of a model.
pub(crate) struct Pool {
    /// The region's id in the plan.
    region: u16,
    /// What it has when the model is added, and goes back to.
    start: Grown,
    /// Where programs ask.
    socket: PathBuf,
    /// The GPU it is on, or that reads it.
    gpu: Arc<Gpu>,
    /// Its memory so far.
    memory: Mutex<Memory>,
}

/// Purpose: This struct holds a pool's memory so far.
struct Memory {
    /// Its addresses and the pieces behind them, in the order they were added.
    span: Place,
    /// The rows that have memory.
    grown: Grown,
    /// What was last refused, so that a program asking again is not logged again.
    refused: Option<Grown>,
}

/// Purpose: This enum holds where a pool's memory is.
enum Place {
    /// On the GPU.
    Vram(Span),
    /// In a shared memory object, which the GPU reads over PCIe.
    Ram(Object),
}

/// Purpose: This struct holds a shared memory object whose memory is taken in pieces.
struct Object {
    /// Its name, which programs open it by.
    name: String,
    /// The object.
    fd: OwnedFd,
    /// The GPU whose driver locks the pieces in place.
    gpu: Arc<Gpu>,
    /// The pieces, in the order they were taken.
    pieces: Vec<Part>,
}

/// Purpose: This struct holds one piece of an [`Object`].
struct Part {
    /// Where it starts.
    offset: u64,
    /// Its bytes.
    bytes: u64,
    /// What keeps it in place; before the mapping, so it goes first.
    _lock: Locked,
    /// Its mapping here, which the lock is on.
    _map: Map,
}

impl Object {
    /// Purpose: This function takes the memory for one piece and locks it in place.
    fn add(
        &mut self,
        offset: u64,
        bytes: u64,
    ) -> Result<(), String>
    {
        let len = usize::try_from(bytes).map_err(|_| "the piece is larger than this program's address space".to_string())?;
        memory::take(self.fd.as_fd(), offset, bytes).map_err(|e| e.to_string())?;
        let locked = Map::new(self.fd.as_fd(), offset, len, true).map_err(|e| e.to_string()).and_then(|map| Ok((self.gpu.lock(&map)?, map)));
        match locked {
            Ok((lock, map)) => {
                self.pieces.push(Part { offset, bytes, _lock: lock, _map: map });
                Ok(())
            }
            Err(e) => {
                let _ = memory::give_back(self.fd.as_fd(), offset, bytes);
                Err(e)
            }
        }
    }

    /// Purpose: This function gives back the pieces past the first `keep`, which no program
    /// uses.
    fn truncate(
        &mut self,
        keep: usize,
    )
    {
        for part in self.pieces.split_off(keep) {
            let (offset, bytes) = (part.offset, part.bytes);
            drop(part);
            if let Err(e) = memory::give_back(self.fd.as_fd(), offset, bytes) {
                eprintln!("dovata: giving {bytes} bytes of RAM back: {e}");
            }
        }
    }
}

impl Place {
    /// Purpose: This function puts memory behind some of the addresses.
    fn add(
        &mut self,
        offset: u64,
        bytes: u64,
    ) -> Result<(), String>
    {
        match self {
            Place::Vram(span) => span.add(offset, bytes),
            Place::Ram(object) => object.add(offset, bytes),
        }
    }

    /// Purpose: This function clears the pieces from the `first` on. RAM comes cleared.
    fn clear_from(
        &self,
        first: usize,
    ) -> Result<(), String>
    {
        match self {
            Place::Vram(span) => span.clear_from(first),
            Place::Ram(_) => Ok(()),
        }
    }

    /// Purpose: This function takes back the pieces past the first `keep`.
    fn truncate(
        &mut self,
        keep: usize,
    )
    {
        match self {
            Place::Vram(span) => span.truncate(keep),
            Place::Ram(object) => object.truncate(keep),
        }
    }

    /// Purpose: This function gives how many pieces there are.
    fn count(&self) -> usize
    {
        match self {
            Place::Vram(span) => span.count(),
            Place::Ram(object) => object.pieces.len(),
        }
    }

    /// Purpose: This function gives the bytes of memory there are.
    fn taken(&self) -> u64
    {
        match self {
            Place::Vram(span) => span.taken(),
            Place::Ram(object) => object.pieces.iter().map(|p| p.bytes).sum(),
        }
    }

    /// Purpose: This function gives where piece `i` is, and its bytes.
    fn extent(
        &self,
        i: usize,
    ) -> (u64, u64)
    {
        match self {
            Place::Vram(span) => span.extent(i),
            Place::Ram(object) => (object.pieces[i].offset, object.pieces[i].bytes),
        }
    }

    /// Purpose: This function gives the descriptor a program maps piece `i` from, or `None`
    /// for RAM.
    fn export(
        &self,
        i: usize,
    ) -> Result<Option<OwnedFd>, String>
    {
        match self {
            Place::Vram(span) => span.export(i).map(Some),
            Place::Ram(_) => Ok(None),
        }
    }
}

impl Pool {
    /// Purpose: This function reserves a region's addresses and takes the memory it starts
    /// with.
    ///
    /// Inputs:
    /// - `gpu`: the GPU.
    /// - `plan`: the model's plan.
    /// - `region`: one of its regions that grow.
    /// - `socket`: where programs will ask for more.
    /// - `object`: the name of the shared memory object of a region in RAM.
    ///
    /// Outputs: the pool, or the driver's or the system's error.
    pub(crate) fn new(
        gpu: &Arc<Gpu>,
        plan: &Plan,
        region: &Region,
        socket: PathBuf,
        object: &str,
    ) -> Result<Pool, String>
    {
        let span = match region.kind {
            RegionKind::Vram => Place::Vram(gpu.reserve(region.bytes)?),
            _ => {
                let fd = memory::create_empty(object, region.bytes).map_err(|e| format!("shared memory {object}: {e}"))?;
                Place::Ram(Object { name: object.to_owned(), fd, gpu: Arc::clone(gpu), pieces: Vec::new() })
            }
        };
        let mut memory = Memory { span, grown: Grown::default(), refused: None };
        memory.grow(plan, region.id, region.start.unwrap_or_default())?;
        Ok(Pool { region: region.id, start: region.start.unwrap_or_default(), socket, gpu: Arc::clone(gpu), memory: Mutex::new(memory) })
    }

    /// Purpose: This function locks the pool's memory.
    fn memory(&self) -> MutexGuard<'_, Memory>
    {
        self.memory.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Purpose: This function gives the bytes of VRAM the pool has.
    pub(crate) fn taken(&self) -> u64
    {
        self.memory().span.taken()
    }

    /// Purpose: This function gives the path of the pool's socket.
    pub(crate) fn socket(&self) -> &Path
    {
        &self.socket
    }

    /// Purpose: This function gives the name of the shared memory object a pool in RAM is in.
    pub(crate) fn object(&self) -> Option<String>
    {
        match &self.memory().span {
            Place::Vram(_) => None,
            Place::Ram(object) => Some(object.name.clone()),
        }
    }

    /// Purpose: This function gives back what the pool has grown by, when no program uses it.
    ///
    /// Inputs:
    /// - `plan`: the model's plan.
    /// - `is_used`: says whether a program holds the model. It is asked with the pool locked: a
    ///   program says it holds the model before it asks a pool for its pieces, so one that comes
    ///   later finds the pool as this leaves it.
    ///
    /// Outputs: the bytes given back, 0 when a program uses it or it has not grown.
    pub(crate) fn shrink(
        &self,
        plan: &Plan,
        is_used: impl FnOnce() -> bool,
    ) -> u64
    {
        let mut memory = self.memory();
        let start = plan.whole(self.region, self.start);
        if memory.grown == start || is_used() {
            return 0;
        }
        let before = memory.span.taken();
        // The first pieces are the ones it started with, one for each tensor.
        let keep = plan.extents(self.region, Grown::default(), start).len();
        memory.span.truncate(keep);
        memory.grown = start;
        memory.refused = None;
        before - memory.span.taken()
    }

    /// Purpose: This function gives the PCI bus id of the GPU the pool is on.
    pub(crate) fn device(&self) -> &str
    {
        &self.gpu.pci_bus_id
    }

    /// Purpose: This function answers one program: it grows the pool when the program needs
    /// more than it has and the GPU has it, and sends every piece the program lacks.
    ///
    /// Inputs:
    /// - `plan`: the model's plan.
    /// - `program`: the connection.
    ///
    /// Outputs: whether the pool grew, or an error from the connection or the driver, after
    /// which the program has no answer it can use.
    pub(crate) fn answer(
        &self,
        plan: &Plan,
        program: &mut UnixStream,
    ) -> io::Result<bool>
    {
        program.set_read_timeout(Some(PATIENCE))?;
        program.set_write_timeout(Some(PATIENCE))?;
        let mut request = [0u8; REQUEST];
        program.read_exact(&mut request)?;
        let word = |i: usize| i64::from_ne_bytes(request[i * 8..(i + 1) * 8].try_into().expect("eight bytes"));
        let rows = |i: usize| u64::try_from(word(i)).unwrap_or(0);
        let mut memory = self.memory();
        let asked = Grown { cells: rows(1).max(memory.grown.cells), states: rows(2).max(memory.grown.states) };
        let before = memory.grown;
        if plan.whole(self.region, asked) != before {
            if let Err(e) = self.grow_if_room(&mut memory, plan, asked) {
                if memory.refused.replace(asked) != Some(asked) {
                    eprintln!("dovata: a program asked for {} cells and {} states: {e}", asked.cells, asked.states);
                }
            }
        }
        for i in usize::try_from(word(0)).unwrap_or(0)..memory.span.count() {
            let (offset, bytes) = memory.span.extent(i);
            let piece = memory.span.export(i).map_err(io::Error::other)?;
            memory::send_with_fd(program.as_fd(), &reply(offset, bytes, 0), piece.as_ref().map(AsFd::as_fd))?;
        }
        let now = memory.grown;
        memory::send_with_fd(program.as_fd(), &reply(now.cells, 0, now.states), None)?;
        Ok(now != before)
    }

    /// Purpose: This function grows the pool, unless it would leave the GPU less than
    /// [`VRAM_KEPT`], or the machine less than [`RAM_KEPT`].
    fn grow_if_room(
        &self,
        memory: &mut Memory,
        plan: &Plan,
        to: Grown,
    ) -> Result<(), String>
    {
        let need: u64 = plan.extents(self.region, memory.grown, plan.whole(self.region, to)).iter().map(|e| e.bytes).sum();
        let (what, free, kept) = match memory.span {
            Place::Vram(_) => ("VRAM", self.gpu.memory()?.0, VRAM_KEPT),
            Place::Ram(_) => ("RAM", crate::machine::usage(None).map_err(|e| e.to_string())?.memory.available_bytes, RAM_KEPT),
        };
        if need + kept > free {
            return Err(format!("that takes {need} more bytes of {what}, and {free} are free, of which {kept} are kept"));
        }
        memory.grow(plan, self.region, to)
    }
}

impl Memory {
    /// Purpose: This function puts memory behind the rows `to` asks for, cleared. Without
    /// room for all of it, the pool stays as it was.
    ///
    /// The pieces are cleared before any program can have one, since a clear still under way
    /// would reach what the program has written.
    fn grow(
        &mut self,
        plan: &Plan,
        region: u16,
        to: Grown,
    ) -> Result<(), String>
    {
        let to = plan.whole(region, to);
        let had = self.span.count();
        for e in plan.extents(region, self.grown, to) {
            if let Err(why) = self.span.add(e.offset, e.bytes) {
                self.span.truncate(had);
                return Err(why);
            }
        }
        if let Err(why) = self.span.clear_from(had) {
            self.span.truncate(had);
            return Err(why);
        }
        self.grown = to;
        Ok(())
    }
}

/// Purpose: This function writes one message of an answer.
fn reply(
    a: u64,
    b: u64,
    c: u64,
) -> [u8; REPLY]
{
    let mut out = [0u8; REPLY];
    for (i, v) in [a, b, c].into_iter().enumerate() {
        out[i * 8..(i + 1) * 8].copy_from_slice(&v.to_ne_bytes());
    }
    out
}
