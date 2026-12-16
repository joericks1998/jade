//! A region of VRAM that grows: its addresses, the pieces of memory behind them, and the
//! socket programs ask for more through. See design/dovata-shared-pool.md.
//!
//! A program connects to the pool's socket and sends a [`REQUEST`]: how many pieces it has
//! mapped, then the cells and the states it needs. The answer is a [`REPLY`] for each piece
//! it has not mapped, its offset and bytes, carrying the piece as a file descriptor, then
//! one of no bytes with the cells and states that have memory. They are fewer than it asked
//! for when the GPU has no more to give.

use std::io::{self, Read as _};
use std::os::fd::AsFd;
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Duration;

use crate::memplan::{Grown, Plan, Region};

use super::cuda::{Gpu, Span};
use super::memory;

/// A request: pieces mapped, cells and states, each an `i64` in the machine's order.
const REQUEST: usize = 24;

/// One message of an answer: offset, bytes and 0 for a piece; cells, 0 and states last.
const REPLY: usize = 24;

/// How long a program may take to send its request or take its answer.
const PATIENCE: Duration = Duration::from_secs(2);

/// The VRAM a pool leaves free when it grows, for other programs' CUDA contexts and the
/// desktop.
const KEPT: u64 = 512 << 20;

/// Purpose: This struct holds one growing region of a model.
pub(crate) struct Pool {
    /// The region's id in the plan.
    region: u16,
    /// Where programs ask.
    socket: PathBuf,
    /// The GPU it is on.
    gpu: Arc<Gpu>,
    /// Its memory so far.
    memory: Mutex<Memory>,
}

/// Purpose: This struct holds a pool's memory so far.
struct Memory {
    /// Its addresses and the pieces behind them, in the order they were added.
    span: Span,
    /// The rows that have memory.
    grown: Grown,
    /// What was last refused, so that a program asking again is not logged again.
    refused: Option<Grown>,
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
    ///
    /// Outputs: the pool, or the driver's error.
    pub(crate) fn new(
        gpu: &Arc<Gpu>,
        plan: &Plan,
        region: &Region,
        socket: PathBuf,
    ) -> Result<Pool, String>
    {
        let span = gpu.reserve(region.bytes)?;
        let mut memory = Memory { span, grown: Grown::default(), refused: None };
        memory.grow(plan, region.id, region.start.unwrap_or_default())?;
        Ok(Pool { region: region.id, socket, gpu: Arc::clone(gpu), memory: Mutex::new(memory) })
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
            memory::send_with_fd(program.as_fd(), &reply(offset, bytes, 0), Some(piece.as_fd()))?;
        }
        let now = memory.grown;
        memory::send_with_fd(program.as_fd(), &reply(now.cells, 0, now.states), None)?;
        Ok(now != before)
    }

    /// Purpose: This function grows the pool, unless it would leave the GPU less than
    /// [`KEPT`].
    fn grow_if_room(
        &self,
        memory: &mut Memory,
        plan: &Plan,
        to: Grown,
    ) -> Result<(), String>
    {
        let need: u64 = plan.extents(self.region, memory.grown, plan.whole(self.region, to)).iter().map(|e| e.bytes).sum();
        let (free, _) = self.gpu.memory()?;
        if need + KEPT > free {
            return Err(format!("that takes {need} more bytes of VRAM, and {free} are free, of which {KEPT} are kept"));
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
