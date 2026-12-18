//! Author: Joe Ricks
//! File: src/host/server.rs
//! Description: The dovata process: holds every model added to it, each planned for this
//! machine and loaded into memory or VRAM, keeps a record of each in its run directory for
//! programs to read, and takes the requests programs leave there when a signal says one
//! is waiting.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs::File;
use std::io::{self, Read as _};
use std::os::fd::{AsFd, OwnedFd};
use std::os::unix::fs::{DirBuilderExt, FileExt, MetadataExt, OpenOptionsExt};
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use crate::layout::{self, Layout};
use crate::load::Model as GgufModel;
use crate::memplan::{Backing, ExpertPool, Piece, Plan};
use crate::quantize::Ftype;
use crate::target::{RegionKind, Target, PROGRAM_VRAM};

use super::client::{self, LeaseFile};
use super::cuda::{self, Gpu, Locked, Vram};
use super::memory::{self, Map};
use super::pool::Pool;
use super::record::Record;
use super::signal::{Wake, Wakeup};
use super::state::{self, Op, ProcessRecord, FORMAT, FORMAT_PIECES, FORMAT_SOCKETS};
use super::{check_name, fits, holds, run_dir, HeldFile, Holds, HeldModel, HeldRecord, HeldRegion, HostError, ModelInfo, Open, Ready, Spec, State, TokenizerUse};

/// How long the process waits for a signal before it looks for requests anyway, in case
/// one was left without a signal.
const LOOK_EVERY: Duration = Duration::from_secs(1);

/// How often a model's record is rewritten while it loads, so status shows progress.
const PROGRESS_EVERY: Duration = Duration::from_millis(250);

/// How long a stopping process waits for adds still planning, which remove the names of
/// any memory they made once they see it stopping.
const ADDS_WAIT: Duration = Duration::from_secs(10);

/// The page-locked buffer weights are read into on their way to VRAM, in bytes.
const STAGE_BYTES: usize = 64 << 20;

/// The RAM a model leaves the rest of the machine when it is added.
const RAM_KEPT: u64 = 1 << 30;

/// Purpose: This struct holds one part file of a model, open and mapped whole.
struct Part {
    /// The file, which weights bound for VRAM are read from.
    file: File,
    /// The whole file, mapped read-only.
    map: Map,
    /// The file as the process loaded it, as the model's record gives it.
    record: HeldFile,
}

/// Purpose: This enum holds one allocated region: a named shared memory object, mapped,
/// or VRAM handed to programs as a file descriptor.
enum Alloc {
    /// A named shared memory object.
    Shared {
        /// The object's name.
        name: String,
        /// The object, kept open while the process holds the model.
        _fd: OwnedFd,
        /// What keeps its pages in place on a machine whose GPU reads them over PCIe.
        /// Before `map`, so it is dropped first.
        _lock: Option<Locked>,
        /// The object, mapped read-write.
        map: Map,
        /// Whether it holds only the KV cache and recurrent state of a model that is not
        /// on an NVIDIA GPU. Those take memory as a conversation fills them: such a
        /// region is not touched at load, and counts against the machine only as it is
        /// used.
        grows: bool,
    },
    /// VRAM, freed when the model is dropped.
    Vram {
        /// The allocation.
        mem: Vram,
        /// The GPU's PCI bus id.
        device: String,
    },
    /// VRAM that grows, freed when the model is dropped.
    Pool(Pool),
}

impl Alloc {
    /// Purpose: This function gives the bytes the allocation takes.
    ///
    /// Inputs: none.
    ///
    /// Outputs: its size, rounded up to whole pages or VRAM grains.
    fn len(&self) -> u64
    {
        match self {
            Alloc::Shared { map, .. } => map.len() as u64,
            Alloc::Vram { mem, .. } => mem.len(),
            Alloc::Pool(pool) => pool.taken(),
        }
    }
}

/// Purpose: This struct holds a plan's memory as the process holds it.
struct Held {
    /// Each part file, part 1 first.
    parts: Vec<Part>,
    /// One per region, in id order: the allocation for an allocated region, `None` for
    /// a window of a part file.
    allocs: Vec<Option<Alloc>>,
    /// Whether any region is a window of a part file, so the files count as memory the
    /// model holds. A model in VRAM only reads its files once, to copy them in.
    maps_files: bool,
    /// The socket programs are handed the model's VRAM through, one region at a time.
    vram_socket: PathBuf,
    /// The record of the KV cache every program shares, for a model with a cache.
    record: Option<Record>,
}

/// Purpose: This struct holds one model the process holds: its plan, its memory, and
/// how far loading it has got.
struct Hosted {
    /// The model's name in the process.
    name: String,
    /// The plan the memory is laid out by.
    plan: Plan,
    /// Which model it is.
    info: ModelInfo,
    /// The memory.
    held: Held,
    /// Bytes loaded so far.
    loaded: AtomicU64,
    /// Bytes to load in all, and the bytes the model counts against the machine.
    total: u64,
    /// Whether loading has finished.
    ready: AtomicBool,
    /// Set when the model is taken out, so a load still copying into VRAM stops.
    cancelled: AtomicBool,
    /// When it was added, in seconds since 1970.
    added: u64,
}

/// Purpose: This struct holds the process's models and the names being added.
#[derive(Default)]
struct Table {
    /// Every model, by name.
    models: BTreeMap<String, Arc<Hosted>>,
    /// Names whose models are being planned, so a second add of one is refused before it
    /// makes shared memory under the same names.
    adding: BTreeSet<String>,
    /// Models taken out whose VRAM a program may still hold, kept until no program
    /// that leased them runs.
    retired: Vec<Retired>,
    /// Set when the process stops; an add that finishes afterwards is refused.
    stopping: bool,
}

/// Purpose: This struct holds a model taken out of the process whose VRAM programs may
/// still hold. Freeing VRAM another process has open is undefined in CUDA, so it is
/// freed only once every program that leased it has exited.
struct Retired {
    /// The model, and with it its VRAM.
    model: Arc<Hosted>,
    /// The leases that held it when it was taken out. Each one holds until its file is
    /// removed or its program exits.
    leases: Vec<LeaseFile>,
}

/// Purpose: This struct holds everything the process's threads share.
struct Server {
    /// The run directory.
    dir: PathBuf,
    /// The models.
    table: Mutex<Table>,
    /// The NVIDIA GPU, opened the first time a model is held in VRAM. A failure is not
    /// kept, so a driver loaded after dovata started is found on the next add.
    gpu: Mutex<Option<Arc<Gpu>>>,
    /// The programs found stopped while they held a model's turn, and when each was first
    /// found so.
    stopped: Mutex<HashMap<u32, Instant>>,
}

impl Server {
    /// Purpose: This function gives the GPU VRAM regions are allocated on, opening it on
    /// first use.
    ///
    /// Inputs: none.
    ///
    /// Outputs: the GPU, or a message saying why it cannot be opened.
    fn gpu(&self) -> Result<Arc<Gpu>, String>
    {
        let mut gpu = self.gpu.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(g) = &*gpu {
            return Ok(Arc::clone(g));
        }
        let g = Gpu::first()?;
        *gpu = Some(Arc::clone(&g));
        Ok(g)
    }
}

/// Purpose: This struct holds the process's place in the run directory while it runs:
/// a lock on `dovata.lock`, held until the process exits. Dropping it removes the names
/// of every model's shared memory and the process's records, on a stop, an error and a
/// panic alike. Requests and answers stay, so a program can read the answer to its stop;
/// the next start removes them.
struct Claim {
    /// The run directory.
    dir: PathBuf,
    /// The lock file, locked for as long as the process runs. The system releases the
    /// lock when the process exits, however it exits.
    _lock: File,
}

impl Drop for Claim {
    /// Purpose: This function removes the process's files from the run directory.
    ///
    /// Inputs: none.
    ///
    /// Outputs: none.
    fn drop(&mut self)
    {
        // A stop has removed these names already; no other process can have made them
        // again, since it cannot start until this one gives back the lock.
        for name in state::shared_names_in(&self.dir) {
            memory::unlink_shared(&name);
        }
        let _ = std::fs::remove_file(state::process_path(&self.dir));
        let _ = std::fs::remove_dir_all(state::models_dir(&self.dir));
        let _ = std::fs::remove_dir_all(state::pools_dir(&self.dir));
    }
}

/// Purpose: This function runs the dovata process: it takes the run directory's lock, and
/// takes requests until it is stopped. It starts with no models; each add request plans
/// one and loads it.
///
/// Inputs:
/// - `ready`: called once the process takes requests. It returns `false` when nobody is
///   listening any more, such as a `dovata start` that was stopped with Ctrl-C, and the
///   process then stops.
///
/// Outputs: `Ok(())` after a stop request or a stop signal, or a [`HostError`], such as
/// [`HostError::AlreadyRunning`].
pub fn serve(
    ready: impl FnOnce(&Ready) -> bool,
) -> Result<(), HostError>
{
    serve_in(&run_dir()?, ready)
}

/// Purpose: This function runs the dovata process in a given run directory.
///
/// Inputs:
/// - `dir`: the run directory.
/// - `ready`: as for [`serve`].
///
/// Outputs: as for [`serve`].
pub(crate) fn serve_in(
    dir: &Path,
    ready: impl FnOnce(&Ready) -> bool,
) -> Result<(), HostError>
{
    let claim = claim(dir)?;
    // The handlers go in before the record says the process runs, since SIGUSR1's
    // default is to end the program.
    let wake = Wakeup::new().map_err(|e| HostError::Io(format!("cannot handle signals: {e}")))?;
    let pid = std::process::id();
    let version = env!("CARGO_PKG_VERSION");
    state::write_json(&state::process_path(dir), &ProcessRecord { format: FORMAT, pid, version: version.into(), started_unix: state::now() })?;
    let server = Arc::new(Server { dir: dir.to_path_buf(), table: Mutex::new(Table::default()), gpu: Mutex::new(None), stopped: Mutex::new(HashMap::new()) });
    eprintln!("dovata: pid {pid}, run directory {}", dir.display());
    if !ready(&Ready { pid, dir: dir.to_path_buf(), format: FORMAT, version: version.into() }) {
        eprintln!("dovata: nobody is waiting for the start any more, so it stops");
        return Ok(());
    }

    loop {
        if wake.wait(LOOK_EVERY) == Wake::Stop {
            let held = holders(&server);
            if held.is_empty() {
                eprintln!("dovata: stopping on a signal");
            } else {
                eprintln!("dovata: stopping on a signal, and freeing VRAM that running programs still hold: {held}");
            }
            break;
        }
        reap(&server);
        shrink(&server);
        end_stopped(&server);
        let mut stopping = false;
        for req in state::take_requests(dir) {
            if stopping {
                state::answer(dir, &req.id, Err("dovata is stopping".into()));
                continue;
            }
            match req.op {
                // Freeing VRAM a program still holds is undefined, so a stop request waits
                // for those programs; a stop signal does not.
                Op::Stop => match try_stop(&server) {
                    Ok(()) => {
                        state::answer(dir, &req.id, Ok(()));
                        eprintln!("dovata: stopping on request");
                        stopping = true;
                    }
                    Err(held) => state::answer(
                        dir,
                        &req.id,
                        Err(format!(
                            "dovata holds VRAM that running programs use: {held}. Stop those programs first, or stop dovata with SIGTERM, which frees the memory under them"
                        )),
                    ),
                },
                Op::Remove => {
                    let name = String::from_utf8_lossy(&req.body).into_owned();
                    let r = remove(&server, &name).map_err(|e| e.to_string());
                    state::answer(dir, &req.id, r);
                }
                // Planning a large model takes seconds, so each add gets a thread of its
                // own, and the process goes on taking requests meanwhile.
                Op::Add => {
                    let server = Arc::clone(&server);
                    std::thread::spawn(move || answer_add(server, req));
                }
            }
        }
        if stopping {
            break;
        }
    }
    shut_down(&server);
    drop(claim);
    eprintln!("dovata: stopped");
    Ok(())
}

/// Purpose: This function carries out an add request on a thread of its own, and answers
/// it.
///
/// Inputs:
/// - `server`: the process's state.
/// - `req`: the add request.
///
/// Outputs: none.
fn answer_add(
    server: Arc<Server>,
    req: state::Request,
)
{
    // A panic still answers, so the program that asked is not left
    // waiting.
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| add_from_request(&server, &req.body)))
        .unwrap_or_else(|_| Err("dovata failed while adding the model; its log says why".into()));
    state::answer(&server.dir, &req.id, r);
}

/// Purpose: This function reads the model an add request names and adds it.
///
/// Inputs:
/// - `server`: the process's state.
/// - `body`: the request's body, a [`Spec`] in JSON.
///
/// Outputs: `Ok(())` once the model is loading, or the message saying why it cannot be
/// added.
fn add_from_request(
    server: &Arc<Server>,
    body: &[u8],
) -> Result<(), String>
{
    match serde_json::from_slice::<Spec>(body) {
        Ok(spec) => add(server, spec).map_err(|e| e.to_string()),
        Err(e) => Err(format!("the request is not a model dovata can add: {e}")),
    }
}

/// Purpose: This function locks the model table, even after a thread panicked while
/// holding it.
///
/// Inputs:
/// - `server`: the process's state.
///
/// Outputs: the locked table.
fn table(
    server: &Server,
) -> MutexGuard<'_, Table>
{
    server.table.lock().unwrap_or_else(|e| e.into_inner())
}

/// Purpose: This function takes every model out of the process as it stops, and removes
/// the names of their shared memory. Programs that mapped them keep their mappings.
///
/// Inputs:
/// - `server`: the process's state.
///
/// Outputs: none.
fn shut_down(
    server: &Server,
)
{
    {
        let mut t = table(server);
        t.stopping = true;
        for m in std::mem::take(&mut t.models).into_values() {
            m.held.unlink();
        }
    }
    // An add still planning may make shared memory before it sees the process stopping;
    // it removes the names once it does. Exiting first would leave them until the machine
    // restarts.
    let start = Instant::now();
    while !table(server).adding.is_empty() && start.elapsed() < ADDS_WAIT {
        std::thread::sleep(Duration::from_millis(20));
    }
}

/// Purpose: This struct holds a name being added; dropping it frees the name.
struct Adding<'a> {
    /// The process's state.
    server: &'a Server,
    /// The name.
    name: String,
}

impl Drop for Adding<'_> {
    /// Purpose: This function frees the name.
    ///
    /// Inputs: none.
    ///
    /// Outputs: none.
    fn drop(&mut self)
    {
        table(self.server).adding.remove(&self.name);
    }
}

/// Purpose: This function adds a model: it plans it for this machine, sets up its
/// memory, checks it fits beside the models already held, writes its record, and starts
/// loading it on a thread of its own.
///
/// Inputs:
/// - `server`: the process's state.
/// - `spec`: the model.
///
/// Outputs: `Ok(())` once the model is loading, or a [`HostError`] saying why it cannot
/// be added.
fn add(
    server: &Arc<Server>,
    spec: Spec,
) -> Result<(), HostError>
{
    check_name(&spec.name)?;
    let _adding = {
        let mut t = table(server);
        if t.stopping {
            return Err(HostError::Refused("dovata is stopping".into()));
        }
        if t.models.contains_key(&spec.name) || t.adding.contains(&spec.name) {
            return Err(HostError::Refused(format!(
                "dovata already holds a model named {}; remove it first, or add this one with another --name",
                spec.name
            )));
        }
        t.adding.insert(spec.name.clone());
        Adding { server, name: spec.name.clone() }
    };
    // Planning and setting up memory happen outside the lock, so other requests are
    // answered meanwhile. Setting up only reserves memory; loading is what fills it, and
    // it starts once the model is known to fit.
    let (plan, info) = plan(server, &spec)?;
    let held = Held::set_up(server, &spec.name, &spec.parts, &plan)?;
    let total = held.bytes();
    let model = Arc::new(Hosted {
        name: spec.name.clone(),
        plan,
        info,
        held,
        loaded: AtomicU64::new(0),
        total,
        ready: AtomicBool::new(false),
        cancelled: AtomicBool::new(false),
        added: state::now(),
    });
    {
        let mut t = table(server);
        let refused = if t.stopping {
            Some(HostError::Refused("dovata is stopping".into()))
        } else {
            // Only models on the same kind of memory share a budget: a model in VRAM
            // takes nothing from host memory, and the other way around. A retired
            // model's VRAM is in use until its programs exit.
            let same = |m: &Hosted| std::mem::discriminant(&m.plan.target) == std::mem::discriminant(&model.plan.target);
            let in_use = t.models.values().map(|m| &**m).chain(t.retired.iter().map(|r| &*r.model)).filter(|m| same(m)).map(|m| m.total).sum::<u64>();
            fits(in_use, total, &model.plan.target).err().map(HostError::Refused)
        };
        let written = match refused {
            Some(e) => Err(e),
            None => open_pools(server, &model).and_then(|()| write_files(&server.dir, &model)),
        };
        if let Err(e) = written {
            model.cancelled.store(true, Ordering::Release);
            model.held.unlink();
            clear_dir(&server.dir, &t, &model.name);
            return Err(e);
        }
        t.models.insert(spec.name.clone(), Arc::clone(&model));
    }
    eprintln!("dovata: adding {}, {} bytes, from {}", model.name, total, spec.parts[0].display());
    let server = Arc::clone(server);
    std::thread::spawn(move || load_model(server, model));
    Ok(())
}

/// Purpose: This function opens the socket of each of a model's growing regions, and the one
/// its VRAM is handed over through, and starts a thread for each that answers the programs
/// asking there, until the model is removed.
///
/// Inputs:
/// - `server`: the process's state.
/// - `model`: the model, not yet in the table.
///
/// Outputs: `Ok(())`, or a [`HostError::Io`] for a socket that cannot be made.
fn open_pools(
    server: &Arc<Server>,
    model: &Arc<Hosted>,
) -> Result<(), HostError>
{
    for (i, pool) in model.held.pools().enumerate() {
        let _ = std::fs::remove_file(pool.socket());
        let listener = UnixListener::bind(pool.socket())
            .map_err(|e| HostError::Io(format!("{}, where programs ask for memory: {e}; a shorter DOVATA_RUN_DIR may be needed", pool.socket().display())))?;
        let (server, model) = (Arc::clone(server), Arc::clone(model));
        std::thread::spawn(move || answer_programs(&server, &model, i, &listener));
    }
    if model.held.hands_over_vram() {
        let socket = &model.held.vram_socket;
        let _ = std::fs::remove_file(socket);
        let listener = UnixListener::bind(socket)
            .map_err(|e| HostError::Io(format!("{}, where programs are handed VRAM: {e}; a shorter DOVATA_RUN_DIR may be needed", socket.display())))?;
        let model = Arc::clone(model);
        std::thread::spawn(move || hand_over_vram(&model, &listener));
    }
    if let Some(record) = &model.held.record {
        let socket = record.socket();
        let _ = std::fs::remove_file(socket);
        let listener = UnixListener::bind(socket)
            .map_err(|e| HostError::Io(format!("{}, where programs ask for conversations: {e}; a shorter DOVATA_RUN_DIR may be needed", socket.display())))?;
        let model = Arc::clone(model);
        std::thread::spawn(move || serve_record(&model, &listener));
    }
    Ok(())
}

/// Purpose: This function answers the programs that ask a model's record for more
/// conversations, until the model is removed.
///
/// Inputs:
/// - `model`: the model.
/// - `listener`: the record's socket.
///
/// Outputs: none.
fn serve_record(
    model: &Hosted,
    listener: &UnixListener,
)
{
    if let Some(record) = &model.held.record {
        record.serve(listener, &model.cancelled, &model.name);
    }
}

/// A request for VRAM: the region's id, then two words of 0, each an `i64` in the machine's
/// order. The answer is three words too, the second the region's bytes, with the region as
/// a file descriptor; or all 0 and no descriptor for a region that is not VRAM, or a model
/// still loading.
const VRAM_MESSAGE: usize = 24;

/// How long a program may take to send its next request.
const VRAM_PATIENCE: Duration = Duration::from_secs(2);

/// Purpose: This function hands a model's VRAM regions to the programs that ask, one after
/// another, until the model is removed.
///
/// Inputs:
/// - `model`: the model.
/// - `listener`: its socket.
///
/// Outputs: none.
fn hand_over_vram(
    model: &Hosted,
    listener: &UnixListener,
)
{
    for program in listener.incoming() {
        if model.cancelled.load(Ordering::Acquire) {
            return;
        }
        let Ok(mut program) = program else { continue };
        if let Err(e) = answer_vram(model, &mut program) {
            // It went away, or sent something else; the next one is not its concern.
            eprintln!("dovata: a program asking for the VRAM of {}: {e}", model.name);
        }
    }
}

/// Purpose: This function answers one program's requests for VRAM regions, until it closes
/// the socket.
///
/// Inputs:
/// - `model`: the model.
/// - `program`: the program's connection.
///
/// Outputs: `Ok(())` once the program closes it, or the system's or driver's error.
fn answer_vram(
    model: &Hosted,
    program: &mut UnixStream,
) -> io::Result<()>
{
    program.set_read_timeout(Some(VRAM_PATIENCE))?;
    let mut ask = [0u8; VRAM_MESSAGE];
    loop {
        match program.read_exact(&mut ask) {
            Ok(()) => {}
            Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => return Ok(()),
            Err(e) => return Err(e),
        }
        let mut id = [0u8; 8];
        id.copy_from_slice(&ask[..8]);
        let mem = match model.ready.load(Ordering::Acquire) {
            true => vram_region(&model.held, i64::from_ne_bytes(id)),
            false => None,
        };
        let fd = mem.map(Vram::export).transpose().map_err(io::Error::other)?;
        let mut reply = [0u8; VRAM_MESSAGE];
        reply[8..16].copy_from_slice(&mem.map_or(0, Vram::len).to_ne_bytes());
        memory::send_with_fd(program.as_fd(), &reply, fd.as_ref().map(AsFd::as_fd))?;
    }
}

/// Purpose: This function finds a VRAM region of a model by its id.
///
/// Inputs:
/// - `held`: the model's memory.
/// - `id`: the region's id, as a program sent it.
///
/// Outputs: the region's memory, or `None` for an id that names no VRAM region.
fn vram_region(
    held: &Held,
    id: i64,
) -> Option<&Vram>
{
    let alloc = held.allocs.get(usize::try_from(id).ok()?)?;
    match alloc {
        Some(Alloc::Vram { mem, .. }) => Some(mem),
        _ => None,
    }
}

/// Purpose: This function answers the programs that ask one growing region for memory, one
/// after another, until the model is removed.
///
/// Inputs:
/// - `server`: the process's state.
/// - `model`: the model.
/// - `which`: the region's place among the model's that grow.
/// - `listener`: its socket.
///
/// Outputs: none.
fn answer_programs(
    server: &Server,
    model: &Arc<Hosted>,
    which: usize,
    listener: &UnixListener,
)
{
    let Some(pool) = model.held.pools().nth(which) else { return };
    for program in listener.incoming() {
        if model.cancelled.load(Ordering::Acquire) {
            return;
        }
        let Ok(mut program) = program else { continue };
        match pool.answer(&model.plan, &mut program) {
            Ok(true) => rewrite_record(server, model),
            Ok(false) => {}
            // It went away, or sent something else; the next one is not its concern.
            Err(e) => eprintln!("dovata: a program asking for memory for {}: {e}", model.name),
        }
    }
}

/// Purpose: This function loads an added model, on a thread of its own, and removes it
/// if it cannot be loaded.
///
/// Inputs:
/// - `server`: the process's state.
/// - `model`: the model.
///
/// Outputs: none.
fn load_model(
    server: Arc<Server>,
    model: Arc<Hosted>,
)
{
    let mut last = Instant::now();
    let loaded = model.held.load(&model.plan, &model.cancelled, |n| note_progress(&server, &model, &mut last, n));
    match loaded {
        Ok(()) => {
            model.ready.store(true, Ordering::Release);
            rewrite_record(&server, &model);
            eprintln!("dovata: {} is ready", model.name);
        }
        Err(_) if model.cancelled.load(Ordering::Acquire) => {
            eprintln!("dovata: stopped loading {}, which was removed", model.name);
        }
        // No program can have mapped a model still loading, so it goes at once.
        Err(e) => {
            eprintln!("dovata: {} cannot be loaded, so it is removed: {e}", model.name);
            let mut t = table(&server);
            if t.models.get(&model.name).is_some_and(|m| Arc::ptr_eq(m, &model)) {
                take_out(&server.dir, &mut t, &model.name);
            }
        }
    }
}

/// Purpose: This function counts bytes loaded, and rewrites the model's record now and
/// then so programs see the progress.
///
/// Inputs:
/// - `server`: the process's state.
/// - `model`: the model.
/// - `last`: when the record was last rewritten.
/// - `n`: the bytes just loaded.
///
/// Outputs: none.
fn note_progress(
    server: &Server,
    model: &Arc<Hosted>,
    last: &mut Instant,
    n: u64,
)
{
    model.loaded.fetch_add(n, Ordering::Relaxed);
    if last.elapsed() >= PROGRESS_EVERY {
        *last = Instant::now();
        rewrite_record(server, model);
    }
}

/// Purpose: This function removes a model: its record goes, and the names of its shared
/// memory, so no program can map it again. Programs that mapped it keep their mappings.
///
/// Inputs:
/// - `server`: the process's state.
/// - `name`: the model's name.
///
/// Outputs: `Ok(())`, or [`HostError::Refused`] naming the models the process holds.
fn remove(
    server: &Server,
    name: &str,
) -> Result<(), HostError>
{
    let mut t = table(server);
    if !t.models.contains_key(name) {
        drop(t);
        return Err(state::not_held(&server.dir, name));
    }
    take_out(&server.dir, &mut t, name);
    eprintln!("dovata: removed {name}");
    Ok(())
}

/// Purpose: This function takes a model out of the table: the names of its shared memory
/// and its record go, so no program can map it again. A model in VRAM is kept, retired,
/// with its clients directory, until every lease that held it has gone, since freeing
/// VRAM another process has open is undefined.
///
/// Inputs:
/// - `dir`: the run directory.
/// - `t`: the locked table.
/// - `name`: the model's name.
///
/// Outputs: none.
fn take_out(
    dir: &Path,
    t: &mut Table,
    name: &str,
)
{
    let Some(m) = t.models.remove(name) else { return };
    m.cancelled.store(true, Ordering::Release);
    m.held.unlink();
    if !m.held.has_vram() {
        clear_dir(dir, t, name);
        return;
    }
    // The record goes before the leases are read. A program writes its lease and then
    // reads the record again, so either its lease is read here or it finds the record
    // gone and opens nothing.
    let _ = std::fs::remove_file(state::record_path(dir, name));
    let _ = std::fs::remove_file(state::plan_path(dir, name));
    let leases: Vec<LeaseFile> = client::leases(&state::clients_dir(dir, name)).into_iter().filter(LeaseFile::holds).collect();
    if !leases.is_empty() {
        eprintln!("dovata: keeping the VRAM of {name} until the programs that hold it let go");
    }
    t.retired.push(Retired { model: m, leases });
}

/// Purpose: This function frees the VRAM of every retired model no lease holds any more,
/// and removes its directory unless a model of the same name is held again.
///
/// Inputs:
/// - `server`: the process's state.
///
/// Outputs: none.
fn reap(
    server: &Server,
)
{
    let mut t = table(server);
    let Table { models, retired, .. } = &mut *t;
    let mut freed = Vec::new();
    retired.retain(|r| still_leased(r, &mut freed));
    for name in freed {
        if !models.contains_key(&name) && !retired.iter().any(|r| r.model.name == name) {
            let _ = std::fs::remove_dir_all(state::model_dir(&server.dir, &name));
        }
    }
}

/// How long a program may stay stopped while it holds a model's turn, by default, before
/// dovata ends it. `DOVATA_STOPPED_LIMIT` sets it in seconds, and 0 lets it stay.
const STOPPED_LIMIT: Duration = Duration::from_secs(30);

/// Purpose: This function ends the programs that have stayed stopped too long while they
/// held a model's turn, in the middle of a step: every other program on the model waits
/// for them. A program puts off a stop it can handle until its step ends, so these were
/// stopped with `SIGSTOP`, by a debugger or with their control group. The step's next
/// program repairs what one ended there left.
///
/// Inputs:
/// - `server`: the process's state.
///
/// Outputs: none.
fn end_stopped(
    server: &Server,
)
{
    let limit = match std::env::var("DOVATA_STOPPED_LIMIT").ok().and_then(|v| v.parse::<u64>().ok()) {
        Some(0) => return,
        Some(secs) => Duration::from_secs(secs),
        None => STOPPED_LIMIT,
    };
    let names: Vec<String> = table(server).models.keys().cloned().collect();
    let mut since = server.stopped.lock().unwrap_or_else(|e| e.into_inner());
    let mut still = HashMap::new();
    for name in names {
        for pid in turn_holders(&state::model_dir(&server.dir, &name)) {
            if !memory::stopped(pid) {
                continue;
            }
            let first = since.get(&pid).copied().unwrap_or_else(Instant::now);
            still.insert(pid, first);
            if first.elapsed() < limit {
                continue;
            }
            match memory::end_now(pid) {
                Ok(()) => eprintln!("dovata: ended pid {pid}, which stayed stopped for {} s while it held {name}'s turn, and every other program on {name} waited", limit.as_secs()),
                Err(e) => eprintln!("dovata: pid {pid} has stayed stopped while it holds {name}'s turn, and cannot be ended: {e}"),
            }
        }
    }
    *since = still;
}

/// Purpose: This function gives the programs that hold the lock of a turn on any of a
/// model's instances, `instance-<i>.lock` in its directory.
///
/// Inputs:
/// - `dir`: the model's directory.
///
/// Outputs: their process ids.
fn turn_holders(
    dir: &Path,
) -> Vec<u32>
{
    let Ok(entries) = std::fs::read_dir(dir) else { return Vec::new() };
    let mut out = Vec::new();
    for e in entries.flatten() {
        let name = e.file_name();
        let name = name.to_string_lossy();
        if name.starts_with("instance-") && name.ends_with(".lock") {
            out.extend(memory::flock_holders(&e.path()));
        }
    }
    out
}

/// Purpose: This function ends the conversations of programs that are gone, and gives back
/// what the caches of models no program runs have grown by. Each model's turn lock is taken
/// without waiting: a model whose turn a program holds is passed over until the next round.
///
/// Inputs:
/// - `server`: the process's state.
///
/// Outputs: none.
fn shrink(
    server: &Server,
)
{
    let models: Vec<Arc<Hosted>> = table(server).models.values().map(Arc::clone).collect();
    for m in models {
        // The turn, which a program takes before it reads the record of the cache: one that
        // holds it is running, and one that starts meanwhile reads the record once it is
        // emptied below.
        let Some(_turn) = take_turn(&server.dir, &m.name) else { continue };
        // Programs that are gone end no conversation themselves.
        match m.held.record.as_ref().map(Record::end_gone) {
            Some(Ok(0)) | None => {}
            Some(Ok(n)) => eprintln!("dovata: {n} of {}'s conversations ended, as their programs are gone; their pages stay cached", m.name),
            Some(Err(e)) => eprintln!("dovata: the record of the KV cache of {} could not be read: {e}", m.name),
        }
        let clients = state::clients_dir(&server.dir, &m.name);
        let is_used = || client::leases(&clients).iter().any(LeaseFile::holds);
        let freed: u64 = m.held.pools().map(|p| p.shrink(&m.plan, is_used)).sum();
        if freed > 0 {
            // The pages the record lists past the pool's start are gone.
            if let Some(Err(e)) = m.held.record.as_ref().map(Record::reset) {
                eprintln!("dovata: the record of the KV cache of {} could not be emptied: {e}", m.name);
            }
            eprintln!("dovata: no program runs {} any more, so the {freed} bytes its cache grew by are free again", m.name);
            rewrite_record(server, &m);
        }
    }
}

/// Purpose: This function takes a model's turn, the lock programs take on `instance-0.lock`
/// in its directory for each step, without waiting.
///
/// Inputs:
/// - `dir`: the run directory.
/// - `name`: the model.
///
/// Outputs: the lock file, held until it is dropped, or `None` when a program has the turn.
fn take_turn(
    dir: &Path,
    name: &str,
) -> Option<File>
{
    let path = state::model_dir(dir, name).join("instance-0.lock");
    let file = std::fs::OpenOptions::new().read(true).write(true).create(true).truncate(false).mode(0o600).open(path).ok()?;
    file.try_lock().ok()?;
    Some(file)
}

/// Purpose: This function tells whether a program still holds a retired model's VRAM,
/// and notes the model when none does.
///
/// Inputs:
/// - `r`: the retired model.
/// - `freed`: the names of the models freed; this one is added when no lease holds it.
///
/// Outputs: `true` while a lease holds it.
fn still_leased(
    r: &Retired,
    freed: &mut Vec<String>,
) -> bool
{
    let held = r.leases.iter().any(LeaseFile::holds);
    if !held {
        eprintln!("dovata: no program holds the VRAM of {} any more, so it is freed", r.model.name);
        freed.push(r.model.name.clone());
    }
    held
}

/// Purpose: This function lists the running programs that hold VRAM of the process's
/// models, held or retired.
///
/// Inputs:
/// - `server`: the process's state.
///
/// Outputs: as for [`holders_in`].
fn holders(
    server: &Server,
) -> String
{
    holders_in(&server.dir, &table(server))
}

/// Purpose: This function lists the running programs that hold VRAM of the models in a
/// table, held or retired.
///
/// Inputs:
/// - `dir`: the run directory.
/// - `t`: the locked table.
///
/// Outputs: each model and its programs' process ids, such as `qwen3-8b by pid 4211`,
/// joined with semicolons; empty when no program holds any.
fn holders_in(
    dir: &Path,
    t: &Table,
) -> String
{
    let mut out = Vec::new();
    let mut list = |name: &str, leases: &[LeaseFile]| out.extend(holders_of(name, leases));
    for m in t.models.values().filter(|m| m.held.has_vram()) {
        list(&m.name, &client::leases(&state::clients_dir(dir, &m.name)));
    }
    for r in &t.retired {
        list(&format!("{}, removed", r.model.name), &r.leases);
    }
    out.join("; ")
}

/// Purpose: This function lists the running programs that hold one model's VRAM.
///
/// Inputs:
/// - `name`: the model, as the list names it.
/// - `leases`: its leases.
///
/// Outputs: text such as `qwen3-8b by pid 4211`, or `None` when no program holds it.
fn holders_of(
    name: &str,
    leases: &[LeaseFile],
) -> Option<String>
{
    let mut pids: Vec<u32> = leases.iter().filter(|l| l.holds()).map(|l| l.pid).collect();
    pids.sort_unstable();
    pids.dedup();
    if pids.is_empty() {
        return None;
    }
    let pids: Vec<String> = pids.iter().map(u32::to_string).collect();
    Some(format!("{name} by pid {}", pids.join(", ")))
}

/// Purpose: This function decides a stop request: it is refused while a running program
/// holds VRAM. The records of models in VRAM go before the leases are read, as in
/// [`take_out`], so a program that writes its lease after the reading finds its record
/// gone and opens nothing; on a refusal they are written back.
///
/// Inputs:
/// - `server`: the process's state.
///
/// Outputs: `Ok(())` with the table marked stopping, or the programs that hold VRAM, as
/// [`holders_in`] lists them.
fn try_stop(
    server: &Server,
) -> Result<(), String>
{
    let mut t = table(server);
    let vram: Vec<Arc<Hosted>> = t.models.values().filter(|m| m.held.has_vram()).cloned().collect();
    for m in &vram {
        let _ = std::fs::remove_file(state::record_path(&server.dir, &m.name));
    }
    let held = holders_in(&server.dir, &t);
    if held.is_empty() {
        t.stopping = true;
        return Ok(());
    }
    for m in &vram {
        if let Err(e) = state::write_json(&state::record_path(&server.dir, &m.name), &record(&server.dir, m)) {
            eprintln!("dovata: {e}");
        }
    }
    Err(held)
}

/// Purpose: This function removes a model's directory, or only its record and plan when
/// a retired model of the same name still keeps its leases there.
///
/// Inputs:
/// - `dir`: the run directory.
/// - `t`: the locked table.
/// - `name`: the model's name.
///
/// Outputs: none.
fn clear_dir(
    dir: &Path,
    t: &Table,
    name: &str,
)
{
    if t.retired.iter().any(|r| r.model.name == name) {
        let _ = std::fs::remove_file(state::record_path(dir, name));
        let _ = std::fs::remove_file(state::plan_path(dir, name));
    } else {
        let _ = std::fs::remove_dir_all(state::model_dir(dir, name));
    }
}

/// Purpose: This function writes a model's directory: its plan, its record and the
/// directory programs that map it register in.
///
/// Inputs:
/// - `dir`: the run directory.
/// - `m`: the model.
///
/// Outputs: `Ok(())`, or a [`HostError::Io`].
fn write_files(
    dir: &Path,
    m: &Hosted,
) -> Result<(), HostError>
{
    let clients = state::clients_dir(dir, &m.name);
    std::fs::DirBuilder::new().recursive(true).mode(0o700).create(&clients).map_err(|e| HostError::Io(format!("{}: {e}", clients.display())))?;
    state::write_json(&state::plan_path(dir, &m.name), &m.plan)?;
    state::write_json(&state::record_path(dir, &m.name), &record(dir, m))
}

/// Purpose: This function rewrites a model's record with its state now, unless the model
/// has been removed or the process is stopping.
///
/// Inputs:
/// - `server`: the process's state.
/// - `m`: the model.
///
/// Outputs: none.
fn rewrite_record(
    server: &Server,
    m: &Arc<Hosted>,
)
{
    let t = table(server);
    if !t.stopping && t.models.get(&m.name).is_some_and(|held| Arc::ptr_eq(held, m)) {
        if let Err(e) = state::write_json(&state::record_path(&server.dir, &m.name), &record(&server.dir, m)) {
            eprintln!("dovata: {e}");
        }
    }
}

/// Purpose: This function builds a model's record: where every region of its memory is,
/// and how far loading has got.
///
/// Inputs:
/// - `dir`: the run directory.
/// - `m`: the model.
///
/// Outputs: the [`HeldModel`].
fn record(
    dir: &Path,
    m: &Hosted,
) -> HeldModel
{
    let state = if m.ready.load(Ordering::Acquire) {
        State::Ready
    } else {
        State::Loading { loaded_bytes: m.loaded.load(Ordering::Relaxed), total_bytes: m.total }
    };
    let regions = m.plan.regions.iter().map(|r| held_region(dir, m, r)).collect();
    HeldModel {
        format: record_format(&m.held),
        name: m.name.clone(),
        added_unix: m.added,
        state,
        model: m.info.clone(),
        target: m.plan.target,
        table_hash: m.plan.table_hash.clone(),
        files: m.held.parts.iter().map(|p| p.record.clone()).collect(),
        regions,
        tokenizer: m.plan.tokenizer.as_ref().map(|t| TokenizerUse { kind: t.kind.clone(), tokens: t.tokens, stop: t.stop.clone(), sha256: t.sha256.clone() }),
        record: m.held.record.as_ref().map(|r| HeldRecord { object: r.name().to_owned(), socket: r.socket().to_path_buf(), swap: r.swap().map(Path::to_path_buf) }),
    }
}

/// Purpose: This function gives the oldest format of record that can say how a model's
/// memory is opened.
///
/// Inputs:
/// - `held`: the model's memory.
///
/// Outputs: [`FORMAT_SOCKETS`], [`FORMAT_PIECES`] or [`FORMAT`].
fn record_format(
    held: &Held,
) -> u32
{
    if held.hands_over_vram() {
        return FORMAT_SOCKETS;
    }
    match held.pools().next() {
        Some(_) => FORMAT_PIECES,
        None => FORMAT,
    }
}

/// Purpose: This function builds the record of one region of a model's memory.
///
/// Inputs:
/// - `dir`: the run directory.
/// - `m`: the model.
/// - `r`: the region, as the plan lays it out.
///
/// Outputs: the [`HeldRegion`].
fn held_region(
    dir: &Path,
    m: &Hosted,
    r: &crate::memplan::Region,
) -> HeldRegion
{
    let (open, offset, writable) = match (r.backing, m.held.allocs.get(usize::from(r.id))) {
        (Backing::File { part, file_start }, _) => (Open::File { part: usize::from(part) }, file_start, false),
        (Backing::Alloc, Some(Some(Alloc::Pool(p)))) => (Open::Pieces { device: p.device().to_owned(), socket: p.socket().to_path_buf(), taken: p.taken(), object: p.object() }, 0, true),
        // VRAM that holds weights is read-only to programs, as weights in RAM are.
        (Backing::Alloc, Some(Some(Alloc::Vram { device, .. }))) => {
            let open = Open::Vram { device: device.clone(), socket: m.held.vram_socket.clone() };
            (open, 0, !holds(&m.plan, r.id).contains(&Holds::Weights))
        }
        // Weights in host memory, which only an NVIDIA GPU's plans have, are
        // read-only to programs like weights in a file.
        (Backing::Alloc, _) => {
            let name = state::shared_name(dir, &m.name, &m.plan.table_hash, r.id);
            (Open::Shared { name }, 0, !holds(&m.plan, r.id).contains(&Holds::Weights))
        }
    };
    let reserved = match &m.held.allocs[usize::from(r.id)] {
        Some(Alloc::Shared { grows, .. }) => !grows,
        Some(Alloc::Vram { .. } | Alloc::Pool(_)) => true,
        None => false,
    };
    HeldRegion { id: r.id, kind: r.kind, holds: holds(&m.plan, r.id), open, offset, bytes: r.bytes, align: r.align, writable, reserved }
}

/// Purpose: This function plans a model for this machine.
///
/// Inputs:
/// - `spec`: the model and how to plan it.
///
/// Outputs: the plan and the model's description, or a [`HostError`].
fn plan(
    server: &Server,
    spec: &Spec,
) -> Result<(Plan, ModelInfo), HostError>
{
    let first = spec.parts.first().ok_or_else(|| HostError::Model("the model has no files".into()))?;
    let bad = |e: &dyn std::fmt::Display| HostError::Model(format!("{}: {e}", first.display()));
    let model = GgufModel::from_parts(&spec.parts).map_err(|e| bad(&e))?;
    let caller = match &spec.layout {
        Some(path) => {
            let text = std::fs::read_to_string(path).map_err(|e| HostError::Model(format!("{}: {e}", path.display())))?;
            Some(Layout::from_toml(&text).map_err(|e| HostError::Model(format!("{}: {e}", path.display())))?)
        }
        None => None,
    };
    let layout = layout::for_model(&model, caller).map_err(|e| bad(&e))?;
    let tok = |e: &dyn std::fmt::Display| HostError::Model(format!("{}: {e}", spec.tokenizer.display()));
    let definition = std::fs::read_to_string(&spec.tokenizer).map_err(|e| tok(&e))?;
    let tokenizer = crate::tokenize::describe(&model, definition).map_err(|e| tok(&e))?;
    let machine = crate::machine::current().map_err(|e| HostError::Model(format!("cannot read this machine: {e}")))?;
    let mut target = machine.target(spec.cpu);
    // On an NVIDIA GPU the plan fills VRAM and puts the KV cache that does not fit in host
    // memory, so it is made for the VRAM free now, less room for the program's own use,
    // rather than all of it: a plan for all of it would be refused when set up.
    if let Target::Cuda { vram_bytes, ram_bytes } = &mut target {
        if spec.vram_only {
            *ram_bytes = 0;
        }
        if let Some(cap) = spec.vram {
            *vram_bytes = (*vram_bytes).min(cap);
        }
        // Room for each instance's program: its CUDA context, kernels and buffers.
        if let Ok((free, _)) = server.gpu().and_then(|g| g.memory()) {
            *vram_bytes = (*vram_bytes).min(free.saturating_sub(PROGRAM_VRAM * u64::from(spec.instances.max(1))));
        }
    }
    let experts = experts_of(spec.offload_experts, spec.expert_order.as_deref()).map_err(HostError::Model)?;
    let placement = crate::memplan::Placement { experts, instances: spec.instances.max(1), kv: spec.kv };
    let plan = crate::memplan::plan_to_fit_with(&model, &layout, &spec.step, &target, Some(&tokenizer), &placement).map_err(|e| bad(&e))?;
    let meta = model.meta();
    let info = ModelInfo {
        name: meta.name().map(str::to_owned),
        architecture: model.architecture().to_owned(),
        file_type: meta.file_type().and_then(Ftype::from_file_type).map(|f| f.to_string()),
    };
    Ok((plan, info))
}

/// Purpose: This function reads how to place a MoE model's experts: the share of each
/// layer's to offload, and the model's `expert_order` asset when given.
///
/// Outputs: `None` when nothing is offloaded, the placement, or a message saying what is
/// wrong.
pub(crate) fn experts_of(
    offload: f64,
    order: Option<&std::path::Path>,
) -> Result<Option<crate::memplan::Experts>, String>
{
    if offload <= 0.0 {
        return Ok(None);
    }
    #[cfg(feature = "moe")]
    {
        crate::moe::placement(order, offload).map(Some)
    }
    #[cfg(not(feature = "moe"))]
    {
        let _ = order;
        Err("offloading experts needs dovata built with the `moe` feature".into())
    }
}

/// Purpose: This function takes the run directory for this process: its lock, then the
/// files a killed process left behind, removing the names of that process's shared
/// memory.
///
/// Inputs:
/// - `dir`: the run directory, made if missing, readable by this user only.
///
/// Outputs: the claim that holds the lock and removes the process's files when dropped,
/// or [`HostError::AlreadyRunning`] when another dovata process holds the lock.
fn claim(
    dir: &Path,
) -> Result<Claim, HostError>
{
    let io = |e: io::Error, what: &Path| HostError::Io(format!("{}: {e}", what.display()));
    std::fs::DirBuilder::new().recursive(true).mode(0o700).create(dir).map_err(|e| io(e, dir))?;
    let lock_path = state::lock_path(dir);
    let mut lock = std::fs::OpenOptions::new().create(true).truncate(false).read(true).write(true).open(&lock_path).map_err(|e| io(e, &lock_path))?;
    // A program checking whether dovata runs holds a shared lock for a moment, so a lock
    // that is held is tried again for a little while before another process is said to
    // hold it. Its named holder proves nothing: the file may name a process that is gone
    // and whose id is now another program's, or name no process yet.
    let mut tries = 0;
    loop {
        match lock.try_lock() {
            Ok(()) => break,
            Err(std::fs::TryLockError::WouldBlock) if tries < 10 => {
                tries += 1;
                std::thread::sleep(Duration::from_millis(20));
            }
            Err(std::fs::TryLockError::WouldBlock) => {
                let pid = std::fs::read_to_string(&lock_path).ok().and_then(|t| t.trim().parse().ok()).unwrap_or(0);
                return Err(HostError::AlreadyRunning(pid));
            }
            Err(std::fs::TryLockError::Error(e)) => return Err(io(e, &lock_path)),
        }
    }
    // A killed process's record would say it still runs until this one writes its own.
    let _ = std::fs::remove_file(state::process_path(dir));
    // The lock file names its holder, so a refused start can say which process runs.
    {
        use std::io::{Seek, Write};
        let _ = lock.set_len(0).and_then(|()| lock.rewind()).and_then(|_| write!(lock, "{}", std::process::id())).and_then(|()| lock.flush());
    }
    // A process that was killed left its records, and the names of its shared memory,
    // which would otherwise stay until the machine restarts. Only the names are read, so
    // a record of another version still gives them.
    for name in state::shared_names_in(dir) {
        memory::unlink_shared(&name);
    }
    let claim = Claim { dir: dir.to_path_buf(), _lock: lock };
    let _ = std::fs::remove_dir_all(state::models_dir(dir));
    let _ = std::fs::remove_dir_all(state::requests_dir(dir));
    let _ = std::fs::remove_dir_all(state::pools_dir(dir));
    for d in [state::models_dir(dir), state::requests_dir(dir), state::pools_dir(dir)] {
        std::fs::DirBuilder::new().recursive(true).mode(0o700).create(&d).map_err(|e| io(e, &d))?;
    }
    Ok(claim)
}

impl Held {
    /// Purpose: This function sets up a plan's memory: it maps each part file once,
    /// read-only, makes a named shared memory object for each region in host or unified
    /// memory, and allocates each VRAM region on the GPU with an IPC handle for it.
    ///
    /// Inputs:
    /// - `server`: the process's state: the run directory, which the shared memory's
    ///   names come from, and the GPU.
    /// - `name`: the model's name.
    /// - `paths`: the part files, part 1 first.
    /// - `plan`: the plan.
    ///
    /// Outputs: the [`Held`] memory, or a [`HostError`] for a file that cannot be mapped,
    /// VRAM that does not fit, or a region dovata cannot hold.
    fn set_up(
        server: &Server,
        name: &str,
        paths: &[PathBuf],
        plan: &Plan,
    ) -> Result<Held, HostError>
    {
        let dir = server.dir.as_path();
        if paths.len() != plan.model.parts.len() {
            return Err(HostError::Model(format!("the plan has {} part files, and the model {}", plan.model.parts.len(), paths.len())));
        }
        let mut parts = Vec::new();
        for path in paths {
            let io = |e: io::Error| HostError::Io(format!("{}: {e}", path.display()));
            let file = File::open(path).map_err(io)?;
            let meta = file.metadata().map_err(io)?;
            let bytes = meta.len();
            let len = usize::try_from(bytes).map_err(|_| HostError::Io(format!("{}: {bytes} bytes do not fit in memory", path.display())))?;
            let map = Map::new(file.as_fd(), 0, len, false).map_err(io)?;
            let record = HeldFile { path: path.clone(), bytes, modified_sec: meta.mtime(), modified_nsec: meta.mtime_nsec() };
            parts.push(Part { file, map, record });
        }
        let gpu = vram_gpu(server, plan)?;
        ram_room(plan)?;
        let page = memory::page_size() as u64;
        let maps_files = plan.regions.iter().any(|r| r.kind == RegionKind::Mmap);
        let vram_socket = state::vram_socket(dir, name, &plan.table_hash);
        let mut held = Held { parts, allocs: Vec::new(), maps_files, vram_socket, record: None };
        for r in &plan.regions {
            let bad = |m: String| HostError::Model(format!("region {}: {m}", r.id));
            let alloc = match (r.backing, r.kind) {
                (Backing::File { part, file_start }, RegionKind::Mmap) => {
                    let p = held.parts.get(usize::from(part)).ok_or_else(|| bad(format!("it maps part {}, and the model has {}", part + 1, held.parts.len())))?;
                    if file_start.checked_add(r.bytes).is_none_or(|end| end > p.record.bytes) {
                        return Err(bad(format!("its window runs past the end of {}", p.record.path.display())));
                    }
                    None
                }
                (Backing::Alloc, RegionKind::Vram | RegionKind::Host) if r.start.is_some() => {
                    let Some(gpu) = &gpu else { return Err(bad("it grows, and no GPU was opened".into())) };
                    let object = state::shared_name(dir, name, &plan.table_hash, r.id);
                    let socket = state::pools_dir(dir).join(object.trim_start_matches("/dovata."));
                    let pool = Pool::new(gpu, plan, r, socket, &object).map_err(|e| HostError::Io(format!("memory for region {} of {}: {e}", r.id, gpu.name)))?;
                    Some(Alloc::Pool(pool))
                }
                (Backing::Alloc, RegionKind::Host | RegionKind::Unified) => {
                    if r.align > page {
                        return Err(bad(format!("it needs alignment {}, more than the {page}-byte pages shared memory starts on", r.align)));
                    }
                    // A region of a huge page or more is a whole number of them, so the
                    // last gets one too where Linux gives shared memory huge pages.
                    let unit = if r.bytes >= super::huge::HUGE as u64 { super::huge::HUGE as u64 } else { page };
                    let len = r.bytes.max(1).div_ceil(unit) * unit;
                    let name = state::shared_name(dir, name, &plan.table_hash, r.id);
                    let io = |e: io::Error| HostError::Io(format!("shared memory {name} of {len} bytes for region {}: {e}", r.id));
                    // A failure removes the names made so far, this one included.
                    let what = holds(plan, r.id);
                    let is_cache = !what.is_empty() && what.iter().all(|h| matches!(h, Holds::KvCache | Holds::State));
                    let grows = is_cache && !matches!(plan.target, Target::Cuda { .. });
                    let made = memory::create_shared(&name, len);
                    let fd = match made {
                        Ok(fd) => fd,
                        Err(e) => {
                            held.unlink();
                            return Err(io(e));
                        }
                    };
                    match Map::new(fd.as_fd(), 0, len as usize, true) {
                        Ok(map) => {
                            super::huge::advise(map.as_ptr().as_ptr(), len as usize);
                            let lock = match gpu.as_ref().map(|g| g.lock(&map)).transpose() {
                                Ok(lock) => lock,
                                Err(e) => {
                                    memory::unlink_shared(&name);
                                    held.unlink();
                                    return Err(HostError::Io(format!("locking {len} bytes of RAM for region {} in place: {e}", r.id)));
                                }
                            };
                            Some(Alloc::Shared { name, _fd: fd, _lock: lock, map, grows })
                        }
                        Err(e) => {
                            memory::unlink_shared(&name);
                            held.unlink();
                            return Err(io(e));
                        }
                    }
                }
                (Backing::Alloc, RegionKind::Vram) => {
                    // `vram_gpu` opened the GPU, since the plan has VRAM. A failure frees
                    // the VRAM allocated so far when `held` is dropped; no program has a
                    // handle to it yet.
                    let Some(gpu) = &gpu else { return Err(bad("it is VRAM, and no GPU was opened".into())) };
                    let cuda = |e: String| HostError::Io(format!("VRAM of {} bytes for region {} on {}: {e}", r.bytes, r.id, gpu.name));
                    let mem = gpu.alloc(r.bytes).map_err(cuda)?;
                    if !mem.device_ptr().is_multiple_of(r.align.max(1)) {
                        return Err(bad(format!("the driver placed it at {:#x}, which is not aligned to {}", mem.device_ptr(), r.align)));
                    }
                    Some(Alloc::Vram { mem, device: gpu.pci_bus_id.clone() })
                }
                (backing, kind) => {
                    held.unlink();
                    return Err(bad(format!("{kind:?} memory backed by {backing:?} is not a region dovata knows")));
                }
            };
            held.allocs.push(alloc);
        }
        if let Some(layout) = plan.record {
            let (object, socket) = state::record_names(dir, name, &plan.table_hash);
            let swap = state::model_dir(dir, name).join("kv-swap");
            match Record::new(&object, socket, layout, &swap) {
                Ok(record) => held.record = Some(record),
                Err(e) => {
                    held.unlink();
                    return Err(HostError::Io(format!("shared memory {object} for the record of the KV cache: {e}")));
                }
            }
        }
        Ok(held)
    }

    /// Purpose: This function gives the bytes the model counts against the machine:
    /// every part file it maps, and every allocation but the KV cache in shared memory,
    /// which counts only as a conversation fills it.
    ///
    /// Inputs: none.
    ///
    /// Outputs: the total in bytes.
    fn bytes(&self) -> u64
    {
        let files = if self.maps_files { self.parts.iter().map(|p| p.record.bytes).sum::<u64>() } else { 0 };
        let record = self.record.as_ref().map_or(0, Record::taken);
        files + record + self.allocs.iter().flatten().filter(|a| !matches!(a, Alloc::Shared { grows: true, .. })).map(Alloc::len).sum::<u64>()
    }

    /// Purpose: This function gives the model's regions that grow.
    fn pools(&self) -> impl Iterator<Item = &Pool>
    {
        self.allocs.iter().flatten().filter_map(|a| match a {
            Alloc::Pool(pool) => Some(pool),
            Alloc::Shared { .. } | Alloc::Vram { .. } => None,
        })
    }

    /// Purpose: This function says whether any of the model's memory is VRAM.
    ///
    /// Inputs: none.
    ///
    /// Outputs: `true` when a region is VRAM.
    fn has_vram(&self) -> bool
    {
        self.allocs.iter().flatten().any(|a| matches!(a, Alloc::Vram { .. } | Alloc::Pool(_)))
    }

    /// Purpose: This function says whether the model has VRAM regions that do not grow,
    /// which programs are handed through [`Held::vram_socket`].
    ///
    /// Inputs: none.
    ///
    /// Outputs: `true` when one is.
    fn hands_over_vram(&self) -> bool
    {
        self.allocs.iter().flatten().any(|a| matches!(a, Alloc::Vram { .. }))
    }

    /// Purpose: This function removes the names of the model's shared memory, so no
    /// program can open it again. The process and programs that mapped it keep it.
    ///
    /// Inputs: none.
    ///
    /// Outputs: none.
    fn unlink(&self)
    {
        if self.hands_over_vram() {
            // Wakes the thread that hands VRAM over, which then ends.
            let _ = UnixStream::connect(&self.vram_socket);
            let _ = std::fs::remove_file(&self.vram_socket);
        }
        if let Some(record) = &self.record {
            record.unlink();
        }
        for a in self.allocs.iter().flatten() {
            match a {
                Alloc::Shared { name, .. } => memory::unlink_shared(name),
                Alloc::Vram { .. } => {}
                Alloc::Pool(pool) => {
                    // Wakes the thread that answers programs, which then ends.
                    let _ = UnixStream::connect(pool.socket());
                    let _ = std::fs::remove_file(pool.socket());
                    if let Some(name) = pool.object() {
                        memory::unlink_shared(&name);
                    }
                }
            }
        }
    }

    /// Purpose: This function brings the whole model into memory: every page of every
    /// part file it maps and of every shared memory region, with the weights the plan
    /// puts in shared memory read in from the part files, and every VRAM region zeroed
    /// with the weights the plan puts in it copied in from the part files.
    ///
    /// Inputs:
    /// - `plan`: the plan, which says where each weight goes.
    /// - `cancelled`: set when the model is taken out, which stops a copy into VRAM.
    /// - `progress`: called with the bytes done since its last call.
    ///
    /// Outputs: `Ok(())` once every byte is in place, or a message for a part file that
    /// cannot be read, a copy the GPU's driver refuses, or a model taken out.
    fn load(
        &self,
        plan: &Plan,
        cancelled: &AtomicBool,
        mut progress: impl FnMut(u64),
    ) -> Result<(), String>
    {
        if self.maps_files {
            for p in &self.parts {
                p.map.touch(&mut progress);
            }
        }
        // Each region's pieces of weight, by offset: a weight is one piece, and an expert
        // tensor split between VRAM and host memory one per expert.
        let pieces = plan.weight_pieces();
        let weights_in = |id: usize| region_pieces(&pieces, id);
        for (id, a) in self.allocs.iter().enumerate() {
            if let Some(Alloc::Shared { map, grows, .. }) = a {
                if *grows {
                    continue;
                }
                let weights = weights_in(id);
                if weights.is_empty() {
                    map.touch(&mut progress);
                } else {
                    let read = self.read_in(map, &weights, cancelled, &mut progress)?;
                    progress((map.len() as u64).saturating_sub(read));
                }
            }
        }
        let mut last = None;
        for (id, a) in self.allocs.iter().enumerate() {
            let Some(Alloc::Vram { mem, .. }) = a else { continue };
            // Zeroed first, so the KV cache starts empty and the gaps between weights
            // hold no stale bytes.
            mem.zero()?;
            let weights = weights_in(id);
            let copied = if weights.is_empty() { 0 } else { self.copy_in(mem, &weights, cancelled, &mut progress)? };
            if let Some(pool) = plan.experts.as_ref().filter(|p| plan.laid_out_by(id as u16) == p.region) {
                self.fill_experts(plan, pool, mem, cancelled)?;
            }
            progress(mem.len().saturating_sub(copied));
            last = Some(mem);
        }
        // A memset returns before the GPU has done it, so the model is ready only once
        // the GPU has finished; an error from the zeroing shows here too.
        if let Some(mem) = last {
            mem.synchronize()?;
        }
        Ok(())
    }

    /// Purpose: This function fills an expert pool's pages with each layer's most picked
    /// experts, from the tensors in shared memory, which are read in by now, and writes the
    /// tables that say what is in them. The programs that use the model find it full.
    ///
    /// Inputs:
    /// - `plan`: the plan.
    /// - `pool`: its expert pool.
    /// - `mem`: the region, an instance's own, zeroed.
    /// - `cancelled`: set when the model is taken out, which stops the copy.
    ///
    /// Outputs: `Ok(())`, or a message saying what failed.
    fn fill_experts(
        &self,
        plan: &Plan,
        pool: &ExpertPool,
        mem: &Vram,
        cancelled: &AtomicBool,
    ) -> Result<(), String>
    {
        for e in &plan.entries {
            let Some(x) = &e.experts else { continue };
            let Some(Some(Alloc::Shared { map, .. })) = self.allocs.get(usize::from(e.region)) else {
                return Err(format!("{} is not in shared memory", e.tensor));
            };
            let layer = &pool.layers[usize::from(x.row)];
            for (page, id) in x.order.iter().take(x.resident as usize).enumerate() {
                if cancelled.load(Ordering::Acquire) {
                    return Err("the model was removed while it loaded".into());
                }
                let from = e.offset + u64::from(*id) * x.stride;
                if from + x.stride > map.len() as u64 {
                    return Err(format!("{} runs past the end of its region", e.tensor));
                }
                // SAFETY: inside the mapping, checked above, which stays mapped while `self`
                // lives and which nothing writes once the weights are read in.
                let bytes = unsafe { std::slice::from_raw_parts(map.as_ptr().as_ptr().add(from as usize), x.stride as usize) };
                mem.write(layer.at + page as u64 * layer.page_bytes + x.page_at, bytes)?;
            }
            // A layer's tensors share one order, so each writes the same tables.
            mem.write(layer.tables, &layer.starting_tables(&x.order))?;
        }
        Ok(())
    }

    /// Purpose: This function reads weights from the part files into one shared memory
    /// region, which an NVIDIA GPU reads them from over PCIe. The object starts zeroed,
    /// so the gaps between weights need no writing.
    ///
    /// Inputs:
    /// - `map`: the region's mapping, read-write.
    /// - `weights`: the weights the plan puts in it, by offset.
    /// - `cancelled`: set when the model is taken out, which stops the reading.
    /// - `progress`: called with the bytes read since its last call.
    ///
    /// Outputs: the bytes read, or a message saying what failed.
    fn read_in(
        &self,
        map: &Map,
        weights: &[Piece<'_>],
        cancelled: &AtomicBool,
        progress: &mut impl FnMut(u64),
    ) -> Result<u64, String>
    {
        let mut read = 0u64;
        for e in weights {
            let (part, file_offset) = (e.part, e.file_offset);
            let p = self.parts.get(usize::from(part)).ok_or_else(|| format!("{} is in part {}, and the model has {}", e.tensor, part + 1, self.parts.len()))?;
            if let Some((layout, k)) = e.repack {
                if e.offset + e.bytes > map.len() as u64 {
                    return Err(format!("{} runs past the end of its region", e.tensor));
                }
                read += repacked(p, e, layout, k, cancelled, progress, |off, bytes| {
                    // SAFETY: inside the mapping, checked above, which is read-write and
                    // stays mapped while `self` lives, and only this thread writes it.
                    let to = unsafe { std::slice::from_raw_parts_mut(map.as_ptr().as_ptr().add((e.offset + off) as usize), bytes.len()) };
                    to.copy_from_slice(bytes);
                    Ok(())
                })?;
                continue;
            }
            let end = e.offset.checked_add(e.bytes).filter(|end| *end <= map.len() as u64).ok_or_else(|| format!("{} runs past the end of its region", e.tensor))?;
            let mut at = e.offset;
            while at < end {
                if cancelled.load(Ordering::Acquire) {
                    return Err("the model was removed while it loaded".into());
                }
                let n = (end - at).min(STAGE_BYTES as u64) as usize;
                // SAFETY: `at..at + n` lies inside the mapping, checked above, which is
                // read-write and stays mapped while `self` lives, and only this thread
                // writes it.
                let to = unsafe { std::slice::from_raw_parts_mut(map.as_ptr().as_ptr().add(at as usize), n) };
                p.file
                    .read_exact_at(to, file_offset + (at - e.offset))
                    .map_err(|err| format!("{}: reading {}: {err}", p.record.path.display(), e.tensor))?;
                progress(n as u64);
                read += n as u64;
                at += n as u64;
            }
        }
        Ok(read)
    }

    /// Purpose: This function copies weights from the part files into one VRAM
    /// allocation, through a page-locked buffer: neighboring weights are gathered into it
    /// at their planned offsets and cross to the GPU together.
    ///
    /// Inputs:
    /// - `mem`: the allocation.
    /// - `weights`: the weights the plan puts in it, by offset.
    /// - `cancelled`: set when the model is taken out, which stops the copy.
    /// - `progress`: called with the bytes copied since its last call.
    ///
    /// Outputs: the bytes copied, gaps between weights included, or a message saying
    /// what failed.
    fn copy_in(
        &self,
        mem: &Vram,
        weights: &[Piece<'_>],
        cancelled: &AtomicBool,
        progress: &mut impl FnMut(u64),
    ) -> Result<u64, String>
    {
        let mut stage = mem.pinned(STAGE_BYTES)?;
        // The buffer holds VRAM bytes `start..start + used`.
        let mut start = 0u64;
        let mut used = 0usize;
        let mut copied = 0u64;
        for e in weights {
            if cancelled.load(Ordering::Acquire) {
                return Err("the model was removed while it loaded".into());
            }
            let (part, file_offset) = (e.part, e.file_offset);
            let p = self.parts.get(usize::from(part)).ok_or_else(|| format!("{} is in part {}, and the model has {}", e.tensor, part + 1, self.parts.len()))?;
            if let Some((layout, k)) = e.repack {
                flush(mem, &mut stage, start, &mut used, &mut copied, progress)?;
                copied += repacked(p, e, layout, k, cancelled, progress, |off, bytes| {
                    stage.bytes()[..bytes.len()].copy_from_slice(bytes);
                    mem.write(e.offset + off, &stage.bytes()[..bytes.len()])
                })?;
                continue;
            }
            let read = |to: &mut [u8], at: u64| read_weight(p, e, to, at);
            let bytes = usize::try_from(e.bytes).map_err(|_| format!("{} is too large for this machine", e.tensor))?;
            if bytes > STAGE_BYTES {
                flush(mem, &mut stage, start, &mut used, &mut copied, progress)?;
                let mut k = 0;
                while k < bytes {
                    let n = (bytes - k).min(STAGE_BYTES);
                    read(&mut stage.bytes()[..n], file_offset + k as u64)?;
                    mem.write(e.offset + k as u64, &stage.bytes()[..n])?;
                    progress(n as u64);
                    copied += n as u64;
                    k += n;
                }
                continue;
            }
            let fits = e.offset >= start + used as u64 && e.offset + e.bytes - start <= STAGE_BYTES as u64;
            if used > 0 && !fits {
                flush(mem, &mut stage, start, &mut used, &mut copied, progress)?;
            }
            if used == 0 {
                start = e.offset;
            }
            let at = (e.offset - start) as usize;
            stage.bytes()[used..at].fill(0);
            read(&mut stage.bytes()[at..at + bytes], file_offset)?;
            used = at + bytes;
        }
        flush(mem, &mut stage, start, &mut used, &mut copied, progress)?;
        Ok(copied)
    }
}

/// Purpose: This function lists the pieces of weight in one region, by offset.
///
/// Inputs:
/// - `pieces`: every piece of weight in the plan.
/// - `id`: the region.
///
/// Outputs: the region's pieces, sorted by offset.
fn region_pieces<'a>(
    pieces: &[Piece<'a>],
    id: usize,
) -> Vec<Piece<'a>>
{
    let mut w: Vec<Piece<'a>> = pieces.iter().filter(|p| usize::from(p.region) == id).copied().collect();
    w.sort_by_key(|p| p.offset);
    w
}

/// Purpose: This function reads bytes of a weight from its part file.
///
/// Inputs:
/// - `p`: the part file.
/// - `e`: the piece of weight, for errors.
/// - `to`: where the bytes go; its length is how many to read.
/// - `at`: where they start in the file.
///
/// Outputs: `Ok(())`, or a message naming the file and the weight.
fn read_weight(
    p: &Part,
    e: &Piece<'_>,
    to: &mut [u8],
    at: u64,
) -> Result<(), String>
{
    p.file.read_exact_at(to, at).map_err(|err| format!("{}: reading {}: {err}", p.record.path.display(), e.tensor))
}

/// Purpose: This function checks that a CUDA plan's regions in host memory fit in the RAM
/// the machine has to give now. They are taken and locked when the model is added, so one
/// too large would push other programs out, or have the system end one.
///
/// Inputs:
/// - `plan`: the plan.
///
/// Outputs: `Ok(())`, or a [`HostError`] saying how much is missing.
pub(super) fn ram_room(plan: &Plan) -> Result<(), HostError>
{
    let need: u64 = plan.regions.iter().filter(|r| r.kind == RegionKind::Host).map(|r| plan.taken_at_add(r)).sum();
    if need == 0 || !matches!(plan.target, Target::Cuda { .. }) {
        return Ok(());
    }
    let Ok(usage) = crate::machine::usage(None) else { return Ok(()) };
    let free = usage.memory.available_bytes.saturating_sub(RAM_KEPT);
    if need > free {
        return Err(HostError::Refused(format!(
            "the model needs {need} bytes of RAM, and this machine has {free} to give; give it less to keep there with a shorter --ctx or less in --offload-experts, or close other programs"
        )));
    }
    Ok(())
}

/// Purpose: This function opens the GPU for a plan with VRAM regions and checks they fit
/// in the VRAM free on it now.
///
/// Inputs:
/// - `server`: the process's state.
/// - `plan`: the plan.
///
/// Outputs: the GPU, `None` for a plan with no VRAM, or a [`HostError`] when the GPU
/// cannot be opened or the regions do not fit.
fn vram_gpu(
    server: &Server,
    plan: &Plan,
) -> Result<Option<Arc<Gpu>>, HostError>
{
    let need: u64 = plan.regions.iter().filter(|r| r.kind == RegionKind::Vram).map(|r| plan.taken_at_add(r).max(1).div_ceil(cuda::ALLOC_GRAIN) * cuda::ALLOC_GRAIN).sum();
    if need == 0 {
        return Ok(None);
    }
    let gpu = server.gpu().map_err(|e| HostError::Unsupported(format!("the model's plan puts it in VRAM, and {e}")))?;
    let (free, total) = gpu.memory().map_err(|e| HostError::Io(format!("{}: {e}", gpu.name)))?;
    if need > free {
        return Err(HostError::Refused(format!(
            "the model needs {need} bytes of VRAM, and {} has {free} of its {total} free; remove a model with `dovata remove`, stop programs using the GPU, or add it with --cpu",
            gpu.name
        )));
    }
    Ok(Some(gpu))
}

/// Purpose: This function copies the weights gathered in the page-locked buffer to VRAM
/// and empties the buffer.
///
/// Inputs:
/// - `mem`: the VRAM allocation.
/// - `stage`: the buffer.
/// - `start`: where in the allocation the buffer's first byte goes.
/// - `used`: the bytes gathered, set to 0.
/// - `copied`: the bytes copied so far, added to.
/// - `progress`: called with the bytes copied.
///
/// Outputs: `Ok(())`, or the driver's error.
/// Purpose: This function reads a piece's rows from its file and repacks them into
/// `layout`, one of `crate::repack`'s, a batch of rows at a time, handing each batch to
/// `put` with where it goes in the piece.
///
/// Inputs:
/// - `p`: the part file.
/// - `e`: the piece: its bytes are `layout` rows of `k` values.
/// - `cancelled`, `progress`: as the loads take them.
/// - `put`: writes a batch at a byte offset into the piece.
///
/// Outputs: the bytes written, or a message saying what failed.
#[allow(clippy::too_many_arguments)]
fn repacked(
    p: &Part,
    e: &Piece<'_>,
    layout: u32,
    k: u64,
    cancelled: &AtomicBool,
    progress: &mut impl FnMut(u64),
    mut put: impl FnMut(u64, &[u8]) -> Result<(), String>,
) -> Result<u64, String>
{
    let (src_row, dst_row) = crate::repack::rows_of(layout, k).ok_or_else(|| format!("{} names layout {layout}, which dovata cannot repack", e.tensor))?;
    let rows = e.bytes / dst_row;
    let batch = ((STAGE_BYTES as u64) / dst_row).max(1);
    let mut src = vec![0u8; (batch * src_row) as usize];
    let mut dst = vec![0u8; (batch * dst_row) as usize];
    let mut r0 = 0u64;
    while r0 < rows {
        if cancelled.load(Ordering::Acquire) {
            return Err("the model was removed while it loaded".into());
        }
        let n = batch.min(rows - r0);
        let (s, d) = ((n * src_row) as usize, (n * dst_row) as usize);
        p.file
            .read_exact_at(&mut src[..s], e.file_offset + r0 * src_row)
            .map_err(|err| format!("{}: reading {}: {err}", p.record.path.display(), e.tensor))?;
        for r in 0..n as usize {
            let (sr, dr) = (src_row as usize, dst_row as usize);
            crate::repack::repack_row(layout, &src[r * sr..(r + 1) * sr], k as usize, &mut dst[r * dr..(r + 1) * dr]);
        }
        put(r0 * dst_row, &dst[..d])?;
        progress(d as u64);
        r0 += n;
    }
    Ok(rows * dst_row)
}

fn flush(
    mem: &Vram,
    stage: &mut cuda::Pinned,
    start: u64,
    used: &mut usize,
    copied: &mut u64,
    progress: &mut impl FnMut(u64),
) -> Result<(), String>
{
    if *used > 0 {
        mem.write(start, &stage.bytes()[..*used])?;
        progress(*used as u64);
        *copied += *used as u64;
        *used = 0;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[cfg(target_os = "linux")]
    fn the_program_that_holds_a_turn_is_found_and_not_one_that_holds_a_claim()
    {
        let dir = std::env::temp_dir().join(format!("dovata-turns-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let hold = |name: &str| std::process::Command::new("flock").arg("-o").arg(dir.join(name)).args(["sleep", "30"]).spawn().unwrap();
        let mut claim = hold("instance-0.claim");
        let mut turn = hold("instance-1.lock");
        let deadline = Instant::now() + Duration::from_secs(5);
        while turn_holders(&dir).is_empty() && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(turn_holders(&dir), vec![turn.id()]);
        for child in [&mut claim, &mut turn] {
            memory::end_now(child.id()).unwrap();
            child.wait().unwrap();
        }
        assert!(turn_holders(&dir).is_empty());
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
