# `dovata/src/host/`

## Purpose

host is the dovata process, one per user, which plans each model added to it for this machine, loads it into shared memory or VRAM, and writes a record in its run directory of where each region lives. A compiled Jade program, or the compiler building one, reads those records and maps the memory itself, so no message crosses to the process on an inference step; the process only takes add, remove and stop requests. The module is also the library side that starts the process, sends it requests and maps a model under a lease, and everything beyond reading records needs the `host` feature and Unix.

## Dependencies

- `libc`, behind `host`: `mmap`, named shared memory, `posix_fallocate`, `mincore`, `madvise`, file locks and signal handlers.
- NVIDIA's driver, `libcuda.so.1`: opened with `dlopen` the first time a model goes in VRAM, never linked, so the program runs on machines without it.
- `serde`, `serde_json` with `float_roundtrip`, and `sha2`: the run directory's JSON records, read back exactly, and the hash in each shared memory name.
- `load/`, `layout/`, `memplan/`, `target/` and `machine/`: open a model, bind its layout and plan it for this machine.
- `hf_hub/`: `Process::add` gets the model; `tokenize/`: finds the tokenizer, checks it against the vocabulary and builds it for `Process::tokenizer`.
- `moe/`: places offloaded MoE experts; `repack/`: repacks weights into the layouts the kernels read as they are copied in.
- `gguf/`: the tests' fixture model.
- Environment: `DOVATA_RUN_DIR` picks the run directory, `~/.dovata/run` by default; `DOVATA_PROGRAM` names the `dovata` program `start` runs.

## Files

- `mod.rs`: the half built everywhere: `Process` and the calls that only read files (`models`, `model`, `plan`, `clients_dir`), `Spec`, `StartOptions`, `AddOptions`, `Status`, `HeldModel` and the types in it, `HostError`, `FORMAT`, the run directory and the budget check. With `host` off, the calls that start, signal or map return `HostError::NotBuilt`.
- `state.rs`: the run directory's files, built everywhere: their paths, writing them whole by rename, reading them, `connect`, which finds the running process by its lock on `dovata.lock`, the shared memory names, and leaving, taking and answering requests.
- `server.rs`: `serve`, the process: the lock and the cleanup a killed process left, the table of models, planning and loading each model's memory, the records, the requests, handing each model's VRAM to programs as file descriptors over a socket of its own, ending a program that stays stopped while it holds a model's turn, and freeing a removed model's VRAM once no lease holds it. On an NVIDIA GPU it takes all of a model's RAM when it is added, after checking the machine has it, and locks it in place.
- `client.rs`: `start`, which runs `dovata host` in its own process group, and a `Process`'s add, remove, kill, status, map and tokenizer calls.
- `signal.rs`: the handlers, SIGUSR1 to take requests and SIGTERM and SIGINT to stop, each writing a byte to a pipe the process waits on; and `notify`, which sends SIGUSR1.
- `memory.rs`: every unsafe memory call: mappings unmapped on drop, reading pages in, `mincore`, named shared memory made, opened and removed, a message with a file descriptor sent and received over a Unix socket, whether a process is alive, stopped or frozen and when it started, which process holds a `flock` lock, and `SIGKILL`.
- `record.rs`: a model's shared record of its KV cache: the shared memory object `add` makes as the plan's `KvRecord` lays it out, with memory for 128 conversations, the socket programs ask through, for more conversations, 128 at a time, or for a setting on one, which it makes with the model's turn lock held, and the model's swap file, `kv-swap` in its directory, as long as its pages and with no disk taken until a page goes there. Each second, with the model's turn lock, it ends the conversations of programs that are gone, and empties the record when the pools shrink.
- `pool.rs`: a region of VRAM or RAM that grows: it takes pieces of memory and hands them to the programs that ask on its socket, VRAM as file descriptors, within the memory it leaves free, and gives them back when no program holds the model.
- `cuda.rs`: every unsafe CUDA call: the driver opened at run time, the primary context, VRAM allocated, zeroed, written and exported as a file descriptor, page-locked buffers, and another process's VRAM mapped from one, read-only unless the region is writable.
- `huge.rs`: huge pages for dovata's RAM on Linux: reading the transparent huge page settings, turning them on, and the `tmpfiles.d` entry `dovata setup huge-pages` writes.
- `fixture.rs`: a tiny llama GGUF with f32 weights and a matching `tokenizer.json`, for both test files.
- `tests.rs`: runs the process on a thread of the test and checks every request and record against the model file and the plan.
- `process_test.rs`: the `host-process` integration test, against the real `dovata` program from code and from the command line; on an NVIDIA machine it also holds the model in VRAM, maps it through the socket dovata hands VRAM over, and checks the weights cannot be written.

## Build and test

```sh
cargo test -p dovata
cargo test -p dovata --lib --no-default-features   # the half built without host
cargo test -p dovata --test host-process           # starts the real program, adds a model, maps it, stops it
```

## Who uses it

- `compiler/src/infer/plan.rs`: the Jade compiler, with dovata's default features off, calls `connect`, `models`, `model`, `plan` and `clients_dir` to read the model a prompt runs, and the program it builds opens the memory by the names in the record.
- `cli/host.rs`: `dovata start`, `add`, `remove`, `status`, `check`, `kill` and the hidden `dovata host`.
- `cli/machine.rs`: adds the process and its models to `dovata machine usage` and `watch`.
- `cli/install.rs`: `dovata setup huge-pages` uses `huge`.
