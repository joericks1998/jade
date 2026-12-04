//! What the end-to-end CLI tests share: a sandbox per test, and a way to run the
//! real `jade` binary inside it.
//!
//! Everything `jade` keeps on the machine hangs off `HOME`: the check cache
//! (`~/.jade/cache`, `cache::cache_root`), the std library's compiled instances
//! (`~/.jade/lib`, `codegen::default_lib_cache`) and the rest of `~/.jade`
//! (`rustpkg::jade_home`). `jade run` and `jade test` build into the system temp
//! directory, which is `TMPDIR`. So a sandbox sets both, and the binary never
//! sees the user's own.

#![allow(dead_code)]

use std::ffi::OsStr;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

pub const BIN: &str = env!("CARGO_BIN_EXE_jade");

/// A directory of its own for one test: `home/`, `tmp/` and `work/`, the last
/// being the working directory every command runs in. Removed on drop.
pub struct Sandbox {
    root: PathBuf,
}

static NEXT: AtomicUsize = AtomicUsize::new(0);

impl Sandbox {
    pub fn new(tag: &str) -> Self {
        let n = NEXT.fetch_add(1, Ordering::Relaxed);
        let root = Path::new(env!("CARGO_TARGET_TMPDIR"))
            .join(format!("jade-cli-{}-{tag}-{n}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        for d in ["home", "tmp", "work"] {
            std::fs::create_dir_all(root.join(d)).expect("create sandbox");
        }
        Sandbox { root }
    }

    pub fn home(&self) -> PathBuf {
        self.root.join("home")
    }

    pub fn work(&self) -> PathBuf {
        self.root.join("work")
    }

    /// `rel` under the working directory.
    pub fn path(&self, rel: &str) -> PathBuf {
        self.work().join(rel)
    }

    /// Write `contents` to `rel` under the working directory, making its parents.
    pub fn write(&self, rel: &str, contents: impl AsRef<[u8]>) -> PathBuf {
        let p = self.path(rel);
        if let Some(parent) = p.parent() {
            std::fs::create_dir_all(parent).expect("create parent");
        }
        std::fs::write(&p, contents).expect("write fixture");
        p
    }

    pub fn read(&self, rel: &str) -> String {
        std::fs::read_to_string(self.path(rel)).expect("read file")
    }

    /// A `jade` command in the working directory, with this sandbox's `HOME`
    /// and `TMPDIR`.
    pub fn cmd<I, S>(&self, args: I) -> Command
    where
        I: IntoIterator<Item = S>,
        S: AsRef<OsStr>,
    {
        self.cmd_in(&self.work(), args)
    }

    pub fn cmd_in<I, S>(&self, dir: &Path, args: I) -> Command
    where
        I: IntoIterator<Item = S>,
        S: AsRef<OsStr>,
    {
        let mut c = Command::new(BIN);
        c.args(args)
            .current_dir(dir)
            .env("HOME", self.home())
            .env("TMPDIR", self.root.join("tmp"))
            // A script in jade.toml that runs `jade` should get this one, not
            // whatever is installed.
            .env("PATH", test_path())
            .env_remove("RUST_BACKTRACE")
            .env_remove("RUST_LOG")
            .stdin(Stdio::null());
        c
    }

    /// Run `jade args...` in the working directory.
    pub fn jade<I, S>(&self, args: I) -> Run
    where
        I: IntoIterator<Item = S>,
        S: AsRef<OsStr>,
    {
        Run::of(self.cmd(args))
    }

    pub fn jade_in<I, S>(&self, dir: &Path, args: I) -> Run
    where
        I: IntoIterator<Item = S>,
        S: AsRef<OsStr>,
    {
        Run::of(self.cmd_in(dir, args))
    }
}

impl Drop for Sandbox {
    fn drop(&mut self) {
        // A test may have left a directory unreadable; give it back first.
        #[cfg(unix)]
        restore_permissions(&self.root);
        let _ = std::fs::remove_dir_all(&self.root);
    }
}

#[cfg(unix)]
fn restore_permissions(dir: &Path) {
    use std::os::unix::fs::PermissionsExt;
    let Ok(entries) = std::fs::read_dir(dir) else { return };
    for e in entries.flatten() {
        let p = e.path();
        if std::fs::symlink_metadata(&p).is_ok_and(|m| m.is_dir()) {
            let _ = std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o755));
            restore_permissions(&p);
        }
    }
}

/// `PATH` with the directory of the binary under test first.
pub fn test_path() -> std::ffi::OsString {
    let bin_dir = Path::new(BIN).parent().expect("bin dir").to_path_buf();
    let mut dirs = vec![bin_dir];
    if let Some(p) = std::env::var_os("PATH") {
        dirs.extend(std::env::split_paths(&p));
    }
    std::env::join_paths(dirs).expect("join PATH")
}

/// Make `p` unreadable, and say whether that took: a test running as root can
/// read it anyway, and then has nothing to check.
#[cfg(unix)]
pub fn make_unreadable(p: &Path) -> bool {
    use std::os::unix::fs::PermissionsExt;
    std::fs::set_permissions(p, std::fs::Permissions::from_mode(0o000)).expect("chmod");
    if p.is_dir() { std::fs::read_dir(p).is_err() } else { std::fs::read(p).is_err() }
}

/// One finished command: its exit code and its two streams as text.
pub struct Run {
    pub code: Option<i32>,
    pub stdout: String,
    pub stderr: String,
}

impl Run {
    pub fn of(mut c: Command) -> Run {
        Run::from_output(c.output().expect("spawn jade"))
    }

    pub fn from_output(o: Output) -> Run {
        Run {
            code: o.status.code(),
            stdout: String::from_utf8_lossy(&o.stdout).into_owned(),
            stderr: String::from_utf8_lossy(&o.stderr).into_owned(),
        }
    }

    fn show(&self) -> String {
        format!("exit: {:?}\n--- stdout\n{}--- stderr\n{}", self.code, self.stdout, self.stderr)
    }

    /// Assert the exit code, and that nothing panicked on the way there.
    #[track_caller]
    pub fn code(&self, want: i32) -> &Self {
        assert!(!panicked(&self.stderr), "jade panicked\n{}", self.show());
        assert_eq!(self.code, Some(want), "unexpected exit code\n{}", self.show());
        self
    }

    #[track_caller]
    pub fn ok(&self) -> &Self {
        self.code(0)
    }

    #[track_caller]
    pub fn stdout_has(&self, needle: &str) -> &Self {
        assert!(self.stdout.contains(needle), "stdout lacks {needle:?}\n{}", self.show());
        self
    }

    #[track_caller]
    pub fn stderr_has(&self, needle: &str) -> &Self {
        assert!(self.stderr.contains(needle), "stderr lacks {needle:?}\n{}", self.show());
        self
    }

    #[track_caller]
    pub fn stdout_is(&self, want: &str) -> &Self {
        assert_eq!(self.stdout, want, "stdout differs\n{}", self.show());
        self
    }
}

/// Whether `stderr` shows a Rust panic, the thing no argument may cause.
pub fn panicked(stderr: &str) -> bool {
    stderr.contains("panicked at") || stderr.contains("RUST_BACKTRACE")
}

/// Purpose: This function reads a pipe to its end.
///
/// Inputs:
/// - `r`: the pipe.
///
/// Outputs: the bytes read before the end or an error.
fn read_all(r: &mut impl std::io::Read) -> Vec<u8> {
    let mut b = Vec::new();
    let _ = r.read_to_end(&mut b);
    b
}

/// Run `c` to completion or until `limit`, killing it then. `None` on a timeout.
pub fn output_within(c: &mut Command, limit: Duration) -> Option<Output> {
    let mut child = c.stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().expect("spawn jade");
    // Drain both pipes on threads, so a chatty child cannot fill one and stall.
    let mut out = child.stdout.take().expect("stdout");
    let mut err = child.stderr.take().expect("stderr");
    let t_out = std::thread::spawn(move || read_all(&mut out));
    let t_err = std::thread::spawn(move || read_all(&mut err));
    let start = Instant::now();
    let status = loop {
        if let Some(s) = child.try_wait().expect("wait") {
            break Some(s);
        }
        if start.elapsed() > limit {
            let _ = child.kill();
            let _ = child.wait();
            break None;
        }
        std::thread::sleep(Duration::from_millis(5));
    };
    let stdout = t_out.join().unwrap_or_default();
    let stderr = t_err.join().unwrap_or_default();
    status.map(|status| Output { status, stdout, stderr })
}
