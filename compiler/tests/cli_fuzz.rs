//! Argument fuzzing for the `jade` binary: generated command lines, run as real
//! processes, none of which may panic.
//!
//! Each case is drawn from a seeded generator, so a failure names a seed and an
//! argv that reproduce it. The argv mixes the real subcommands and flags with
//! values meant to break them: empty and very long strings, flags where values
//! go, numbers past u64, bytes that are not UTF-8, and paths to a missing file,
//! a directory, an unreadable file and a file that is not UTF-8. Every case
//! runs in a fresh copy of those fixtures, in a sandbox whose `HOME` and
//! `TMPDIR` are its own (see `common`).
//!
//! What it asserts: no Rust panic on stderr, no death by signal, and an exit
//! code of 0, 1 or 2 (clap's usage errors). It runs the commands for real, so
//! the generator never produces one that reaches the network or the machine
//! outside the sandbox: no `upgrade`, `reinstall` or `uninstall`, no `pkg add`
//! source that downloads, and no absolute path a command could write to or
//! walk (`jade fmt /` would reformat the disk).
//!
//! `JADE_FUZZ_CASES` sets how many cases run (default 3000: a few seconds on a
//! 16-thread machine), `JADE_FUZZ_SEED` the seed (default fixed), and
//! `JADE_FUZZ_SECS` a time budget after which no new case starts (default 25),
//! so a slow CI runner does fewer cases rather than a slow test. Case `i` is
//! the same argv for a given seed whatever the budget cuts off, so a reported
//! failure reproduces with its seed.

mod common;

use common::Sandbox;
use std::ffi::OsString;
use std::path::Path;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

/// SplitMix64: small, seedable, and the same on every platform.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }

    fn pick<'a, T>(&mut self, xs: &'a [T]) -> &'a T {
        &xs[self.below(xs.len())]
    }

    fn chance(&mut self, percent: u64) -> bool {
        self.next() % 100 < percent
    }
}

/// Command words, with the flags each takes. Upgrade, reinstall and uninstall
/// are left out on purpose: they would run.
const COMMANDS: &[(&[&str], &[&str])] = &[
    (&["run"], &["--"]),
    (&["check"], &[]),
    (&["build"], &["-o", "--output", "-e", "--emit", "--lib"]),
    (&["new"], &["--template"]),
    (&["init"], &["--template"]),
    (&["test"], &["-v", "--verbose"]),
    (&["fmt"], &["--check"]),
    (&["env"], &["--json"]),
    (&["cache"], &[]),
    (&["cache", "info"], &[]),
    (&["cache", "clean"], &["--older-than", "--dry-run"]),
    (&["pkg"], &[]),
    // `pkg add` without --git, --url, --rust or --version, which download.
    // --tag, --rev and --branch need --git, so clap refuses them first.
    (&["pkg", "add"], &["--path", "--tag", "--rev", "--branch", "--package"]),
    (&["pkg", "remove"], &[]),
    (&["pkg", "install"], &["--locked"]),
    (&["pkg", "update"], &[]),
    (&["pkg", "list"], &[]),
    (&["help"], &[]),
    (&[], &[]),
];

/// Values that name something in the fixture directory, or nothing.
const PATHS: &[&str] = &[
    "ok.jde",
    "main.jde",
    "broken.jde",
    "latin1.jde",
    "empty.jde",
    "locked.jde",
    "missing.jde",
    "adir",
    "dir.jde",
    "lockeddir",
    "test_ok.jde",
    "sub",
    "sub/",
    "./ok.jde",
    "../",
    ".",
    "..",
    "notes.txt",
    "ok",
    "out/bin",
];

/// Values that are not paths.
const WORDS: &[&str] = &[
    "",
    " ",
    "-",
    "--",
    "-x",
    "--nope",
    "--help",
    "-h",
    "0",
    "1",
    "-1",
    "999999999999999",
    "18446744073709551615",
    "18446744073709551616",
    "ir",
    "mir",
    "asm",
    "kernels",
    "basic",
    "llm",
    "greet",
    "build",
    "a=b",
    "日本語.jde",
    "😀",
    "\t\n",
    "%s%n",
    "$(echo hi)",
    // Replaced by a very long string; a `const` cannot hold one.
    "<long>",
];

fn value(rng: &mut Rng) -> OsString {
    match rng.below(10) {
        0..=4 => OsString::from(*rng.pick(PATHS)),
        5..=7 => {
            let w = *rng.pick(WORDS);
            if w == "<long>" {
                // Long, but under any platform's single-argument limit.
                let unit = *rng.pick(&["a", "a/", "é", "./", "x.jde"]);
                OsString::from(unit.repeat(1 + rng.below(20_000)))
            } else {
                OsString::from(w)
            }
        }
        8 => garbage(rng),
        _ => non_utf8(rng),
    }
}

/// Random printable-ish text, never starting with `/` (see the module note).
fn garbage(rng: &mut Rng) -> OsString {
    let len = rng.below(24);
    let s: String = (0..len)
        .map(|_| {
            let c = *rng.pick(&[
                'a', 'z', '0', '.', '-', '_', '=', ' ', '/', '\\', '\'', '"', '*', '?', '~', 'é',
                '\u{202e}', '\u{0}',
            ]);
            if c == '\u{0}' { 'n' } else { c }
        })
        .collect();
    OsString::from(s.trim_start_matches('/').to_string())
}

#[cfg(unix)]
fn non_utf8(rng: &mut Rng) -> OsString {
    use std::os::unix::ffi::OsStringExt;
    let mut b = b"ok".to_vec();
    b.push(*rng.pick(&[0xff, 0xfe, 0xc3, 0x80]));
    if rng.chance(50) {
        b.extend_from_slice(b".jde");
    }
    OsString::from_vec(b)
}

#[cfg(not(unix))]
fn non_utf8(rng: &mut Rng) -> OsString {
    garbage(rng)
}

/// Values of the kind `flag` takes, edge cases included.
fn typed_values(flag: &str) -> &'static [&'static str] {
    match flag {
        "--older-than" => {
            &["0", "1", "36500", "213503982334601", "999999999999999", "18446744073709551615"]
        }
        "-e" | "--emit" => &["ir", "mir", "asm", "kernels", "IR", "obj"],
        "--template" => &["basic", "llm", "Basic", ""],
        "-o" | "--output" | "--path" => PATHS,
        _ => &[],
    }
}

/// One generated argv.
fn argv(rng: &mut Rng) -> Vec<OsString> {
    let mut args: Vec<OsString> = Vec::new();
    // Sometimes pure noise, with no real command at all.
    if rng.chance(10) {
        for _ in 0..rng.below(4) {
            args.push(value(rng));
        }
        return safe(args);
    }
    let (words, flags) = *rng.pick(COMMANDS);
    args.extend(words.iter().map(OsString::from));
    // Mostly well-formed past the command word, so that the case reaches the
    // command rather than stopping at clap: a stray positional or a value after
    // a switch is a usage error, and is generated only now and then.
    const NO_POSITIONAL: &[&str] = &["init", "env", "cache", "info", "clean", "install", "list"];
    const SWITCHES: &[&str] =
        &["--lib", "-v", "--verbose", "--check", "--json", "--dry-run", "--locked"];
    let positional_ok = !words.last().is_some_and(|w| NO_POSITIONAL.contains(w));
    for _ in 0..rng.below(5) {
        match rng.below(4) {
            0 | 1 if !flags.is_empty() => {
                let flag = *rng.pick(flags);
                args.push(OsString::from(flag));
                if rng.chance(if SWITCHES.contains(&flag) { 10 } else { 85 }) {
                    // Half the time a value of the kind the flag expects, so
                    // the command gets past clap and does something with it.
                    let typed = typed_values(flag);
                    if !typed.is_empty() && rng.chance(50) {
                        args.push(OsString::from(*rng.pick(typed)));
                    } else {
                        args.push(value(rng));
                    }
                }
            }
            _ if positional_ok || rng.chance(10) => args.push(value(rng)),
            _ => {}
        }
    }
    safe(args)
}

/// Make sure no case can run a command that leaves the sandbox. The first
/// argument decides the command, and garbage could in principle spell one.
/// And no path may climb more than one level above the case's directory, which
/// is still the sandbox, or be absolute: `jade fmt` writes to what it walks.
fn safe(mut args: Vec<OsString>) -> Vec<OsString> {
    const FORBIDDEN: &[&str] = &["upgrade", "reinstall", "uninstall"];
    if let Some(first) = args.first()
        && FORBIDDEN.iter().any(|f| first == *f)
    {
        args[0] = OsString::from("env");
    }
    for a in &mut args {
        if escapes(Path::new(a)) {
            *a = OsString::from("ok.jde");
        }
    }
    args
}

fn escapes(p: &Path) -> bool {
    use std::path::Component;
    let mut depth = 0i64;
    for c in p.components() {
        match c {
            Component::RootDir | Component::Prefix(_) => return true,
            Component::ParentDir => depth -= 1,
            Component::Normal(_) => depth += 1,
            Component::CurDir => {}
        }
        if depth < -1 {
            return true;
        }
    }
    false
}

/// The files each case starts with.
fn fixtures(dir: &Path, rng: &mut Rng) {
    let w = |rel: &str, body: &[u8]| {
        let p = dir.join(rel);
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        std::fs::write(p, body).unwrap();
    };
    w("ok.jde", b"print(\"ok\")\n");
    w("main.jde", b"print(\"main\")\n");
    w("broken.jde", b"let = = (\n");
    w("latin1.jde", b"print(\"\xe9\")\n");
    w("empty.jde", b"");
    w("test_ok.jde", b"print(1)\n");
    w("sub/inner.jde", b"fn f() {\nreturn 1\n}\n");
    w("notes.txt", b"not jade\n");
    w("locked.jde", b"print(1)\n");
    w("lockeddir/x.jde", b"print(1)\n");
    std::fs::create_dir_all(dir.join("adir")).unwrap();
    std::fs::create_dir_all(dir.join("dir.jde")).unwrap();
    std::fs::create_dir_all(dir.join("out")).unwrap();
    match rng.below(4) {
        0 => w(
            "jade.toml",
            b"[project]\nname = \"fz\"\n\n[scripts]\ngreet = \"echo hi\"\nbuild = \"true\"\n",
        ),
        1 => w("jade.toml", b"garbage [[[\n"),
        _ => {}
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let none = std::fs::Permissions::from_mode(0o000);
        std::fs::set_permissions(dir.join("locked.jde"), none.clone()).unwrap();
        std::fs::set_permissions(dir.join("lockeddir"), none).unwrap();
    }
}

#[cfg(unix)]
fn unlock(dir: &Path) {
    use std::os::unix::fs::PermissionsExt;
    let _ = std::fs::set_permissions(dir.join("lockeddir"), std::fs::Permissions::from_mode(0o755));
}

#[cfg(not(unix))]
fn unlock(_: &Path) {}

#[test]
fn generated_argv_never_panics() {
    let cases: usize =
        std::env::var("JADE_FUZZ_CASES").ok().and_then(|v| v.parse().ok()).unwrap_or(3000);
    let budget = Duration::from_secs(
        std::env::var("JADE_FUZZ_SECS").ok().and_then(|v| v.parse().ok()).unwrap_or(25),
    );
    let seed: u64 =
        std::env::var("JADE_FUZZ_SEED").ok().and_then(|v| v.parse().ok()).unwrap_or(0x6a61_6465);
    let workers = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(16);

    let next = AtomicUsize::new(0);
    let done = AtomicUsize::new(0);
    let failures: Mutex<Vec<String>> = Mutex::new(Vec::new());
    let start = Instant::now();

    std::thread::scope(|s| {
        for w in 0..workers {
            let next = &next;
            let done = &done;
            let failures = &failures;
            s.spawn(move || {
                // One sandbox per worker, so the std library's cache under
                // HOME is built once and reused; each case gets a fresh
                // working directory inside it.
                let sb = Sandbox::new(&format!("fuzz{w}"));
                // One check-cache entry, so `cache clean` has an entry to age
                // rather than an empty cache that skips the arithmetic.
                sb.write("seed.jde", "print(1)\n");
                sb.jade(["check", "seed.jde"]).ok();
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    if i >= cases
                        || start.elapsed() > budget
                        || failures.lock().unwrap().len() >= 10
                    {
                        break;
                    }
                    let mut rng = Rng(seed ^ (i as u64).wrapping_mul(0x2545_F491_4F6C_DD1D));
                    let args = argv(&mut rng);
                    let dir = sb.work().join(format!("case{i}"));
                    std::fs::create_dir_all(&dir).unwrap();
                    fixtures(&dir, &mut rng);

                    let mut c = sb.cmd_in(&dir, &args);
                    let out = common::output_within(&mut c, Duration::from_secs(60));
                    let verdict = match &out {
                        None => Some("did not finish within 60s".to_string()),
                        Some(o) => {
                            let stderr = String::from_utf8_lossy(&o.stderr);
                            match o.status.code() {
                                _ if common::panicked(&stderr) => Some("panicked".to_string()),
                                None => Some(format!("killed: {}", o.status)),
                                Some(0..=2) => None,
                                Some(n) => Some(format!("exit code {n}")),
                            }
                        }
                    };
                    if let Some(why) = verdict {
                        let stderr = out
                            .as_ref()
                            .map(|o| String::from_utf8_lossy(&o.stderr).into_owned())
                            .unwrap_or_default();
                        let shown: Vec<String> = args
                            .iter()
                            .map(|a| {
                                let s = format!("{a:?}");
                                if s.chars().count() > 80 {
                                    format!("{}…\"", s.chars().take(80).collect::<String>())
                                } else {
                                    s
                                }
                            })
                            .collect();
                        failures.lock().unwrap().push(format!(
                            "case {i} (JADE_FUZZ_SEED={seed}): {why}\n  argv: jade {}\n  stderr: {}",
                            shown.join(" "),
                            stderr.trim().lines().take(6).collect::<Vec<_>>().join("\n          ")
                        ));
                    }
                    done.fetch_add(1, Ordering::Relaxed);
                    unlock(&dir);
                    let _ = std::fs::remove_dir_all(&dir);
                }
            });
        }
    });

    let failures = failures.into_inner().unwrap();
    eprintln!(
        "cli_fuzz: {} cases on {workers} threads in {:.1}s",
        done.load(Ordering::Relaxed),
        start.elapsed().as_secs_f64()
    );
    assert!(failures.is_empty(), "{} failing argv:\n\n{}", failures.len(), failures.join("\n\n"));
}
