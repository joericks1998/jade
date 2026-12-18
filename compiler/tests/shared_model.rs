//! Programs that share one instance of a model take turns on its KV cache
//! (`codegen/infer/instance.rs`), on the scripted model with `share=`, which gives
//! it the lock dovata's models have. A token is a byte.

mod common;

use std::os::unix::fs::FileExt;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use common::{Run, Sandbox};

/// Asks about a long text and prints the reply, then how many tokens were read.
const ASK: &str = r#"use dovata::kv
let text = ""
let i = 0
while (i < 60) {
    text = text + f"Line {i} of the report. "
    i = i + 1
}
prompt p = text + "Why?"
print(toString(?p))
print(kv.tokens_read())
"#;

/// Holds its reply open after the first piece until another program has had one.
const WAITS: &str = r#"use std::sh
pipe fn runs_another(src) {
    let is_first = true
    for piece in src {
        if (is_first) {
            print(sh.exec("./ask"))
            is_first = false
        }
        yield piece
    }
}
prompt p = "Who?"
let said = ""
for piece in (?p |> runs_another) {
    said = said + piece
}
print(len(said))
"#;

/// The bytes of a reply long enough that programs meet in the middle of it.
const REPLY: usize = 1500;

/// A folder with the programs built, and the lock file they share.
struct Shared {
    sb: Sandbox,
    /// The programs' clock when it was last read, and when that was.
    clock: (i64, Instant),
}

impl Shared {
    fn new(tag: &str) -> Shared {
        let sb = Sandbox::new(tag);
        sb.write("jade.toml", "[model]\nname = \"m\"\n");
        sb.write("ask.jde", ASK);
        sb.write("waits.jde", WAITS);
        let long = "y".repeat(REPLY);
        let dir = sb.work();
        let replies =
            format!("@kv ctx=8192 share={}\nWhy? => {long}\nWho? => {long}\n", dir.display());
        sb.write("replies", replies);
        let mut shared = Shared { sb, clock: (0, Instant::now()) };
        for program in ["ask.jde", "waits.jde"] {
            let mut c = shared.sb.cmd(["build", program]);
            c.env("JADE_SCRIPTED_MODEL", shared.sb.path("replies"));
            Run::of(c).ok();
        }
        shared.clock = shared.read_clock();
        shared
    }

    /// Reads the programs' clock from one that waits for its turn: it writes the
    /// time in the lock file every few milliseconds.
    fn read_clock(&self) -> (i64, Instant) {
        for _ in 0..20 {
            // A run leaves when its turn began, late by as long as it ran. Another
            // program's turn from then on is waited for, unless the run was slow.
            self.ask();
            let began = self.word(2);
            self.other_has_turn(began, began, 600 * SECOND);
            let mut waiting = self.program("ask").stdout(Stdio::null()).spawn().unwrap();
            while waiting.try_wait().unwrap().is_none() {
                let waited = self.word(4);
                if waited != 0 {
                    let clock = (waited, Instant::now());
                    self.other_has_turn(0, 0, 0);
                    waiting.wait().unwrap();
                    return clock;
                }
            }
        }
        panic!("no program waited for its turn");
    }

    /// Word `k` of the lock file.
    fn word(&self, k: u64) -> i64 {
        let mut bytes = [0u8; 8];
        let file = std::fs::File::open(self.sb.path("instance-0.lock")).unwrap();
        file.read_exact_at(&mut bytes, k * 8).unwrap();
        i64::from_ne_bytes(bytes)
    }

    /// The programs' clock.
    fn now(&self) -> i64 {
        self.clock.0 + self.clock.1.elapsed().as_nanos() as i64
    }

    fn program(&self, name: &str) -> Command {
        let mut c = Command::new(self.sb.path(name));
        c.current_dir(self.sb.work());
        c
    }

    /// Runs `ask` alone: how long it took and the tokens it read.
    fn ask(&self) -> (Duration, usize) {
        let start = Instant::now();
        let run = Run::of(self.program("ask"));
        (start.elapsed(), read(&run.ok().stdout))
    }

    /// Writes the lock file as another program with the turn leaves it: its last
    /// step `ended` nanoseconds after the clock's 0, its turn begun at `since`.
    fn other_has_turn(&self, ended: i64, since: i64, longest: i64) {
        let words = [77i64, ended, since, longest, 0];
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_ne_bytes()).collect();
        let file = std::fs::File::options()
            .create(true)
            .write(true)
            .truncate(false)
            .open(self.sb.path("instance-0.lock"))
            .unwrap();
        file.write_all_at(&bytes, 0).unwrap();
    }
}

/// The tokens a run of `ask` read, having checked its reply.
fn read(stdout: &str) -> usize {
    let mut lines = stdout.lines();
    assert_eq!(lines.next(), Some("y".repeat(REPLY).as_str()));
    lines.next().expect("a count").parse().expect("a number")
}

const SECOND: i64 = 1_000_000_000;

#[test]
fn programs_at_once_do_not_read_their_prompts_for_every_token() {
    let s = Shared::new("turns");
    let (_, alone) = s.ask();
    let start = Instant::now();
    let mut running = Vec::new();
    for _ in 0..4 {
        let mut c = if cfg!(target_os = "linux") {
            // On one core a program that gives the lock back always loses it.
            let mut c = Command::new("taskset");
            c.args(["-c", "0"]).arg(s.sb.path("ask"));
            c
        } else {
            s.program("ask")
        };
        running.push(c.stdout(Stdio::piped()).spawn().unwrap());
    }
    for program in running {
        let out = program.wait_with_output().unwrap();
        let tokens = read(&String::from_utf8(out.stdout).unwrap());
        assert!(tokens < alone * 2, "read {tokens} tokens, and {alone} alone");
    }
    assert!(start.elapsed() < Duration::from_secs(30), "took {:?}", start.elapsed());
}

#[test]
fn a_reply_held_open_for_another_program_does_not_stop_it() {
    let s = Shared::new("held");
    let start = Instant::now();
    let run = Run::of(s.program("waits"));
    let out = run.ok().stdout.clone();
    assert_eq!(out.lines().last(), Some(REPLY.to_string().as_str()), "{out}");
    read(&out);
    assert!(start.elapsed() < Duration::from_secs(20), "took {:?}", start.elapsed());
}

#[test]
fn a_turn_is_waited_for_until_its_program_stops() {
    let s = Shared::new("idle");
    let (free, _) = s.ask();
    // Its longest step was a second, so it may go that long without another.
    s.other_has_turn(s.now(), s.now(), SECOND);
    let (waited, _) = s.ask();
    assert!(waited > Duration::from_millis(700), "waited {waited:?}");
    assert!(waited < free + Duration::from_secs(3), "waited {waited:?}, {free:?} with no one");
    // A step of minutes does not mean a wait of minutes once its program is gone.
    s.other_has_turn(s.now(), s.now(), 600 * SECOND);
    let (waited, _) = s.ask();
    assert!(waited < free + Duration::from_secs(5), "waited {waited:?}");
}

#[test]
fn a_turn_that_is_over_is_not_waited_for() {
    let s = Shared::new("over");
    for ended in [0, s.now() + 3600 * SECOND] {
        s.other_has_turn(ended, s.now(), 600 * SECOND);
        let (took, _) = s.ask();
        assert!(took < Duration::from_millis(1500), "took {took:?}");
    }
}

#[test]
fn a_program_that_never_stops_gives_up_its_turn() {
    let s = Shared::new("spent");
    let since = s.now();
    // Its longest step was a quarter of a second, so this thread may be held up that long
    // before it looks idle, and its turn is still the shortest there is.
    let longest = SECOND / 4;
    s.other_has_turn(since, since, longest);
    let done = std::sync::atomic::AtomicBool::new(false);
    let waited = std::thread::scope(|scope| {
        scope.spawn(|| {
            // Steps that follow each other closely, until the turn is taken.
            while !done.load(std::sync::atomic::Ordering::Relaxed) {
                if s.word(0) != 77 {
                    return;
                }
                s.other_has_turn(s.now(), since, longest);
                std::thread::sleep(Duration::from_millis(5));
            }
        });
        let (waited, _) = s.ask();
        done.store(true, std::sync::atomic::Ordering::Relaxed);
        waited
    });
    assert!(waited > Duration::from_millis(700), "waited {waited:?}");
    assert!(waited < Duration::from_secs(5), "waited {waited:?}");
}

/// The bytes of the prompt `ask` reads: a token is a byte.
fn prompt_len() -> usize {
    let lines: usize = (0..60).map(|i| format!("Line {i} of the report. ").len()).sum();
    lines + "Why?".len()
}

#[test]
fn a_program_reads_only_what_programs_before_it_did_not() {
    let s = Shared::new("reuse");
    // The programs `new` ran left the prompt's pages in the record they share.
    let (_, read) = s.ask();
    // What a program reads counts its reply, each token of which goes back in.
    let prompt = read - REPLY;
    assert!(prompt < prompt_len() / 4, "read {prompt} of {} tokens", prompt_len());
}

/// Writes the record's header as a program killed in the middle of a change
/// leaves it: its pid in the change word, and the pages it wrote into, or -1
/// for more than it could list.
fn leave_a_change(s: &Shared, touched: &[i64]) {
    let file = std::fs::File::options().write(true).open(s.sb.path("kv-record")).unwrap();
    let mut words = vec![99_999_999i64, 0, 0, 0, touched.len() as i64];
    if touched == [-1] {
        words[4] = -1;
    } else {
        words.extend_from_slice(touched);
    }
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_ne_bytes()).collect();
    file.write_all_at(&bytes, 4 * 8).unwrap();
}

/// The record's change word.
fn change_word(s: &Shared) -> i64 {
    let mut bytes = [0u8; 8];
    std::fs::File::open(s.sb.path("kv-record")).unwrap().read_exact_at(&mut bytes, 4 * 8).unwrap();
    i64::from_ne_bytes(bytes)
}

#[test]
fn a_change_cut_short_that_wrote_no_page_loses_nothing() {
    let s = Shared::new("nothing-lost");
    leave_a_change(&s, &[]);
    let (_, read) = s.ask();
    assert!(read - REPLY < prompt_len() / 4, "read {} of {} tokens", read - REPLY, prompt_len());
    assert_eq!(change_word(&s), 0, "the change is over");
}

#[test]
fn a_change_cut_short_loses_the_pages_it_wrote_and_what_follows_them() {
    let s = Shared::new("cut");
    // Every page a conversation of this size can have.
    let all: Vec<i64> = (0..100).collect();
    leave_a_change(&s, &all);
    let (_, read) = s.ask();
    assert!(read - REPLY >= prompt_len(), "read {} of {} tokens", read - REPLY, prompt_len());
    // Counted again, the record serves the next program as before.
    let (_, read) = s.ask();
    assert!(read - REPLY < prompt_len() / 4, "read {} of {} tokens", read - REPLY, prompt_len());
}

#[test]
fn a_change_too_large_to_list_empties_the_record() {
    let s = Shared::new("emptied");
    leave_a_change(&s, &[-1]);
    let (_, read) = s.ask();
    assert!(read - REPLY >= prompt_len(), "read {} of {} tokens", read - REPLY, prompt_len());
    assert_eq!(change_word(&s), 0, "the change is over");
}
