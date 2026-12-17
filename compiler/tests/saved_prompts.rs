//! Saved prompts (design/dovata-saved-prompts.md), on the scripted model: what one
//! run of a program saves, the next does not read. Its pages are 16 tokens and a
//! token is a byte, so a prompt worth saving is more than 128 bytes long.

mod common;

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::process::Command;

use common::{Run, Sandbox};
use sha2::{Digest, Sha256};

/// The bytes of a page, which is as many tokens.
const PAGE: usize = 16;

/// Asks its argument about a long text and says how many tokens it read.
const ASK: &str = r#"use dovata::kv
use std::env
let text = ""
let i = 0
while (i < toInt(env.args()[1])) {
    text = text + f"Line {i} of the report. "
    i = i + 1
}
prompt p = text + env.args()[2]
print(toString(?p))
print(kv.tokens_read())
"#;

/// A project whose program saves its prompts, built.
struct Project {
    sb: Sandbox,
}

impl Project {
    fn new(tag: &str, states: bool, setting: &str) -> Project {
        let sb = Sandbox::new(tag);
        sb.write("jade.toml", format!("[model]\nname = \"m\"\n{setting}\n"));
        sb.write("ask.jde", ASK);
        let kv = if states { "@kv ctx=8192 states=12\n" } else { "@kv ctx=8192\n" };
        sb.write("replies", format!("{kv}Why? => Because.\nWho? => Them.\n"));
        let project = Project { sb };
        project.jade(&["build", "ask.jde"]).ok();
        project
    }

    fn jade(&self, args: &[&str]) -> Run {
        let mut c = self.sb.cmd(args);
        c.env("JADE_SCRIPTED_MODEL", self.sb.path("replies"));
        Run::of(c)
    }

    /// Runs the program over `lines` lines: its reply, and the tokens it read.
    fn ask(&self, lines: usize, question: &str) -> (String, usize) {
        let mut c = Command::new(self.sb.path("ask"));
        c.args([&lines.to_string(), question]).env_remove("JADE_PROMPT_CACHE");
        said(&Run::of(c))
    }

    /// Every saved file, by name, with its path.
    fn files(&self) -> BTreeMap<String, PathBuf> {
        let Ok(models) = std::fs::read_dir(self.sb.path(".jade-cache")) else {
            return BTreeMap::new();
        };
        let dirs = models.flatten().map(|e| e.path()).filter(|p| p.is_dir());
        dirs.flat_map(|d| std::fs::read_dir(d).unwrap().flatten())
            .map(|e| (e.file_name().into_string().unwrap(), e.path()))
            .collect()
    }
}

/// A run's reply and the tokens it read.
fn said(run: &Run) -> (String, usize) {
    run.ok();
    let mut lines = run.stdout.lines();
    let reply = lines.next().expect("a reply").to_string();
    (reply, lines.next().expect("a count").parse().expect("a number"))
}

fn text(lines: usize) -> String {
    (0..lines).map(|i| format!("Line {i} of the report. ")).collect()
}

#[test]
fn a_second_run_reads_only_what_the_first_did_not() {
    for states in [false, true] {
        let p = Project::new("saved", states, "save_prompts = true");
        let whole = text(20).len() + 4;
        let (reply, first) = p.ask(20, "Why?");
        assert_eq!(reply, "Because.");
        assert!(first >= whole, "the first run reads it all: {first} of {whole}");

        // The same prompt: less than a page of it, then the reply.
        let (reply, again) = p.ask(20, "Why?");
        assert_eq!(reply, "Because.");
        assert_eq!(first - again, (whole - 1) / PAGE * PAGE, "states {states}");
        // Nothing more is written, and no part file is left.
        let files = p.files();
        assert!(files.keys().all(|n| n.ends_with(".kv") || n.ends_with(".state")), "{files:?}");
        assert_eq!(files.keys().filter(|n| n.ends_with(".kv")).count(), (whole - 1) / PAGE);

        // Another question of the same text.
        let (reply, other) = p.ask(20, "Who?");
        assert_eq!(reply, "Them.");
        assert!(other < 2 * PAGE + 8, "states {states}: read {other}");
    }
}

/// A file's name is the SHA-256 of the key before it and its page's ids, the first
/// after the model's key.
#[test]
fn files_are_named_by_the_text_up_to_their_end() {
    let p = Project::new("keys", false, "save_prompts = true");
    p.ask(20, "Why?");
    let plan = jade::infer::scripted::plan("m").unwrap();
    let mut key = jade::infer::saved::model_key(&plan).unwrap().to_vec();
    let prompt = text(20) + "Why?";
    let mut want = Vec::new();
    let whole = (prompt.len() - 1) / PAGE * PAGE;
    for page in prompt.as_bytes()[..whole].chunks(PAGE) {
        for b in page {
            key.extend(i64::from(*b).to_le_bytes());
        }
        key = Sha256::digest(&key).to_vec();
        want.push(key.iter().map(|b| format!("{b:02x}")).collect::<String>() + ".kv");
    }
    want.sort();
    assert_eq!(p.files().into_keys().collect::<Vec<_>>(), want);
}

/// A text whose end changed starts from a state saved part way.
#[test]
fn a_state_is_saved_along_a_long_prompt() {
    let p = Project::new("states", true, "save_prompts = true");
    let (_, first) = p.ask(200, "Why?");
    let states = p.files().into_keys().filter(|n| n.ends_with(".state")).count();
    assert_eq!(states, first / 1024 + 1);
    // The first 150 lines are the same.
    let (reply, shorter) = p.ask(150, "Who?");
    assert_eq!(reply, "Them.");
    let left = text(150).len() % 1024;
    assert!(shorter < left + 32, "read {shorter}, with {left} past the last state");
}

/// A file that is cut short, changed or empty is read as missing, and the reply is
/// what it was.
#[test]
fn a_broken_file_is_read_as_missing() {
    for states in [false, true] {
        let p = Project::new("broken", states, "save_prompts = true");
        let (_, first) = p.ask(20, "Why?");
        let (_, again) = p.ask(20, "Why?");
        for (name, path) in p.files() {
            let good = std::fs::read(&path).unwrap();
            let mut changed = good.clone();
            *changed.last_mut().unwrap() ^= 1;
            for bad in [&good[..good.len() - 1], &changed, &[]] {
                std::fs::write(&path, bad).unwrap();
                let (reply, read) = p.ask(20, "Why?");
                assert_eq!(reply, "Because.", "{name}");
                assert!(read > again && read <= first, "{name}: {read}");
            }
            std::fs::write(&path, good).unwrap();
        }
    }
}

#[test]
fn nothing_is_saved_unless_asked_or_when_short() {
    let p = Project::new("off", false, "");
    let (_, first) = p.ask(20, "Why?");
    assert_eq!(p.ask(20, "Why?").1, first);
    assert!(!p.sb.path(".jade-cache").exists());

    let p = Project::new("short", false, "save_prompts = true");
    p.ask(2, "Why?");
    assert!(!p.sb.path(".jade-cache").exists());
}

/// The folder is its owner's alone, and git leaves it out.
#[cfg(unix)]
#[test]
fn the_folder_is_private() {
    use std::os::unix::fs::PermissionsExt;
    let p = Project::new("private", false, "save_prompts = true");
    p.ask(20, "Why?");
    let mode = |path: PathBuf| std::fs::metadata(path).unwrap().permissions().mode() & 0o777;
    assert_eq!(mode(p.sb.path(".jade-cache")), 0o700);
    assert!(p.files().into_values().all(|f| mode(f) == 0o600));
    assert_eq!(p.sb.read(".jade-cache/.gitignore"), "*\n");
}

/// A program that cannot write beside itself runs as if it saved nothing.
#[cfg(unix)]
#[test]
fn a_folder_that_cannot_be_made_is_no_error() {
    let p = Project::new("readonly", true, "save_prompts = true");
    p.sb.write(".jade-cache", "a file where the folder would go");
    let (reply, first) = p.ask(200, "Why?");
    assert_eq!(reply, "Because.");
    assert_eq!(p.ask(200, "Why?"), (reply, first));
}

/// `jade run` deletes the program it builds, so it saves beside the source.
#[test]
fn jade_run_saves_beside_the_source() {
    let p = Project::new("run", false, "save_prompts = true");
    let first = said(&p.jade(&["run", "ask.jde", "--", "20", "Why?"]));
    let again = said(&p.jade(&["run", "ask.jde", "--", "20", "Why?"]));
    assert_eq!(first.0, again.0);
    assert!(again.1 < first.1 / 4, "{} then {}", first.1, again.1);
    // The same folder the built program uses.
    assert_eq!(p.ask(20, "Why?"), again);
}

/// Programs that save the same text at once leave whole files.
#[test]
fn programs_may_save_at_once() {
    let p = Project::new("atonce", true, "save_prompts = true");
    let running: Vec<_> = (0..8)
        .map(|_| {
            let mut c = Command::new(p.sb.path("ask"));
            c.args(["200", "Why?"]).stdout(std::process::Stdio::piped());
            c.spawn().unwrap()
        })
        .collect();
    for child in running {
        let run = Run::from_output(child.wait_with_output().unwrap());
        assert_eq!(said(&run).0, "Because.");
    }
    let whole = text(200).len() + 4;
    let (_, read) = p.ask(200, "Why?");
    assert!(read < PAGE + 16, "read {read} of {whole}");
}

/// A stage that stops a reply early ends it, so its prompt is saved as any other.
#[test]
fn a_prompt_whose_reply_is_stopped_early_is_saved() {
    let p = Project::new("stopped", false, "save_prompts = true");
    let stopped = ASK.replace("print(toString(?p))", "?p |> first |> print\nprint(\"\")");
    let first =
        "pipe fn first(src) {\n    for x in src {\n        yield x\n        return\n    }\n}\n";
    p.sb.write("ask.jde", stopped.replacen("let text", &format!("{first}let text"), 1));
    p.jade(&["build", "ask.jde"]).ok();
    let mut ask = Command::new(p.sb.path("ask"));
    ask.args(["20", "Why?"]).env_remove("JADE_PROMPT_CACHE");
    Run::of(ask).ok();
    let whole = text(20).len() + 4;
    assert_eq!(p.files().len(), (whole - 1) / PAGE);
}
