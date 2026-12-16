//! A KV cache that starts with less memory than it may have and grows as
//! conversations need it (design/dovata-shared-pool.md), on the scripted model: its
//! pages are 16 tokens, a token is a byte, and `start=` and `most=` say what has
//! memory at first and at most.

mod common;

use std::process::Command;

use common::{Run, Sandbox};

/// Keeps two conversations going in turn and prints each reply's length, then the tokens
/// read: a conversation that lost its cells reads them again.
const TURNS: &str = r#"use dovata::kv
let text = "The harbor keeps a log. The harbor keeps a log. The harbor keeps a log. "
prompt a = "A: " + text + "Why?"
prompt b = "B: " + text + "Why?"
let i = 0
while (i < 4) {
    let one = ?a
    a = a + one + " Why?"
    let two = ?b
    b = b + two + " Why?"
    print(len(one) + len(two))
    i = i + 1
}
print(kv.tokens_read())
"#;

/// Asks one prompt of as many bytes as its argument, and says when there is no memory.
const LONG: &str = r#"use std::env
let text = ""
while (len(text) < toInt(env.args()[1])) {
    text = text + "The harbor keeps a log. "
}
prompt p = text + "Why?"
try {
    print(?p)
} catch OutOfMemory e {
    print("no memory")
}
prompt short = "Why?"
print(?short)
"#;

/// Runs replies at once, more than there are rows of state at first.
const AT_ONCE: &str = r#"async fn ask(i) {
    return ?("Number " + toString(i) + ". Why?")
}
let jobs = []
let i = 0
while (i < 8) {
    jobs.push(ask(i))
    i = i + 1
}
for j in jobs {
    print(await j)
}
"#;

/// What `source` prints on a scripted model whose `@kv` line is `kv`.
fn run(tag: &str, kv: &str, source: &str, args: &[&str]) -> String {
    let sb = Sandbox::new(tag);
    sb.write("jade.toml", "[model]\nname = \"m\"\n");
    sb.write("p.jde", source);
    sb.write("replies", format!("@kv {kv}\nWhy? => Because the tide turns twice a day.\n"));
    let mut build = sb.cmd(["build", "p.jde"]);
    build.env("JADE_SCRIPTED_MODEL", sb.path("replies"));
    Run::of(build).ok();
    let mut program = Command::new(sb.path("p"));
    program.args(args);
    Run::of(program).ok().stdout.clone()
}

#[test]
fn a_cache_that_grows_reads_no_more_than_one_taken_whole() {
    let whole = run("whole", "ctx=2048", TURNS, &[]);
    for start in [16, 64, 400] {
        let grown = run("grown", &format!("ctx=2048 start={start}"), TURNS, &[]);
        assert_eq!(grown, whole, "started with {start} cells");
    }
}

#[test]
fn a_prompt_there_is_no_memory_for_fails_and_the_next_one_runs() {
    let kv = "ctx=2048 start=64 most=256 disk=0";
    let out = run("full", kv, LONG, &["1000"]);
    assert_eq!(out, "no memory\nBecause the tide turns twice a day.\n");
    let out = run("fits", kv, LONG, &["120"]);
    assert!(out.starts_with("Because"), "{out}");
}

#[test]
fn rows_of_state_grow_with_the_replies_going_on() {
    let out = run("states", "ctx=2048 states=12 start=64", AT_ONCE, &[]);
    assert_eq!(out, "Because the tide turns twice a day.\n".repeat(8));
}
