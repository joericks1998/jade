//! Replies going on at once in a KV cache too small for all of them, on the scripted
//! model (design/dovata-shared-pool.md): its pages are 16 tokens and a token is a byte.
//! A reply under way keeps its pages in VRAM, and what makes room is what is idle.

mod common;

use std::process::Command;

use common::{Run, Sandbox};

/// Reads prompt `b` in the middle of `a`'s reply, in a stage the reply goes through, and says
/// where each is.
const IN_THE_MIDDLE: &str = r#"use dovata::kv
prompt a = "Alpha: a prompt long enough to take five pages of the cache, or so."
prompt b = "Bravo: a prompt long enough to take five pages of the cache, or so."
pipe fn meanwhile(src) {
    let pieces = 0
    for piece in src {
        pieces = pieces + 1
        if (pieces == 2) {
            yield ?b
            yield f" {kv.tier(a)} {kv.tier(b)} "
        }
        yield piece
    }
}
?a |> meanwhile |> print
"#;

/// As above, with an idle conversation that starts with the same text as `a`.
const SHARED: &str = r#"use dovata::kv
fn text(name) {
    return "The same forty-eight bytes start both of these. " + name
}
prompt idle = text("Idle asks first, and then says nothing more at all.")
prompt a = text("Alpha")
prompt b = "Bravo: a prompt long enough to take five pages of the cache, or so."
pipe fn meanwhile(src) {
    let pieces = 0
    for piece in src {
        pieces = pieces + 1
        if (pieces == 2) {
            yield ?b
            yield f" {kv.tier(a)} {kv.tier(idle)} "
        }
        yield piece
    }
}
print(?idle)
?a |> meanwhile |> print
"#;

/// Keeps its argument's number of conversations going in turn, and prints every reply, then the
/// tokens read.
const CHATS: &str = r#"use dovata::kv
use std::env
let n = toInt(env.args()[1])
prompt a = "Alpha keeps a log of every boat. Why?"
prompt b = "Bravo keeps a log of every boat. Why?"
prompt c = "Charlie keeps a log of every boat. Why?"
let i = 0
while (i < n) {
    let x = ?a
    a = a + x + " Why?"
    let y = ?b
    b = b + y + " Why?"
    b = b + ?b + " Why?"
    let z = ?c
    c = c + z + " Why?"
    print(x + y + z)
    i = i + 1
}
print(kv.tokens_read())
"#;

/// Asks several prompts at once, each nearly as long as the whole cache.
const AT_ONCE: &str = r#"use dovata::kv
async fn ask(i) {
    return ?(toString(i) + ": a prompt long enough to take five pages of the cache, or so. Why?")
}
let jobs = []
let i = 0
while (i < 5) {
    jobs.push(ask(i))
    i = i + 1
}
for j in jobs {
    print(await j)
}
print(kv.tokens_read())
"#;

/// Stops a reply early, then reads a prompt that needs its pages.
const STOPPED: &str = r#"use dovata::kv
prompt a = "Alpha: a prompt long enough to take five pages of the cache, or so."
prompt b = "Bravo: a prompt long enough to take five pages of the cache, or so."
?a |> first(n = 2) |> print
print(?b)
print(f"{kv.tier(a)} {kv.tier(b)}")
"#;

const FIRST: &str = r#"pipe fn first(src, n = 1) {
    let k = 0
    for piece in src {
        yield piece
        k = k + 1
        if (k >= n) {
            return
        }
    }
}
"#;

/// What `source` prints on a scripted model whose `@kv` line is `kv`.
fn run(tag: &str, kv: &str, source: &str, args: &[&str]) -> String {
    let sb = Sandbox::new(tag);
    sb.write("jade.toml", "[model]\nname = \"m\"\n");
    sb.write("p.jde", source);
    let replies =
        "Bravo: => two\nIdle => ok\nWhy? => Because the tide turns twice a day.\n => one of many\n";
    sb.write("replies", format!("@kv {kv}\n{replies}"));
    let mut build = sb.cmd(["build", "p.jde"]);
    build.env("JADE_SCRIPTED_MODEL", sb.path("replies"));
    Run::of(build).ok();
    let mut program = Command::new(sb.path("p"));
    program.args(args);
    Run::of(program).ok().stdout.clone()
}

#[test]
fn a_reply_under_way_stays_in_vram_when_another_prompt_is_read() {
    let out = run("middle", "ctx=256 vram=128", IN_THE_MIDDLE, &[]);
    assert_eq!(out, "otwo 0 1 ne of many\n");
}

#[test]
fn a_reply_stopped_early_makes_room() {
    let out = run("stopped", "ctx=256 vram=128", &format!("{FIRST}{STOPPED}"), &[]);
    assert!(out.ends_with("two\n1 0\n"), "{out}");
}

#[test]
fn a_page_shared_with_a_reply_under_way_does_not_move() {
    let out = run("shared", "ctx=384 vram=128", SHARED, &[]);
    assert_eq!(out, "ok\notwo 0 1 ne of many\n");
}

#[test]
fn conversations_that_move_in_and_out_of_vram_give_the_replies_of_ones_that_do_not() {
    let whole = run("whole", "ctx=4096", CHATS, &["4"]);
    for kv in [
        "ctx=2048 vram=512",
        "ctx=2048 vram=640 disk=0",
        "ctx=1024 vram=512",
        "ctx=2048 vram=512 states=12",
    ] {
        assert_eq!(run("moved", kv, CHATS, &["4"]), whole, "with {kv}");
    }
}

#[test]
fn a_prompt_waits_for_a_reply_to_end_rather_than_take_its_pages() {
    let split = |out: String| {
        let (replies, read) = out.trim().rsplit_once('\n').expect("replies, then a count");
        (replies.to_string(), read.parse::<i64>().expect("a count"))
    };
    let (replies, all) = split(run("room", "ctx=4096", AT_ONCE, &[]));
    for _ in 0..5 {
        let (crowded, read) = split(run("no_room", "ctx=208 disk=0", AT_ONCE, &[]));
        assert_eq!(crowded, replies);
        // Two replies fit until they grow, and then one is read again. Were they to
        // take pages from each other, it would be some seventeen times as many.
        assert!(read < 2 * all, "read {read} tokens, of {all}");
    }
}
