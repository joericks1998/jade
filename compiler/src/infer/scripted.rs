//! The scripted model: a stand-in for a model dovata holds, for testing the
//! compiler's half of inference where no dovata process or GPU is.
//!
//! A build with `JADE_SCRIPTED_MODEL` set in its environment reads no plan
//! from dovata. It gets this one instead: a vocabulary of the 256 bytes, as
//! byte-level BPE writes them, and no merges, so each byte is one token whose
//! id is the byte; ChatML's special tokens after them; and Qwen's turn format,
//! so `dovata::promptkit` builds prompts for it. The program runs no kernels.
//! Its step, `codegen/infer/scripted.rs`, works out the reply from the prompt
//! and leaves logits that pick the reply's next token, so everything else a
//! prompt dereference does runs as it does on a GPU: the prelude's tokenizer
//! and decoder, `next`'s KV cache bookkeeping and greedy pick, the stop
//! tokens, pipes over the reply's pieces, the typed replies,
//! `dovata::kv`, promptkit, and routing a program's prompts to several models.
//!
//! The variable's value is the path of a replies file, or empty. Each line of
//! the file is `needle => reply`: a prompt whose text holds `needle` gets
//! `reply`, the first such line winning. A line may start with `[model]`, to
//! apply to that model only, and an empty needle matches every prompt. `\n`,
//! `\t` and `\\` are escapes on both sides, and a special token's text, such
//! as `<|im_end|>`, is that token. Blank lines and lines starting with `#`
//! are skipped. A line `@kv ctx=C vram=V disk=D` sizes the KV cache, in cells:
//! C in all (default 4096), its first V in the VRAM tier and the rest in RAM
//! (default all VRAM), and D more in the swap file (default C), so a test
//! reaches every tier with a few prompts. `ram=R` is how many of the RAM
//! tier's cells the machine has memory for (default all), and `bound=B` what C
//! comes from: `trained` (the default), `user` or `memory`. See
//! design/dovata-context-limits.md. `states=S` gives it S rows of recurrent
//! state, as a model with Mamba layers has, each a hash of the tokens read into
//! it: a step that starts from a row of other tokens than its own fails.
//! `start=N` gives the VRAM tier memory for N cells at first, and one row of state,
//! and more as conversations need it, up to `most=M` cells (default all).
//! `share=DIR` has the programs built with it take turns, as programs on one
//! model of dovata's do, through the lock file in folder DIR. A prompt no line matches gets its own text
//! back, without its special tokens: the echo shows what the program sent the
//! model.
//!
//! It is for tests: the golden examples that dereference prompts build with it
//! (`src/scripts/golden.sh`), and nothing outside a test should set it.

use dovata::memplan::{ContextBound, KvRecord};

use super::plan::{Addr, Gpu, Grows, InferPlan};

/// The environment variable that turns the scripted model on.
pub const ENV: &str = "JADE_SCRIPTED_MODEL";

/// The special tokens, from id 256 on. The first two end a reply.
const SPECIAL: [&str; 5] = ["<|im_end|>", "<|endoftext|>", "<|im_start|>", "<think>", "</think>"];

/// How many tokens one step runs, and the KV cache's length.
const N_TOKENS: i64 = 32;
const N_CTX: i64 = 4096;

/// Purpose: This function says whether builds use the scripted model.
pub fn enabled() -> bool {
    std::env::var_os(ENV).is_some()
}

/// Purpose: This function gives the char byte-level BPE writes a byte as:
/// the printable bytes as themselves, the rest moved past 255 in order, as
/// the prelude's `byte_alphabet` does.
pub(crate) fn byte_alphabet() -> Vec<char> {
    let mut extra = 256u32;
    let mut out = Vec::with_capacity(256);
    for b in 0..256u32 {
        let printable = (33..=126).contains(&b) || (161..=172).contains(&b) || b >= 174;
        if printable {
            out.push(char::from_u32(b).expect("a byte"));
        } else {
            extra += 1;
            out.push(char::from_u32(extra - 1).expect("below 512"));
        }
    }
    out
}

/// Purpose: This function takes the next 16-byte-aligned piece of the host
/// region.
///
/// Inputs:
/// - `at`: the region's first free byte, moved past the piece.
/// - `bytes`: the piece's size.
///
/// Outputs: the piece's address.
fn take_bytes(at: &mut i64, bytes: i64) -> Addr {
    let a = Addr { region: 0, offset: *at };
    *at += (bytes + 15) / 16 * 16;
    a
}

/// Purpose: This function reads the escapes `\n`, `\t` and `\\`.
fn unescape(s: &str) -> String {
    let mut out = String::new();
    let mut it = s.chars();
    while let Some(c) = it.next() {
        if c != '\\' {
            out.push(c);
            continue;
        }
        match it.next() {
            Some('n') => out.push('\n'),
            Some('t') => out.push('\t'),
            Some('\\') => out.push('\\'),
            Some(o) => {
                out.push('\\');
                out.push(o);
            }
            None => out.push('\\'),
        }
    }
    out
}

/// Purpose: This function turns text into the scripted model's tokens: each
/// special token's text is its id, and every other byte is its own.
pub fn tokens(text: &str) -> Vec<i64> {
    let bytes = text.as_bytes();
    let mut out = Vec::new();
    let mut i = 0;
    'outer: while i < bytes.len() {
        for (k, s) in SPECIAL.iter().enumerate() {
            if bytes[i..].starts_with(s.as_bytes()) {
                out.push(256 + k as i64);
                i += s.len();
                continue 'outer;
            }
        }
        out.push(i64::from(bytes[i]));
        i += 1;
    }
    out
}

/// Purpose: This function reads a replies file's lines for one model.
///
/// Inputs:
/// - `text`: the file.
/// - `model`: the model the program runs them on.
///
/// Outputs: each line's needle and reply as tokens, in the file's order, or
/// a message naming a line that is not `needle => reply`.
pub fn parse(text: &str, model: &str) -> Result<Vec<(Vec<i64>, Vec<i64>)>, String> {
    let mut out = Vec::new();
    for (n, line) in text.lines().enumerate() {
        let t = line.trim_start();
        if t.is_empty() || t.starts_with('#') || t.starts_with("@kv") {
            continue;
        }
        let (scope, rest) = match t.strip_prefix('[').and_then(|r| r.split_once(']')) {
            Some((m, rest)) => (Some(m.trim()), rest),
            None => (None, t),
        };
        let Some((needle, reply)) = rest.split_once("=>") else {
            return Err(format!("{ENV}: line {} is not `needle => reply`: {line}", n + 1));
        };
        if scope.is_some_and(|m| m != model) {
            continue;
        }
        let needle = unescape(needle.trim());
        let reply = unescape(reply.strip_prefix(' ').unwrap_or(reply));
        out.push((tokens(&needle), tokens(&reply)));
    }
    Ok(out)
}

/// Purpose: This struct holds the KV cache's sizes a replies file's `@kv`
/// line gives, in cells.
struct KvSizes {
    ctx: i64,
    vram: i64,
    disk: i64,
    ram: i64,
    bound: ContextBound,
    /// The rows of recurrent state, 0 for none.
    states: i64,
    /// The cells that have memory at first, when the cache grows.
    start: Option<i64>,
    /// The most cells there is memory for then.
    most: Option<i64>,
    /// The folder of the lock programs take turns with, empty for none.
    share: String,
}

impl Default for KvSizes {
    fn default() -> KvSizes {
        KvSizes {
            ctx: N_CTX,
            vram: N_CTX,
            disk: N_CTX,
            ram: N_CTX,
            bound: ContextBound::Trained,
            states: 0,
            start: None,
            most: None,
            share: String::new(),
        }
    }
}

/// Purpose: This function reads a replies file's `@kv` line.
///
/// Outputs: the sizes, the defaults for what it leaves out, or a message for
/// a size that is not a multiple of 16 cells or does not fit.
fn kv_sizes(text: &str) -> Result<KvSizes, String> {
    let mut k = KvSizes::default();
    let Some(line) = text.lines().map(str::trim).find(|l| l.starts_with("@kv")) else {
        return Ok(k);
    };
    let (mut vram, mut disk, mut ram) = (None, None, None);
    for word in line["@kv".len()..].split_whitespace() {
        let (key, v) = word
            .split_once('=')
            .ok_or_else(|| format!("{ENV}: @kv takes key=cells, not {word}"))?;
        if key == "bound" {
            k.bound = match v {
                "trained" => ContextBound::Trained,
                "user" => ContextBound::User,
                "memory" => ContextBound::Memory,
                _ => {
                    return Err(format!("{ENV}: @kv bound takes trained, user or memory, not {v}"));
                }
            };
            continue;
        }
        if key == "share" {
            k.share = v.to_string();
            continue;
        }
        if key == "states" {
            // One for each reply of a batch, one to keep and one to write.
            let n = v.parse().ok().filter(|n| (10..=64).contains(n));
            k.states = n.ok_or_else(|| format!("{ENV}: @kv states is from 10 to 64, not {v}"))?;
            continue;
        }
        let n: i64 = v
            .parse()
            .ok()
            .filter(|n| n % 16 == 0 && *n >= 0)
            .ok_or_else(|| format!("{ENV}: @kv {key} takes a multiple of 16 cells, not {v}"))?;
        match key {
            "ctx" if n >= 64 => k.ctx = n,
            "vram" => vram = Some(n),
            "disk" => disk = Some(n),
            "ram" => ram = Some(n),
            "start" => k.start = Some(n),
            "most" => k.most = Some(n),
            _ => {
                return Err(format!(
                    "{ENV}: @kv takes ctx (64 or more), vram, ram, disk, start, most and bound, not {word}"
                ));
            }
        }
    }
    k.vram = vram.unwrap_or(k.ctx).clamp(16, k.ctx);
    k.disk = disk.unwrap_or(k.ctx);
    k.ram = ram.unwrap_or(k.ctx);
    Ok(k)
}

/// Purpose: This function builds the scripted model's plan.
///
/// Inputs:
/// - `model`: the model's name: the one `promptkit.model` or jade.toml names.
///
/// Outputs: the plan, or a message: the replies file cannot be read or has a
/// line that is not `needle => reply`.
pub fn plan(model: &str) -> Result<InferPlan, String> {
    let path = std::env::var(ENV).unwrap_or_default();
    let (script, sizes) = if path.is_empty() {
        (Vec::new(), KvSizes::default())
    } else {
        let text = std::fs::read_to_string(&path)
            .map_err(|e| format!("{ENV}: cannot read {path}: {e}"))?;
        (parse(&text, model)?, kv_sizes(&text)?)
    };
    let n_ctx = sizes.ctx;
    let page = dovata::memplan::record::page_cells(n_ctx as u64, 16) as i64;
    let mut pieces: Vec<String> = byte_alphabet().iter().map(char::to_string).collect();
    pieces.extend(SPECIAL.iter().map(|s| s.to_string()));
    let added: Vec<String> =
        SPECIAL.iter().enumerate().map(|(k, s)| format!("{} {s}", 256 + k)).collect();
    let n_vocab = pieces.len() as i64;
    // One region of host memory holds the step's inputs and the logits.
    let mut at = 0;
    let mut take = |bytes: i64| take_bytes(&mut at, bytes);
    let tokens = take(N_TOKENS * 4);
    let positions = take(N_TOKENS * 4);
    let k_cells = take(N_TOKENS * 8);
    let v_cells = take(N_TOKENS * 8);
    let out_ids = take(4);
    let logits = take(n_vocab * 4);
    let state_rows = take(N_TOKENS * 8);
    let states = match sizes.states {
        0 => None,
        rows => Some(super::plan::StateRows { input: state_rows, rows }),
    };
    let turns = [
        "",
        "",
        "<|im_start|>system\n",
        "<|im_end|>\n",
        "<|im_start|>user\n",
        "<|im_end|>\n",
        "<|im_start|>assistant\n",
        "<|im_end|>\n",
        "<|im_start|>assistant\n<think>\n\n</think>\n\n",
        "<|im_start|>assistant\n",
        "<|im_end|>",
        "<think>",
        "</think>",
    ];
    let mut turns: Vec<String> = turns.iter().map(|s| s.to_string()).collect();
    turns.push(SPECIAL.join("\n"));
    Ok(InferPlan {
        grammar: Default::default(),
        model: model.to_string(),
        gpu: Gpu::Scripted,
        record: String::new(),
        regions: Vec::new(),
        clients: String::new(),
        n_tokens: N_TOKENS,
        // Batches of up to 8, which the scripted step runs a member at a time,
        // so tests reach the queue and the gather.
        n_outputs: 8,
        n_ctx,
        context: sizes.bound,
        // Small pages, so a test's few prompts hold several each.
        page,
        ops: Vec::new(),
        tokens,
        positions,
        k_cells,
        v_cells,
        out_ids,
        states,
        state_tensors: Vec::new(),
        logits,
        n_vocab,
        stops: vec![256, 257],
        vocabulary: std::sync::Arc::new(super::vocabulary::Vocabulary::build(
            &pieces.join("\n"),
            "",
            &added.join("\n"),
        )?),
        pieces: pieces.join("\n"),
        added: added.join("\n"),
        split: 1,
        turns,
        turns_why: None,
        shift: None,
        spill: None,
        // No tensors: a page that moves takes only its ids.
        cache: Vec::new(),
        vram_pages: sizes.vram / page,
        pool_pages: n_ctx / page,
        disk_pages: sizes.disk / page,
        evict: super::plan::Evict::Lru,
        rot: Vec::new(),
        expert_picks: (0, 0),
        expert_tensors: Vec::new(),
        expert_pool: None,
        instances: Vec::new(),
        lock_dir: sizes.share,
        files: Vec::new(),
        saved: None,
        script,
        script_ram: sizes.ram / page,
        kv_record: KvRecord::new(
            page as u64,
            n_ctx as u64,
            (sizes.vram / page) as u64,
            (n_ctx / page) as u64,
            (sizes.disk / page) as u64,
            0,
            states.map_or(0, |s| s.rows) as u64,
        ),
        kv_shared: None,
        grows: sizes.start.map(|cells| Grows {
            cells,
            states: sizes.states.min(1),
            most_cells: sizes.most.unwrap_or(sizes.vram),
        }),
        scratch: at,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_special_tokens_text_is_its_id() {
        assert_eq!(tokens("a<|im_end|>b"), vec![97, 256, 98]);
        assert_eq!(tokens("é"), vec![0xc3, 0xa9]);
    }

    #[test]
    fn lines_read_with_scopes_and_escapes() {
        let s = "# c\n\nWhat is => 7\n[other] x => no\n[m] => a\\nb\n";
        let r = parse(s, "m").unwrap();
        assert_eq!(r.len(), 2);
        assert_eq!(r[0], (tokens("What is"), tokens("7")));
        assert_eq!(r[1], (vec![], tokens("a\nb")));
        assert!(parse("no arrow", "m").is_err());
    }

    #[test]
    fn the_alphabet_matches_the_preludes() {
        let a = byte_alphabet();
        assert_eq!(a[b'a' as usize], 'a');
        assert_eq!(a[0], char::from_u32(256).unwrap());
        assert_eq!(a[b' ' as usize], char::from_u32(256 + 32).unwrap());
        let mut seen = a.clone();
        seen.sort();
        seen.dedup();
        assert_eq!(seen.len(), 256);
    }
}
