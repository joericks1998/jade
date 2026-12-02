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
//! tokens, `max_tokens`, pipes over the reply's pieces, the typed replies,
//! `dovata::kv`, promptkit, and routing a program's prompts to several models.
//!
//! The variable's value is the path of a replies file, or empty. Each line of
//! the file is `needle => reply`: a prompt whose text holds `needle` gets
//! `reply`, the first such line winning. A line may start with `[model]`, to
//! apply to that model only, and an empty needle matches every prompt. `\n`,
//! `\t` and `\\` are escapes on both sides, and a special token's text, such
//! as `<|im_end|>`, is that token. Blank lines and lines starting with `#`
//! are skipped. A prompt no line matches gets its own text back, without its
//! special tokens: the echo shows what the program sent the model.
//!
//! It is for tests: the golden examples that dereference prompts build with it
//! (`src/scripts/golden.sh`), and nothing outside a test should set it.

use super::plan::{Addr, Gpu, InferPlan};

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
fn byte_alphabet() -> Vec<char> {
    let mut extra = 256u32;
    (0..256u32)
        .map(|b| {
            let printable = (33..=126).contains(&b) || (161..=172).contains(&b) || b >= 174;
            if printable {
                char::from_u32(b).expect("a byte")
            } else {
                extra += 1;
                char::from_u32(extra - 1).expect("below 512")
            }
        })
        .collect()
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
        if t.is_empty() || t.starts_with('#') {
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

/// Purpose: This function builds the scripted model's plan.
///
/// Inputs:
/// - `model`: the model's name: the one `promptkit.model` or jade.toml names.
///
/// Outputs: the plan, or a message: the replies file cannot be read or has a
/// line that is not `needle => reply`.
pub fn plan(model: &str) -> Result<InferPlan, String> {
    let path = std::env::var(ENV).unwrap_or_default();
    let script = if path.is_empty() {
        Vec::new()
    } else {
        let text = std::fs::read_to_string(&path)
            .map_err(|e| format!("{ENV}: cannot read {path}: {e}"))?;
        parse(&text, model)?
    };
    let mut pieces: Vec<String> = byte_alphabet().iter().map(char::to_string).collect();
    pieces.extend(SPECIAL.iter().map(|s| s.to_string()));
    let added: Vec<String> =
        SPECIAL.iter().enumerate().map(|(k, s)| format!("{} {s}", 256 + k)).collect();
    let n_vocab = pieces.len() as i64;
    // One region of host memory holds the step's inputs and the logits.
    let mut at = 0;
    let mut take = |bytes: i64| {
        let a = Addr { region: 0, offset: at };
        at += (bytes + 15) / 16 * 16;
        a
    };
    let tokens = take(N_TOKENS * 4);
    let positions = take(N_TOKENS * 4);
    let k_cells = take(N_TOKENS * 8);
    let v_cells = take(N_TOKENS * 8);
    let mask = take(N_TOKENS * N_CTX * 2);
    let out_ids = take(4);
    let logits = take(n_vocab * 4);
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
        model: model.to_string(),
        gpu: Gpu::Scripted,
        record: String::new(),
        regions: Vec::new(),
        clients: String::new(),
        n_tokens: N_TOKENS,
        n_ctx: N_CTX,
        // Small pages, so a test's few prompts hold several each.
        page: super::plan::page_cells(N_CTX, 16),
        ops: Vec::new(),
        tokens,
        positions,
        k_cells,
        v_cells,
        mask,
        out_ids,
        logits,
        n_vocab,
        stops: vec![256, 257],
        pieces: pieces.join("\n"),
        merges: String::new(),
        added: added.join("\n"),
        split: 1,
        turns,
        turns_why: None,
        shift: None,
        spill: None,
        rot: Vec::new(),
        expert_picks: (0, 0),
        expert_tensors: Vec::new(),
        instances: Vec::new(),
        lock_dir: String::new(),
        script,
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
