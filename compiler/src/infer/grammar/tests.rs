use super::*;
use crate::gbnf::compile;

/// A small vocabulary: the 256 bytes, then a few merged pieces, then one
/// added token that also ends replies.
fn vocab() -> (String, String, Vec<i64>, usize) {
    let alphabet = crate::infer::scripted::byte_alphabet();
    let mut pieces: Vec<String> = alphabet.iter().map(char::to_string).collect();
    // `Ġ` is byte-level BPE's space.
    for p in ["ye", "yes", "no", "Ġyes", "yesno", "é"] {
        pieces.push(p.chars().map(|c| if c == 'é' { alphabet[0xC3] } else { c }).collect());
    }
    pieces.push("<|end|>".to_string());
    let end = pieces.len() as i64 - 1;
    let added = format!("{end} <|end|>");
    let n = pieces.len();
    (pieces.join("\n"), added, vec![end], n)
}

fn id(pieces: &str, piece: &str) -> usize {
    pieces.split('\n').position(|p| p == piece).expect("a piece")
}

#[test]
fn a_state_allows_the_tokens_its_dfa_can_read() {
    let (pieces, added, stops, n) = vocab();
    let t = tables(&[compile(r#""yes" | "no""#).unwrap()], &pieces, &added, &stops, n);
    let s = t.starts[0];
    assert!(t.allows(s, id(&pieces, "y")));
    assert!(t.allows(s, id(&pieces, "ye")));
    assert!(t.allows(s, id(&pieces, "yes")));
    assert!(t.allows(s, id(&pieces, "no")));
    assert!(!t.allows(s, id(&pieces, "Ġyes")));
    assert!(!t.allows(s, id(&pieces, "yesno")));
    assert!(!t.allows(s, id(&pieces, "a")));
    // The reply cannot end before the grammar does.
    assert!(!t.allows(s, stops[0] as usize));
}

#[test]
fn an_accepting_state_allows_only_what_ends_or_goes_on() {
    let (pieces, added, stops, n) = vocab();
    let t = tables(&[compile(r#""yes" | "no""#).unwrap()], &pieces, &added, &stops, n);
    let s = t.after(t.starts[0], id(&pieces, "ye"));
    assert!(t.allows(s, id(&pieces, "s")));
    assert!(!t.allows(s, stops[0] as usize));
    let done = t.after(s, id(&pieces, "s"));
    assert!(t.accepting[done as usize]);
    assert!(t.allows(done, stops[0] as usize));
    // The reply may end here, so the model picks freely, and what the grammar
    // does not read ends it.
    assert!(t.allows(done, id(&pieces, "s")) && t.ends(done, id(&pieces, "s")));
    assert!(t.ends(done, stops[0] as usize), "a special token writes no text");
    assert!(!t.ends(s, id(&pieces, "s")), "the grammar goes on with it");
    assert_eq!(t.after(t.starts[0], id(&pieces, "yes")), done);
}

#[test]
fn an_added_token_never_writes_grammar_text() {
    let (pieces, added, stops, n) = vocab();
    let t = tables(&[compile("[^x]*").unwrap()], &pieces, &added, &stops, n);
    let s = t.starts[0];
    assert!(t.allows(s, stops[0] as usize), "it ends the reply, which accepts here");
    let t = tables(&[compile(r#""<|end|>""#).unwrap()], &pieces, &added, &stops, n);
    assert!(!t.allows(t.starts[0], stops[0] as usize));
}

#[test]
fn half_a_char_is_allowed_and_finished_by_the_next_token() {
    let (pieces, added, stops, n) = vocab();
    let t = tables(&[compile(r#""é""#).unwrap()], &pieces, &added, &stops, n);
    let s = t.starts[0];
    let first = id(&pieces, &crate::infer::scripted::byte_alphabet()[0xC3].to_string());
    assert!(t.allows(s, first));
    let mid = t.after(s, first);
    assert!(t.allows(mid, 0xA9));
    assert!(t.accepting[t.after(mid, 0xA9) as usize]);
}

#[test]
fn several_grammars_share_the_dead_state_and_keep_their_own_starts() {
    let (pieces, added, stops, n) = vocab();
    let dfas = [compile(r#""yes""#).unwrap(), compile(r#""no""#).unwrap()];
    let t = tables(&dfas, &pieces, &added, &stops, n);
    assert_eq!(t.starts.len(), 2);
    assert!(t.allows(t.starts[0], id(&pieces, "yes")));
    assert!(!t.allows(t.starts[0], id(&pieces, "no")));
    assert!(t.allows(t.starts[1], id(&pieces, "no")));
    assert!(!t.allows(t.starts[1], id(&pieces, "yes")));
    assert_eq!(t.after(t.starts[0], id(&pieces, "no")), DEAD);
    assert!(t.accepting.len() == t.mask_of.len() && t.next.len() == t.accepting.len() * 256);
}

#[test]
fn equal_masks_are_kept_once() {
    let (pieces, added, stops, n) = vocab();
    let t = tables(&[compile("[a-z]{4}").unwrap()], &pieces, &added, &stops, n);
    // The dead state, three states that allow the same letters, and the last
    // letter's state, which also allows a few merged pieces less.
    assert!(t.masks.len() / t.words < t.mask_of.len(), "{} masks", t.masks.len() / t.words);
}

#[test]
fn no_grammars_give_empty_tables() {
    let (pieces, added, stops, n) = vocab();
    assert_eq!(tables(&[], &pieces, &added, &stops, n), GrammarTables::default());
}
