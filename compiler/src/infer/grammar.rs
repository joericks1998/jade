//! A program's grammars as token tables for one model: what `?p |> G` needs
//! to keep the model's reply inside `G`, one token at a time.
//!
//! The grammars' DFAs (`src/gbnf/`) are joined into one, with one dead state
//! shared at 0, so a grammar state is one number across all of them. For each
//! state, a mask says which tokens may come next: a token whose bytes the DFA
//! can read from the state. Equal masks are kept once. After the model picks a
//! token, the program walks the DFA over the token's bytes for the next state,
//! so no table of every token's next state is needed.
//!
//! Where a reply may end, the model picks freely, and a pick the grammar does
//! not read ends the reply. The model rarely writes the token that ends a reply
//! to a bare prompt; after `7` it wants a line break. Were only digits and that
//! token allowed, the next digit would win, and so on to the grammar's last.

use crate::gbnf::{DEAD, Dfa};

/// Everything the program carries to constrain replies on one model.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct GrammarTables {
    /// The joined DFA: `next[state * 256 + byte]`, with state 0 dead.
    pub next: Vec<u32>,
    /// Whether the reply may end in each state.
    pub accepting: Vec<bool>,
    /// Each grammar's start state, by id.
    pub starts: Vec<u32>,
    /// The words of one mask, `n_vocab` bits rounded up to 32.
    pub words: usize,
    /// The distinct masks, `words` each: bit `t % 32` of word `t / 32` allows
    /// token `t`.
    pub masks: Vec<u32>,
    /// Each state's mask, by its place in `masks`.
    pub mask_of: Vec<u32>,
    /// Each token's bytes: token `t`'s are `token_bytes[token_at[t]..token_at[t + 1]]`.
    /// A token that writes no text of the grammar's, such as an added token,
    /// has none.
    pub token_at: Vec<u32>,
    pub token_bytes: Vec<u8>,
}

impl GrammarTables {
    /// Purpose: This function says whether a state's mask allows a token.
    pub fn allows(&self, state: u32, token: usize) -> bool {
        let row = self.mask_of[state as usize] as usize * self.words;
        self.masks[row + token / 32] & (1 << (token % 32)) != 0
    }

    /// Purpose: This function says whether a token ends a reply in a state, as
    /// the program works it out: it has no bytes of text, as a special token has
    /// none, or the grammar does not read them.
    pub fn ends(&self, state: u32, token: usize) -> bool {
        self.token_at[token] == self.token_at[token + 1] || self.after(state, token) == DEAD
    }

    /// Purpose: This function gives the state after a token, as the program
    /// works it out: the DFA walked over the token's bytes.
    pub fn after(&self, state: u32, token: usize) -> u32 {
        let bytes =
            &self.token_bytes[self.token_at[token] as usize..self.token_at[token + 1] as usize];
        let mut s = state;
        for b in bytes {
            s = self.next[s as usize * 256 + *b as usize];
        }
        s
    }
}

/// Purpose: This function builds the token tables of a program's grammars for
/// one model.
///
/// Inputs:
/// - `dfas`: the grammars, by id.
/// - `pieces`: the model's token pieces, one per line in id order, each byte
///   written as byte-level BPE's alphabet writes it.
/// - `added`: the added tokens, `id text` per line, which no grammar's text
///   can be written with.
/// - `stops`: the tokens that end a reply.
/// - `n_vocab`: how many tokens the model's logits score.
///
/// Outputs: the tables; empty when there are no grammars.
pub fn tables(
    dfas: &[Dfa],
    pieces: &str,
    added: &str,
    stops: &[i64],
    n_vocab: usize,
) -> GrammarTables {
    if dfas.is_empty() {
        return GrammarTables::default();
    }
    let (next, accepting, starts) = join(dfas);
    let (token_at, token_bytes) = token_bytes(pieces, added, n_vocab);
    let words = n_vocab.div_ceil(32);
    let trie = Trie::new(&token_at, &token_bytes);
    let mut masks = Vec::new();
    let mut mask_of = Vec::with_capacity(accepting.len());
    let mut seen: std::collections::HashMap<Vec<u32>, u32> = std::collections::HashMap::new();
    for state in 0..accepting.len() as u32 {
        let mut mask = vec![0u32; words];
        if state != DEAD {
            trie.allow(&next, state, &mut mask);
        }
        // A grammar's first state keeps to the grammar, so a reply that may be
        // empty is so only when the model ends it.
        if accepting[state as usize] && !starts.contains(&state) {
            mask = (0..words).map(|w| !0 >> (32 - (n_vocab - w * 32).min(32))).collect();
        } else if accepting[state as usize] {
            for s in stops {
                let t = *s as usize;
                if t < n_vocab {
                    mask[t / 32] |= 1 << (t % 32);
                }
            }
        }
        let row = match seen.get(&mask) {
            Some(row) => *row,
            None => {
                let row = seen.len() as u32;
                masks.extend_from_slice(&mask);
                seen.insert(mask, row);
                row
            }
        };
        mask_of.push(row);
    }
    GrammarTables { next, accepting, starts, words, masks, mask_of, token_at, token_bytes }
}

/// Purpose: This function joins the grammars' DFAs into one, numbering each
/// grammar's states after the last's, with the dead state shared at 0.
///
/// Outputs: the joined transitions, whether each state accepts, and each
/// grammar's start state.
fn join(dfas: &[Dfa]) -> (Vec<u32>, Vec<bool>, Vec<u32>) {
    let mut next = vec![DEAD; 256];
    let mut accepting = vec![false];
    let mut starts = Vec::with_capacity(dfas.len());
    for dfa in dfas {
        // Local state s > 0 is global state base + s - 1.
        let base = accepting.len() as u32;
        for s in 1..dfa.states() {
            for b in 0..256 {
                let t = dfa.next[s * 256 + b];
                next.push(if t == DEAD { DEAD } else { base + t - 1 });
            }
            accepting.push(dfa.accepting[s]);
        }
        starts.push(base + dfa.start - 1);
    }
    (next, accepting, starts)
}

/// Purpose: This function turns the model's pieces into each token's bytes.
/// An added token, and a token past the pieces, gets none, so no grammar
/// allows it.
fn token_bytes(pieces: &str, added: &str, n_vocab: usize) -> (Vec<u32>, Vec<u8>) {
    let mut byte_of = std::collections::HashMap::new();
    for (b, c) in super::scripted::byte_alphabet().into_iter().enumerate() {
        byte_of.insert(c, b as u8);
    }
    let mut special = vec![false; n_vocab];
    for line in added.lines() {
        let id = line.split_once(' ').and_then(|(id, _)| id.parse::<usize>().ok());
        if let Some(id) = id.filter(|id| *id < n_vocab) {
            special[id] = true;
        }
    }
    let mut at = Vec::with_capacity(n_vocab + 1);
    let mut bytes = Vec::new();
    let mut lines = pieces.split('\n');
    for is_special in special {
        at.push(bytes.len() as u32);
        let piece = lines.next().unwrap_or("");
        if is_special {
            continue;
        }
        let start = bytes.len();
        for c in piece.chars() {
            match byte_of.get(&c) {
                Some(b) => bytes.push(*b),
                None => {
                    // Not byte-level BPE's alphabet: the token writes no
                    // text a grammar can check.
                    bytes.truncate(start);
                    break;
                }
            }
        }
    }
    at.push(bytes.len() as u32);
    (at, bytes)
}

/// Every token's bytes as a trie, so the tokens a DFA state allows are found
/// by walking only the prefixes the DFA can read.
struct Trie {
    /// Each node's children, `(byte, node)`.
    children: Vec<Vec<(u8, u32)>>,
    /// The tokens whose bytes end at each node.
    ends: Vec<Vec<u32>>,
}

impl Trie {
    fn new(token_at: &[u32], token_bytes: &[u8]) -> Trie {
        let mut trie = Trie { children: vec![Vec::new()], ends: vec![Vec::new()] };
        for t in 0..token_at.len() - 1 {
            let bytes = &token_bytes[token_at[t] as usize..token_at[t + 1] as usize];
            if bytes.is_empty() {
                continue;
            }
            let mut node = 0usize;
            for b in bytes {
                let found = trie.children[node].iter().find(|(c, _)| c == b).map(|(_, n)| *n);
                node = match found {
                    Some(n) => n as usize,
                    None => {
                        let n = trie.children.len();
                        trie.children.push(Vec::new());
                        trie.ends.push(Vec::new());
                        trie.children[node].push((*b, n as u32));
                        n
                    }
                };
            }
            trie.ends[node].push(t as u32);
        }
        trie
    }

    /// Purpose: This function sets the bit of every token the DFA can read
    /// whole from `state`.
    fn allow(&self, next: &[u32], state: u32, mask: &mut [u32]) {
        let mut stack = vec![(0u32, state)];
        while let Some((node, s)) = stack.pop() {
            for t in &self.ends[node as usize] {
                mask[*t as usize / 32] |= 1 << (*t % 32);
            }
            for (b, child) in &self.children[node as usize] {
                let to = next[s as usize * 256 + *b as usize];
                if to != DEAD {
                    stack.push((*child, to));
                }
            }
        }
    }
}

#[cfg(test)]
mod tests;
