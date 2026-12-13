//! A model's vocabulary as finished tables, written into the program as they
//! are, so a program builds nothing when it starts and its prelude works on
//! token ids, never on the pieces' text.
//!
//! - *A byte's first token:* a table of 256 ids, by the byte.
//! - *A pair's merge:* a hash table from two ids to the merge's rank, and a
//!   table from a rank to the id the pair becomes. Byte pair encoding is these
//!   two lookups, over and over.
//! - *A token's bytes:* every token's bytes in one run, and where each ends.
//!
//! A symbol a merge makes that is no token's piece gets an id past every
//! token's: a later merge may still take it, and one left at the end of a word
//! is dropped.

use std::collections::HashMap;

/// The bits a key gives each of a pair's ids, and a rank: a table's word holds
/// the key, then the rank.
pub const ID_BITS: u32 = 21;
pub const RANK_BITS: u32 = 64 - 2 * ID_BITS;

/// The word of an empty place in the hash table. No pair has it: its ids would
/// be the largest the key holds, which [`Vocabulary::build`] refuses.
pub const EMPTY: u64 = u64::MAX;

/// What a key is multiplied by for its place, the top bits of the product.
pub const HASH: u64 = 0x9E37_79B9_7F4A_7C15;

/// Purpose: This struct holds a model's vocabulary; see the module.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Vocabulary {
    /// The id of each byte's own token, or one past `tokens` for a byte with none.
    pub first: Vec<u32>,
    /// The hash table, a power of two long and at most three quarters full. A pair whose
    /// place is taken is in the next free one after it, around the end.
    pub pairs: Vec<u64>,
    /// The id each merge makes, by its rank.
    pub merged: Vec<u32>,
    /// Every token's bytes, and where each token's end.
    pub bytes: Vec<u8>,
    pub ends: Vec<u32>,
    /// How many tokens there are; an id from here on is no token's.
    pub tokens: u32,
}

/// Purpose: This function gives the place a pair's search starts in a table of
/// `1 << bits` words.
pub fn place(key: u64, bits: u32) -> usize {
    (key.wrapping_mul(HASH) >> (64 - bits)) as usize
}

impl Vocabulary {
    /// Purpose: This function builds the tables.
    ///
    /// Inputs:
    /// - `pieces`: the token pieces in id order, one per line, in the byte
    ///   alphabet but for the added tokens, which are text.
    /// - `merges`: the merges in rank order, `a b` per line.
    /// - `added`: the added tokens, `id text` per line.
    ///
    /// Outputs: the tables, or why they cannot hold the vocabulary.
    pub fn build(pieces: &str, merges: &str, added: &str) -> Result<Self, String> {
        let pieces: Vec<&str> = pieces.strip_suffix('\n').unwrap_or(pieces).split('\n').collect();
        let alphabet = super::scripted::byte_alphabet();
        let byte_of: HashMap<char, u8> =
            alphabet.iter().enumerate().map(|(b, c)| (*c, b as u8)).collect();
        let texts: Vec<&str> =
            added.lines().filter_map(|l| l.split_once(' ')).map(|(_, text)| text).collect();
        // The first token of each piece; a later token of the same piece is
        // never what text encodes to.
        let mut ids: HashMap<String, u32> = HashMap::with_capacity(pieces.len() * 2);
        for (id, piece) in pieces.iter().enumerate() {
            if !piece.is_empty() {
                ids.entry(piece.to_string()).or_insert(id as u32);
            }
        }
        let tokens = pieces.len() as u32;
        let mut next = tokens;
        let mut id_of = |piece: &str| {
            *ids.entry(piece.to_string()).or_insert_with(|| {
                next += 1;
                next - 1
            })
        };
        let first = alphabet.iter().map(|c| id_of(&c.to_string())).collect();
        let mut merged = Vec::new();
        // The last rank of a pair written twice is the one that counts.
        let mut ranks: HashMap<u64, u64> = HashMap::new();
        for line in merges.lines() {
            let rank = merged.len() as u64;
            let Some((a, b)) = line.split_once(' ') else {
                merged.push(0);
                continue;
            };
            let key = (u64::from(id_of(a)) << ID_BITS) | u64::from(id_of(b));
            merged.push(id_of(&format!("{a}{b}")));
            ranks.insert(key, rank);
        }
        if next >= (1 << ID_BITS) - 1 || merged.len() >= 1 << RANK_BITS {
            return Err(format!(
                "its tokenizer has {next} symbols and {} merges, more than a program's tables hold",
                merged.len()
            ));
        }
        let mut pairs = vec![EMPTY; (ranks.len() * 4 / 3 + 1).next_power_of_two().max(2)];
        let bits = pairs.len().trailing_zeros();
        // In rank order, so the same vocabulary always gives the same table.
        let mut entries: Vec<(u64, u64)> = ranks.into_iter().map(|(k, r)| (r, k)).collect();
        entries.sort_unstable();
        for (rank, key) in entries {
            let mut at = place(key, bits);
            while pairs[at] != EMPTY {
                at = (at + 1) % pairs.len();
            }
            pairs[at] = (key << RANK_BITS) | rank;
        }
        let mut bytes = Vec::new();
        let mut ends = Vec::with_capacity(pieces.len());
        for piece in &pieces {
            if texts.contains(piece) {
                bytes.extend(piece.bytes());
            } else {
                bytes.extend(piece.chars().filter_map(|c| byte_of.get(&c)));
            }
            ends.push(bytes.len() as u32);
        }
        Ok(Vocabulary { first, pairs, merged, bytes, ends, tokens })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Purpose: This function looks a pair up as the program does.
    fn find(v: &Vocabulary, a: u32, b: u32) -> Option<(u64, u32)> {
        let key = (u64::from(a) << ID_BITS) | u64::from(b);
        let mut at = place(key, v.pairs.len().trailing_zeros());
        while v.pairs[at] != EMPTY {
            if v.pairs[at] >> RANK_BITS == key {
                let rank = v.pairs[at] & ((1 << RANK_BITS) - 1);
                return Some((rank, v.merged[rank as usize]));
            }
            at = (at + 1) % v.pairs.len();
        }
        None
    }

    #[test]
    fn every_merge_is_found_and_no_other_pair() {
        // Pieces 0 to 99 and a merge of each with the next.
        let pieces: Vec<String> = (0..100).map(|i| format!("p{i}")).collect();
        let merges: Vec<String> = (0..99).map(|i| format!("p{i} p{}", i + 1)).collect();
        let v = Vocabulary::build(&pieces.join("\n"), &merges.join("\n"), "").unwrap();
        for a in 0..100 {
            for b in 0..100 {
                let want = (b == a + 1).then_some(u64::from(a));
                assert_eq!(find(&v, a, b).map(|(rank, _)| rank), want, "{a} {b}");
            }
        }
        assert!(v.pairs.contains(&EMPTY), "a search for a pair not there ends");
    }

    #[test]
    fn a_merge_makes_its_token_or_an_id_past_them() {
        let v = Vocabulary::build("a\nb\nab\nc\nabxc", "a b\nab x\nabx c\n", "").unwrap();
        assert_eq!(v.tokens, 5);
        assert_eq!(find(&v, 0, 1), Some((0, 2)));
        // `x` and `abx` are no tokens, and `abx c` still makes one.
        let x = v.first[b'x' as usize];
        assert!(x >= v.tokens);
        let (rank, abx) = find(&v, 2, x).unwrap();
        assert!(rank == 1 && abx >= v.tokens);
        assert_eq!(find(&v, abx, 3), Some((2, 4)));
    }

    #[test]
    fn the_first_of_two_tokens_and_the_last_of_two_ranks_count() {
        let v = Vocabulary::build("a\nb\na\nab", "a b\nb a\na b", "").unwrap();
        assert_eq!(v.first[b'a' as usize], 0);
        assert_eq!(find(&v, 0, 1), Some((2, 3)));
    }

    #[test]
    fn a_tokens_bytes_are_its_alphabets_and_an_added_ones_its_text() {
        // `Ġ` is a space in the byte alphabet, and itself in an added token.
        let v = Vocabulary::build("Ġhi\n\n<Ġ>", "", "2 <Ġ>").unwrap();
        assert_eq!(v.ends, vec![3, 3, 7]);
        assert_eq!(&v.bytes[..3], b" hi");
        assert_eq!(&v.bytes[3..], "<Ġ>".as_bytes());
    }
}
