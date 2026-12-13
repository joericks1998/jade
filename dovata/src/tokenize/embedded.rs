//! Author: Joe Ricks
//! File: src/tokenize/embedded.rs
//! Description: Rebuilds a model's `tokenizer.json` from the tokenizer its GGUF carries,
//! so a GGUF on disk needs no Hugging Face file beside it.

use std::path::{Path, PathBuf};

use serde_json::{json, Value as Json};

use crate::gguf::Gguf;

use super::{gguf_token_types, gguf_tokens, sha256_hex, TokenizeError, KEY_MODEL};

/// The GGUF key naming the pre-tokenizer, such as `qwen2` or `llama-bpe`.
const KEY_PRE: &str = "tokenizer.ggml.pre";
/// The GGUF key holding the BPE merges, one `"left right"` string per merge.
const KEY_MERGES: &str = "tokenizer.ggml.merges";
/// The GGUF key saying whether a sequence starts with BOS.
const KEY_ADD_BOS: &str = "tokenizer.ggml.add_bos_token";
/// The GGUF key holding the BOS token's id.
const KEY_BOS: &str = "tokenizer.ggml.bos_token_id";

/// `tokenizer.ggml.token_type` values, from gguf-py's `TokenType`.
const TYPE_NORMAL: u64 = 1;
const TYPE_UNKNOWN: u64 = 2;
const TYPE_CONTROL: u64 = 3;
const TYPE_USER_DEFINED: u64 = 4;
const TYPE_BYTE: u64 = 6;

/// Qwen 2's split, as its `tokenizer.json` and llama.cpp's `qwen2` have it.
const QWEN2_REGEX: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
/// Llama 3's split: Qwen 2's, with numbers in runs of up to three digits.
const LLAMA3_REGEX: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
/// The split of Mistral's Tekken tokenizers, which Nemotron 3 uses too: words end where
/// their case changes, and numbers are single digits.
const TEKKEN_REGEX: &str = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// Purpose: This struct holds the parts of a `tokenizer.json` that depend on the GGUF's
/// pre-tokenizer kind rather than on its vocabulary.
struct PreTokenizer {
    /// The `normalizer`, or JSON null.
    normalizer: Json,
    /// The `pre_tokenizer`.
    pre_tokenizer: Json,
    /// BPE's `ignore_merges`: a word that is already a token is not split into merges.
    ignore_merges: bool,
    /// Whether a sequence starts with BOS when the GGUF does not say.
    add_bos: bool,
}

/// Purpose: This function gives the pre-tokenizer for one value of
/// `tokenizer.ggml.pre`, matching the Hugging Face files llama.cpp's converter reads.
///
/// Inputs:
/// - `pre`: the GGUF's `tokenizer.ggml.pre`.
///
/// Outputs: the [`PreTokenizer`], or `None` for a kind dovata cannot rebuild yet.
fn pre_tokenizer_for(
    pre: &str,
) -> Option<PreTokenizer>
{
    let split = |regex: &str| json!({ "type": "Split", "pattern": { "Regex": regex }, "behavior": "Isolated", "invert": false });
    let byte_level = |use_regex: bool| json!({ "type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": use_regex });
    match pre {
        "qwen2" => Some(PreTokenizer {
            normalizer: json!({ "type": "NFC" }),
            pre_tokenizer: json!({ "type": "Sequence", "pretokenizers": [split(QWEN2_REGEX), byte_level(false)] }),
            ignore_merges: false,
            add_bos: false,
        }),
        "llama-bpe" | "llama3" | "llama-v3" => Some(PreTokenizer {
            normalizer: Json::Null,
            pre_tokenizer: json!({ "type": "Sequence", "pretokenizers": [split(LLAMA3_REGEX), byte_level(false)] }),
            ignore_merges: true,
            add_bos: true,
        }),
        "tekken" | "pixtral" => Some(PreTokenizer {
            normalizer: Json::Null,
            pre_tokenizer: json!({ "type": "Sequence", "pretokenizers": [split(TEKKEN_REGEX), byte_level(false)] }),
            ignore_merges: true,
            add_bos: true,
        }),
        "gpt-2" => Some(PreTokenizer { normalizer: Json::Null, pre_tokenizer: byte_level(true), ignore_merges: false, add_bos: false }),
        "smollm" => Some(PreTokenizer {
            normalizer: Json::Null,
            pre_tokenizer: json!({ "type": "Sequence", "pretokenizers": [{ "type": "Digits", "individual_digits": true }, byte_level(true)] }),
            ignore_merges: false,
            add_bos: false,
        }),
        _ => None,
    }
}

/// Purpose: This function rebuilds a `tokenizer.json` from a GGUF's tokenizer metadata.
///
/// Inputs:
/// - `gguf`: the parsed GGUF header.
///
/// Outputs: the JSON text, or [`TokenizeError::Unreadable`] saying why the GGUF's
/// tokenizer cannot be rebuilt. Only byte-level BPE (`gpt2`) with a pre-tokenizer
/// [`pre_tokenizer_for`] knows is rebuilt, since a wrong split raises no error and the
/// model just reads the wrong tokens. Its keys are sorted, so the same GGUF always gives
/// the same text and the same hash.
pub fn from_gguf(
    gguf: &Gguf,
) -> Result<String, TokenizeError>
{
    let kind = gguf.string(KEY_MODEL).unwrap_or("none");
    if kind != "gpt2" {
        return Err(TokenizeError::Unreadable(format!("its tokenizer is {kind:?}, and dovata rebuilds byte-level BPE (gpt2) only")));
    }
    let pre_name = gguf.string(KEY_PRE).unwrap_or("none");
    let pre = pre_tokenizer_for(pre_name).ok_or_else(|| TokenizeError::Unreadable(format!("its pre-tokenizer {pre_name:?} is not one dovata knows")))?;
    let tokens = gguf_tokens(gguf)?;
    let types = gguf_token_types(gguf).ok_or_else(|| TokenizeError::Unreadable(format!("{} is absent", super::KEY_TOKEN_TYPE)))?;
    if types.len() != tokens.len() {
        return Err(TokenizeError::Unreadable(format!("it has {} tokens and {} token types", tokens.len(), types.len())));
    }
    let merges: Vec<&str> = match gguf.get(KEY_MERGES) {
        Some(crate::gguf::Value::Array(items)) => items.iter().filter_map(crate::gguf::Value::as_str).collect(),
        _ => return Err(TokenizeError::Unreadable(format!("{KEY_MERGES} is absent"))),
    };

    let mut vocab = serde_json::Map::new();
    let mut added = Vec::new();
    for (id, (text, kind)) in tokens.iter().zip(&types).enumerate() {
        // Every special or user-defined token is in the vocabulary as well as in
        // `added_tokens`, as GPT-2's own file has them: the Hugging Face library gives an
        // added token that is not in the vocabulary a new id.
        match *kind {
            TYPE_NORMAL | TYPE_BYTE => {
                vocab.insert((*text).to_owned(), json!(id));
            }
            TYPE_UNKNOWN | TYPE_CONTROL | TYPE_USER_DEFINED => {
                vocab.insert((*text).to_owned(), json!(id));
                let special = *kind != TYPE_USER_DEFINED;
                added.push(json!({ "id": id, "content": text, "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": special }));
            }
            // Unused entries are the padding a converter appends; the vocabulary check
            // accepts an id the tokenizer lacks when the GGUF marks it so.
            _ => {}
        }
    }

    let add_bos = match gguf.get(KEY_ADD_BOS) {
        Some(crate::gguf::Value::Bool(b)) => *b,
        _ => pre.add_bos,
    };
    let bos_id = gguf.u64(KEY_BOS);
    let bos_text = bos_id.and_then(|id| tokens.get(id as usize).copied());
    let post_processor = match (bos_id, bos_text) {
        (Some(bos_id), Some(bos)) if add_bos => {
            json!({
                "type": "TemplateProcessing",
                "single": [{ "SpecialToken": { "id": bos, "type_id": 0 } }, { "Sequence": { "id": "A", "type_id": 0 } }],
                "pair": [{ "SpecialToken": { "id": bos, "type_id": 0 } }, { "Sequence": { "id": "A", "type_id": 0 } }, { "SpecialToken": { "id": bos, "type_id": 1 } }, { "Sequence": { "id": "B", "type_id": 1 } }],
                "special_tokens": { bos: { "id": bos, "ids": [bos_id], "tokens": [bos] } }
            })
        }
        _ => json!({ "type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false }),
    };

    let definition = json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": added,
        "normalizer": pre.normalizer,
        "pre_tokenizer": pre.pre_tokenizer,
        "post_processor": post_processor,
        "decoder": { "type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false },
        "model": {
            "type": "BPE",
            "dropout": null,
            "unk_token": null,
            "continuing_subword_prefix": null,
            "end_of_word_suffix": null,
            "fuse_unk": false,
            "byte_fallback": false,
            "ignore_merges": pre.ignore_merges,
            "vocab": vocab,
            "merges": merges
        }
    });
    Ok(definition.to_string())
}

/// Purpose: This function saves a rebuilt `tokenizer.json` under its hash, so the path
/// can travel to the dovata process like any other tokenizer file.
///
/// Inputs:
/// - `definition`: the JSON text from [`from_gguf`].
/// - `dir`: the directory to save it in, such as `~/.dovata/tokenizers`.
///
/// Outputs: the file's path, or [`TokenizeError::Unreadable`] when it cannot be written.
/// A file already there under the same hash is kept, since its text is the same.
pub fn save(
    definition: &str,
    dir: &Path,
) -> Result<PathBuf, TokenizeError>
{
    let path = dir.join(format!("{}.json", sha256_hex(definition)));
    if path.is_file() {
        return Ok(path);
    }
    let fail = |e: std::io::Error| TokenizeError::Unreadable(format!("cannot save the GGUF's tokenizer to {}: {e}", path.display()));
    std::fs::create_dir_all(dir).map_err(fail)?;
    // Written beside it and renamed, so a second dovata saving the same file at the same
    // time never reads half of it.
    let partial = dir.join(format!(".{}.{}", sha256_hex(definition), std::process::id()));
    std::fs::write(&partial, definition).map_err(fail)?;
    std::fs::rename(&partial, &path).map_err(fail)?;
    Ok(path)
}

/// Purpose: This function gives the directory rebuilt tokenizers are saved in.
///
/// Inputs: none; it reads `HOME`.
///
/// Outputs: `~/.dovata/tokenizers`, or `None` when `HOME` is not set.
pub fn default_dir() -> Option<PathBuf>
{
    std::env::var_os("HOME").filter(|h| !h.is_empty()).map(|h| PathBuf::from(h).join(".dovata").join("tokenizers"))
}
