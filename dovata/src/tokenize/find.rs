//! Author: Joe Ricks
//! File: src/tokenize/find.rs
//! Description: Finds a model's `tokenizer.json`: beside the model file, rebuilt from the
//! GGUF's own tokenizer, in the model's Hub repo, or in the repo of the model it was
//! converted from.

use std::path::{Path, PathBuf};

use crate::gguf::Gguf;
use crate::hf_hub::{self, FetchOptions, Origin};

use super::{embedded, TokenizeError, KEY_BASE_URL};

/// The file name a Hugging Face tokenizer is saved under.
pub const TOKENIZER_JSON: &str = "tokenizer.json";

/// The Hub a base model is fetched from when the model itself came from disk.
const DEFAULT_ENDPOINT: &str = "https://huggingface.co";

/// Purpose: This function finds a model's `tokenizer.json`.
///
/// Inputs:
/// - `first_part`: the model's first part file.
/// - `gguf`: its parsed GGUF header.
/// - `origin`: the Hub repo the model came from, or `None` for a model on disk.
/// - `opts`: the Hugging Face cache directory and access token.
///
/// Outputs: the file's path, or a [`TokenizeError`] naming every place looked. The
/// places, in order:
/// 1. `tokenizer.json` in the model file's own directory;
/// 2. for a model on disk, the GGUF's own tokenizer, rebuilt by
///    [`embedded::from_gguf`] and saved in `~/.dovata/tokenizers`;
/// 3. the model's Hub repo;
/// 4. the base model's repo, which the GGUF header names in
///    `general.base_model.0.repo_url`, or else the model repo's card in `base_model`.
///    GGUF repos rarely carry a `tokenizer.json`, so this is the usual source for a
///    model from the Hub;
/// 5. for a model from the Hub, the GGUF's own tokenizer, as in step 2.
///
/// What is found is not checked here; [`super::describe`] checks it against the GGUF's
/// vocabulary, which is what makes the base model's file safe to use.
pub fn find(
    first_part: &Path,
    gguf: &Gguf,
    origin: Option<&Origin>,
    opts: &FetchOptions,
) -> Result<PathBuf, TokenizeError>
{
    let mut tried = Vec::new();
    if let Some(beside) = first_part.parent().map(|d| d.join(TOKENIZER_JSON)) {
        if beside.is_file() {
            return Ok(beside);
        }
        tried.push(format!("beside the model, at {}", beside.display()));
    }
    if origin.is_none() {
        if let Some(p) = rebuild(gguf, &mut tried)? {
            return Ok(p);
        }
    }
    if let Some(o) = origin {
        if let Some(p) = fetch(o, TOKENIZER_JSON, opts)? {
            return Ok(p);
        }
        tried.push(format!("in the repo {}", o.repo));
    }
    let mut base = gguf.string(KEY_BASE_URL).and_then(hf_hub::repo_from_url);
    if base.is_none() {
        if let Some(o) = origin {
            if let Some(card) = fetch(o, "README.md", opts)? {
                base = std::fs::read_to_string(card).ok().and_then(|t| hf_hub::card_base_model(&t));
            }
        }
    }
    if let Some(repo) = base {
        let endpoint = origin.map_or_else(|| DEFAULT_ENDPOINT.to_owned(), |o| o.endpoint.clone());
        let b = Origin { endpoint, repo, revision: None };
        if let Some(p) = fetch(&b, TOKENIZER_JSON, opts)? {
            return Ok(p);
        }
        tried.push(format!("in the base model's repo {}", b.repo));
    } else {
        tried.push("for a base model, but neither the GGUF nor a Hub repo's card names one".into());
    }
    if origin.is_some() {
        if let Some(p) = rebuild(gguf, &mut tried)? {
            return Ok(p);
        }
    }
    Err(TokenizeError::NotFound(format!("found no tokenizer.json for the model; looked {}. Give one with --tokenizer FILE, or add the model by its Hugging Face link", tried.join("; "))))
}

/// Purpose: This function rebuilds the GGUF's own tokenizer as a `tokenizer.json` and
/// saves it.
///
/// Inputs:
/// - `gguf`: the parsed GGUF header.
/// - `tried`: the places looked so far, which gets why the GGUF's tokenizer cannot be
///   rebuilt.
///
/// Outputs: the saved file's path, `None` when the GGUF's tokenizer cannot be rebuilt,
/// or a [`TokenizeError`] when it can be but cannot be saved.
fn rebuild(
    gguf: &Gguf,
    tried: &mut Vec<String>,
) -> Result<Option<PathBuf>, TokenizeError>
{
    let definition = match embedded::from_gguf(gguf) {
        Ok(d) => d,
        Err(e) => {
            tried.push(format!("in the GGUF itself, but {e}"));
            return Ok(None);
        }
    };
    let Some(dir) = embedded::default_dir() else {
        tried.push("in the GGUF itself, but HOME is not set, so there is no ~/.dovata/tokenizers to save it in".into());
        return Ok(None);
    };
    embedded::save(&definition, &dir).map(Some)
}

/// Purpose: This function fetches one file from a Hub repo.
///
/// Inputs:
/// - `o`: the repo.
/// - `file`: the file's name in the repo.
/// - `opts`: the Hugging Face cache directory and access token.
///
/// Outputs: the file's path, `None` when the repo has no such file, or a
/// [`TokenizeError::Fetch`] naming the file and repo.
fn fetch(
    o: &Origin,
    file: &str,
    opts: &FetchOptions,
) -> Result<Option<PathBuf>, TokenizeError>
{
    hf_hub::fetch_file(o, file, opts).map_err(|e| TokenizeError::Fetch(format!("cannot fetch {file} from {}: {e}", o.repo)))
}
