//! The key a model's saved prompts are kept under (design/dovata-saved-prompts.md).
//!
//! What a program saves is right only for the model and the arithmetic that
//! worked it out, so both are in the key, and it names the folder they are in.

use std::io::{Read, Seek, SeekFrom};

use sha2::{Digest, Sha256};

use super::plan::{Gpu, InferPlan};

/// The shape of the saved files, to change whenever it does.
const FORMAT: &str = "jade saved prompts 1";

/// Where a program's folder goes when not beside it, which `jade run` says since
/// it deletes the program's own.
pub const FOLDER_ENV: &str = "JADE_PROMPT_CACHE";

/// How many pieces of each model file the key reads, and their bytes.
const SAMPLES: u64 = 64;
const SAMPLE_BYTES: u64 = 64 * 1024;

/// Purpose: This function gives the key of a model's saved prompts: a hash of
/// its files' headers and sizes, of pieces of their weights, since two models
/// tuned from one can have the same header, of the KV cache's shape, and of
/// jade's version, since a kernel that changes changes how a prompt rounds.
///
/// Inputs:
/// - `plan`: the model's plan.
///
/// Outputs: the key, or a message when a file cannot be read or the GPU's
/// programs cannot save prompts yet.
pub fn model_key(plan: &InferPlan) -> Result<[u8; 32], String> {
    if plan.gpu == Gpu::Apple {
        return Err("jade.toml's [model] save_prompts does not work on Apple's GPU yet".into());
    }
    if plan.gpu == Gpu::Nvidia && plan.cache.is_empty() {
        return Err(format!(
            "jade.toml's [model] save_prompts: {}'s KV cache cannot be saved",
            plan.model
        ));
    }
    let mut h = Sha256::new();
    let mut part = |text: String| {
        h.update((text.len() as u64).to_le_bytes());
        h.update(text);
    };
    part(FORMAT.into());
    part(env!("CARGO_PKG_VERSION").into());
    part(format!("{} {}", plan.model, plan.page));
    for t in &plan.cache {
        part(format!("kv {}", t.row));
    }
    for (_, row) in &plan.state_tensors {
        part(format!("state {row}"));
    }
    for (path, identity) in &plan.files {
        part(identity.clone());
        let pieces = sample(path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
        part(pieces.iter().map(|b| format!("{b:02x}")).collect());
    }
    Ok(h.finalize().into())
}

/// Purpose: This function hashes [`SAMPLES`] pieces of a file, spread evenly
/// from its start to its end.
fn sample(path: &std::path::Path) -> std::io::Result<[u8; 32]> {
    let mut file = std::fs::File::open(path)?;
    let last = file.metadata()?.len().saturating_sub(SAMPLE_BYTES);
    let mut h = Sha256::new();
    for i in 0..SAMPLES {
        file.seek(SeekFrom::Start(last * i / (SAMPLES - 1)))?;
        let mut piece = Vec::new();
        file.by_ref().take(SAMPLE_BYTES).read_to_end(&mut piece)?;
        h.update(piece);
    }
    Ok(h.finalize().into())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_changed_weight_changes_the_sample() {
        let path = std::env::temp_dir().join(format!("jade-saved-{}", std::process::id()));
        let mut bytes = vec![7u8; 9 << 20];
        std::fs::write(&path, &bytes).unwrap();
        let before = sample(&path).unwrap();
        assert_eq!(before, sample(&path).unwrap());
        // The last piece reaches the file's last byte.
        *bytes.last_mut().unwrap() = 8;
        std::fs::write(&path, &bytes).unwrap();
        let after = sample(&path).unwrap();
        std::fs::remove_file(&path).unwrap();
        assert_ne!(before, after);
    }

    #[test]
    fn the_key_says_the_model_and_the_page() {
        let plan = super::super::scripted::plan("a").unwrap();
        let key = model_key(&plan).unwrap();
        assert_eq!(key, model_key(&plan).unwrap());
        let other = super::super::scripted::plan("b").unwrap();
        assert_ne!(key, model_key(&other).unwrap());
        let paged = InferPlan { page: 64, ..plan };
        assert_ne!(key, model_key(&paged).unwrap());
    }
}
