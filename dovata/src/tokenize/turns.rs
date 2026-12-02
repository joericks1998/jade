//! Author: Joe Ricks
//! File: src/tokenize/turns.rs
//! Description: A model's turn format, as its tokenizer plan records it. Found by
//! `template::turns` when the `template` feature is on.

use serde::{Deserialize, Serialize};

/// Purpose: This struct holds the fixed text a model's turns are made of, which Jade's
/// `promptkit` joins prompts from at run time without a template engine.
///
/// A turn of role `r` with content `c` is `prefix(r) + c + suffix(r)`, and a prompt is
/// `bos`, `implicit` when it has no system turn, its turns, then the assistant's
/// opening. Found by rendering the template
/// with marker messages and checked by rendering real conversations both ways.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TurnFormat {
    /// What starts every prompt, such as Llama 3's `<|begin_of_text|>`; empty for Qwen.
    pub bos: String,
    /// What the template puts before the first turn when the prompt has no system
    /// turn: SmolLM2's default system prompt, say. Empty for most models.
    pub implicit: String,
    /// What comes before and after a system turn's content.
    pub system: (String, String),
    /// What comes before and after a user turn's content.
    pub user: (String, String),
    /// What comes before and after a finished assistant turn's content.
    pub assistant: (String, String),
    /// The assistant's opening, which a prompt ends with so the model's next tokens are
    /// its reply, with thinking off.
    pub open: String,
    /// The same, with thinking on; equal to `open` for a model that does not think.
    pub open_think: String,
    /// The text that ends the model's turn, such as `<|im_end|>`.
    pub end: String,
    /// The tags around the model's thinking, such as `<think>` and `</think>`, or empty.
    pub think: (String, String),
}

/// Purpose: This enum says whether a model's chat template reduces to a turn format.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum Turns {
    /// The GGUF has no chat template.
    #[default]
    None,
    /// The template is the same fixed text around every turn.
    Fixed(TurnFormat),
    /// The template does more than wrap turns, so `promptkit` refuses the model: why.
    Unsupported(String),
}

impl Turns {
    /// Purpose: This function says whether no turn format was recorded.
    pub fn is_none(&self) -> bool
    {
        matches!(self, Turns::None)
    }
}
