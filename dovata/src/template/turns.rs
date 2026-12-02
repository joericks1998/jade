//! Author: Joe Ricks
//! File: src/template/turns.rs
//! Description: Finds the fixed text a model's chat template wraps each turn in.

use minijinja::{Value, context};

use super::{TEMPLATE_NAME, environment};
pub use crate::tokenize::{TurnFormat, Turns};

/// Characters no real message holds, so a rendering's markers are found where they are.
const MARK: &str = "\u{1}JADEMARK\u{1}";

/// Purpose: This function finds a template's turn format.
///
/// Inputs:
/// - `template`: the GGUF's `tokenizer.chat_template`.
/// - `bos`, `eos`: the BOS and EOS tokens' text, which templates read.
///
/// Outputs: the turn format, or why the template has none.
pub fn find(
    template: &str,
    bos: Option<&str>,
    eos: Option<&str>,
) -> Turns
{
    match derive(template, bos, eos) {
        Ok(f) => Turns::Fixed(f),
        Err(why) => Turns::Unsupported(why),
    }
}

/// Purpose: This function renders a conversation.
///
/// Inputs:
/// - `env_template`: the template.
/// - `messages`: (role, content) pairs.
/// - `open`: whether to add the assistant's opening.
/// - `think`: the template's `enable_thinking`.
///
/// Outputs: the prompt, or the template's error.
fn render(
    template: &str,
    bos: Option<&str>,
    eos: Option<&str>,
    messages: &[(&str, String)],
    open: bool,
    think: bool,
) -> Result<String, String>
{
    // A fixed clock, so a template that prints today's date renders the same each time.
    let now = std::time::UNIX_EPOCH + std::time::Duration::from_secs(1_767_225_600);
    let env = environment(template.to_owned(), Some(now)).map_err(|e| format!("the chat template does not compile: {e}"))?;
    let t = env.get_template(TEMPLATE_NAME).map_err(|e| e.to_string())?;
    let msgs: Vec<Value> = messages.iter().map(|(r, c)| context! { role => *r, content => c.as_str() }).collect();
    let ctx = context! {
        messages => msgs,
        add_generation_prompt => open,
        enable_thinking => think,
        tools => (),
        documents => (),
        bos_token => bos,
        eos_token => eos,
    };
    t.render(ctx).map_err(|e| format!("the chat template does not render: {e}"))
}

/// Purpose: This function splits a rendering around one marker.
fn around(
    text: &str,
    mark: &str,
) -> Result<(String, String), String>
{
    let mut it = text.splitn(2, mark);
    let before = it.next().unwrap_or_default().to_owned();
    let after = it.next().ok_or("the template drops a message's content")?.to_owned();
    if after.contains(mark) {
        return Err("the template prints a message's content twice".into());
    }
    Ok((before, after))
}

/// Purpose: This function works out the turn format, then checks it.
///
/// Every rendering starts with a system turn, since some templates (SmolLM2's) add a
/// default system prompt when there is none: that one is found apart, as `implicit`.
/// Suffixes come from where a rendering ends, and each prefix is the gap between two
/// markers less the suffix before it. The assistant's wrapping comes from a turn with
/// a user turn after it, since Qwen3 renders the last assistant turn differently.
fn derive(
    template: &str,
    bos: Option<&str>,
    eos: Option<&str>,
) -> Result<TurnFormat, String>
{
    let r = |m: &[(&str, String)], open: bool, think: bool| render(template, bos, eos, m, open, think);
    let mark = |n: &str| format!("{MARK}{n}{MARK}");
    let (s, u, a, u2) = (mark("s"), mark("u"), mark("a"), mark("u2"));
    let msg = |role: &'static str, m: &String| (role, m.clone());

    // A system turn alone: what comes before it, and its suffix.
    let (lead, sys_post) = around(&r(&[msg("system", &s)], false, false)?, &s)?;
    // The BOS: the BOS token's text, when the template prints it.
    let bos_text = match bos {
        Some(b) if template.contains("bos_token") && lead.starts_with(b) => b.to_owned(),
        _ => String::new(),
    };
    let sys_pre = lead[bos_text.len()..].to_owned();
    // A user turn after it.
    let one = r(&[msg("system", &s), msg("user", &u)], false, false)?;
    let head = format!("{lead}{s}{sys_post}");
    let rest = one.strip_prefix(&head).ok_or("a system turn reads differently when a user turn follows")?;
    let (user_pre, user_post) = around(rest, &u)?;
    // An assistant turn between two user turns.
    let convo = [msg("system", &s), msg("user", &u), msg("assistant", &a), msg("user", &u2)];
    let all = r(&convo, false, false)?;
    let rest = all.strip_prefix(&format!("{head}{user_pre}{u}")).ok_or("a user turn reads differently when more turns follow")?;
    let (gap_ua, rest) = around(rest, &a)?;
    let (gap_au, tail) = around(&rest, &u2)?;
    let asst_pre = gap_ua.strip_prefix(&user_post).ok_or("a user turn ends differently before an assistant turn")?.to_owned();
    let asst_post = gap_au.strip_suffix(&user_pre).ok_or("a user turn starts differently after an assistant turn")?.to_owned();
    if tail != user_post {
        return Err("the last user turn ends differently from the first".into());
    }
    // What the template adds when there is no system turn.
    let alone = r(&[msg("user", &u)], false, false)?;
    let (before_u, _) = around(&alone, &u)?;
    let implicit = before_u
        .strip_prefix(&bos_text)
        .and_then(|x| x.strip_suffix(&user_pre))
        .ok_or("a user turn starts differently without a system turn")?
        .to_owned();
    // The opening, both ways.
    let opened = |think: bool| -> Result<String, String> {
        let t = r(&[msg("system", &s), msg("user", &u)], true, think)?;
        t.strip_prefix(&one).map(str::to_owned).ok_or_else(|| "the assistant's opening changes the turn before it".to_string())
    };
    let open = opened(false)?;
    let open_think = opened(true)?;
    let end = asst_post.trim_end().to_owned();
    let think = if template.contains("<think>") { ("<think>".to_owned(), "</think>".to_owned()) } else { (String::new(), String::new()) };
    let f = TurnFormat {
        bos: bos_text,
        implicit,
        system: (sys_pre, sys_post),
        user: (user_pre, user_post),
        assistant: (asst_pre, asst_post),
        open,
        open_think,
        end,
        think,
    };
    check(&f, &r)?;
    Ok(f)
}

/// Purpose: This function renders real conversations and compares each with the turn
/// format's joining, so a template that varies by turn is refused, not mis-joined.
fn check(
    f: &TurnFormat,
    r: &dyn Fn(&[(&str, String)], bool, bool) -> Result<String, String>,
) -> Result<(), String>
{
    let with: Vec<(&str, String)> = vec![
        ("system", "Be brief.".into()),
        ("user", "What is a KV cache?".into()),
        ("assistant", "Memory of past tokens.".into()),
        ("user", "And PCIe lanes?".into()),
    ];
    let without = with[1..].to_vec();
    for (convo, think) in [(&with, false), (&with, true), (&without, false), (&without, true)] {
        let mut want = f.bos.clone();
        if convo[0].0 != "system" {
            want.push_str(&f.implicit);
        }
        for (role, c) in convo.iter() {
            let (pre, post) = match *role {
                "system" => &f.system,
                "user" => &f.user,
                _ => &f.assistant,
            };
            want.push_str(pre);
            want.push_str(c);
            want.push_str(post);
        }
        want.push_str(if think { &f.open_think } else { &f.open });
        let got = r(convo, true, think)?;
        if got != want {
            return Err(format!(
                "the chat template does not wrap every turn the same way (thinking {}): it renders {:?} where joining its turns gives {:?}",
                if think { "on" } else { "off" },
                got,
                want
            ));
        }
    }
    Ok(())
}

#[cfg(test)]
#[path = "turns_tests.rs"]
mod tests;
