//! Author: Joe Ricks
//! File: src/template/turns_tests.rs
//! Description: Tests for finding a chat template's turn format.

use super::{Turns, find};

const CHATML: &str = "{% for message in messages %}{{'<|im_start|>' + message['role'] + '\\n' + message['content'] + '<|im_end|>' + '\\n'}}{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\\n' }}{% endif %}";

const LLAMA3: &str = "{{ bos_token }}{% for message in messages %}{{ '<|start_header_id|>' + message['role'] + '<|end_header_id|>\\n\\n' + message['content'] | trim + '<|eot_id|>' }}{% endfor %}{% if add_generation_prompt %}{{ '<|start_header_id|>assistant<|end_header_id|>\\n\\n' }}{% endif %}";

const DEFAULT_SYSTEM: &str = "{% if messages[0]['role'] != 'system' %}{{ '<|im_start|>system\\nYou are helpful.<|im_end|>\\n' }}{% endif %}{% for message in messages %}{{'<|im_start|>' + message['role'] + '\\n' + message['content'] + '<|im_end|>' + '\\n'}}{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\\n' }}{% endif %}";

/// Numbers each turn, so no fixed wrapping reproduces it.
const NUMBERED: &str = "{% for message in messages %}[{{ loop.index }}] {{ message['content'] }}\n{% endfor %}";

fn fixed(t: Turns) -> super::TurnFormat
{
    match t {
        Turns::Fixed(f) => f,
        other => panic!("expected a turn format, got {other:?}"),
    }
}

#[test]
fn chatml_reduces()
{
    let f = fixed(find(CHATML, None, Some("<|im_end|>")));
    assert_eq!(f.bos, "");
    assert_eq!(f.implicit, "");
    assert_eq!(f.user, ("<|im_start|>user\n".into(), "<|im_end|>\n".into()));
    assert_eq!(f.assistant.0, "<|im_start|>assistant\n");
    assert_eq!(f.open, "<|im_start|>assistant\n");
    assert_eq!(f.end, "<|im_end|>");
    assert_eq!(f.think, (String::new(), String::new()));
}

#[test]
fn a_printed_bos_is_found()
{
    let f = fixed(find(LLAMA3, Some("<|begin_of_text|>"), Some("<|eot_id|>")));
    assert_eq!(f.bos, "<|begin_of_text|>");
    assert_eq!(f.system.0, "<|start_header_id|>system<|end_header_id|>\n\n");
    assert_eq!(f.end, "<|eot_id|>");
}

#[test]
fn a_bos_the_template_never_prints_is_not_the_bos()
{
    // SmolLM2's BOS token is <|im_start|>, which every turn starts with.
    let f = fixed(find(CHATML, Some("<|im_start|>"), Some("<|im_end|>")));
    assert_eq!(f.bos, "");
    assert_eq!(f.system.0, "<|im_start|>system\n");
}

#[test]
fn a_default_system_prompt_is_implicit()
{
    let f = fixed(find(DEFAULT_SYSTEM, None, None));
    assert_eq!(f.implicit, "<|im_start|>system\nYou are helpful.<|im_end|>\n");
    assert_eq!(f.system.0, "<|im_start|>system\n");
}

#[test]
fn a_template_that_varies_by_turn_is_refused()
{
    assert!(matches!(find(NUMBERED, None, None), Turns::Unsupported(_)));
}

#[test]
fn a_template_that_fails_is_refused_with_why()
{
    match find("{{ raise_exception('no') }}", None, None) {
        Turns::Unsupported(why) => assert!(why.contains("render"), "{why}"),
        other => panic!("{other:?}"),
    }
}
