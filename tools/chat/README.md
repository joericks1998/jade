# `tools/chat/`

## Purpose

chat is a REPL written in Jade for trying the model dovata holds, and its KV cache, by hand: it keeps the conversation, renders it as ChatML, the template Qwen and SmolLM2 use, streams each reply, and on a full cache compacts the conversation, slides the window through a `dovata::kv` handler, or stops, as `/mode` picks. It is a tool, not a fixture: CI does not build or check it, and no release ships it.

## Dependencies

- `jade`: builds the program, against the model dovata holds at build time.
- A running dovata with a model added, and its tokenizer: answers each turn.
- `dovata::kv`: the handler for a full cache, `kv.slide`, `kv.RESUME` and `kv.STOP`.
- `std::time`: the reply time `/stats` shows.

## Files

- `chat.jde`: the REPL, with the commands `/mode compact|slide|stop`, `/think on|off`, `/max N`, `/system TEXT`, `/stats`, `/history`, `/clear`, `/help` and `/quit`.

## Build and test

```sh
dovata start
dovata add ~/.cache/huggingface/hub/models--unsloth--Qwen3-0.6B-GGUF/snapshots/*/Qwen3-0.6B-Q4_K_M.gguf \
    --tokenizer ~/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots/*/tokenizer.json
jade build tools/chat/chat.jde -o chat && ./chat   # build again after adding the model again
```

## Who uses it

- People working on inference or dovata's KV cache: add the model with a small `--ctx`, such as `--ctx 256`, to watch the cache fill within a few turns.
