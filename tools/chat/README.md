# `tools/chat/`: a chat REPL over the model dovata holds

## What this is

`chat.jde` is a small chat program for trying a model and its KV cache by hand. It keeps the conversation, renders it with the ChatML template Qwen and SmolLM2 use, streams each reply as the model writes it, and shows what happens when the conversation outgrows the cache. It is a tool, not a fixture: CI does not check it, and it is not part of a release.

```sh
dovata start
dovata add ~/.cache/huggingface/hub/models--unsloth--Qwen3-0.6B-GGUF/snapshots/*/Qwen3-0.6B-Q4_K_M.gguf \
    --tokenizer ~/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots/*/tokenizer.json
jade build tools/chat/chat.jde -o chat && ./chat
```

Add the model with a small `--ctx`, such as `--ctx 256`, to watch the cache fill within a few turns. A program is built against the model dovata holds, so build it again after adding the model again.

## Commands

| Command | Does |
|---|---|
| `/mode compact` | A full cache drops the oldest exchange and asks again (the default) |
| `/mode slide` | A full cache slides the window inside the reply, through a `dovata::kv` handler |
| `/mode stop` | A full cache only reports `ContextFull` |
| `/think on\|off` | Let Qwen3 think before answering; off appends `/no_think` |
| `/max N` | The most tokens a reply runs to |
| `/system TEXT` | Set the system prompt |
| `/stats` | The KV cache's tokens held and capacity, the turns, slides and compactions, and the last reply's time |
| `/history`, `/clear`, `/help`, `/quit` | |

Each turn is a new dereference, which reads the whole conversation again, since a `?` is stateless. `/stats` shows how full the cache is after it.
