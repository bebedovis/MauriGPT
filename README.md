# MauriGPT

A personal conversational AI trained on WhatsApp chat data, built with two approaches:

- **Custom GPT** — a transformer trained from scratch on your chat data
- **Fine-tuned GPT-2** — a pre-trained Spanish GPT-2 (`datificate/gpt2-small-spanish`) fine-tuned on your chat data

Both models are served through a web interface where you can switch between them and compare responses.

---

## How it works

Chat data is parsed from WhatsApp exports and structured as prompt/response pairs:

```
[USER] hey what's up [RESP] not much jaja, working [USER] same here [RESP] ...
```

`[USER]` and `[RESP]` are reserved special tokens — BPE never merges them, so the model learns them as clean structural separators. Generation stops the moment `[USER]` is produced, which means the model knows exactly when to stop responding.

---

## Project structure

```
MauriGPT.py      — custom transformer architecture + BPE tokenizer + training loop
main.py          — CLI for training / chatting with the custom model
finetune.py      — fine-tunes a pre-trained Spanish GPT-2 on your chat data
chat.py          — CLI for chatting with the fine-tuned model
server.py        — FastAPI backend serving both models
static/
  index.html     — web chat interface
```

---

## Setup

```bash
pip install torch transformers tokenizers fastapi uvicorn accelerate
```

---

## Usage

### Prepare your data

Export a WhatsApp chat as a `.txt` file. Both formats are supported:

```
# Format A (older WhatsApp)
9/29/25, 1:24 PM - Name: message

# Format B (newer WhatsApp)
[29/09/25, 13:24:00] Name: message
```

---

### Option A — Custom GPT (train from scratch)

**First run** (trains BPE tokenizer + model, then starts chat):
```bash
python main.py --datafile /path/to/chat.txt --user YourName --prompt-as OtherName
```

**Subsequent runs** (model already trained):
```bash
python main.py --user YourName --prompt-as OtherName
```

**Resume training with more iterations:**
```bash
python main.py --datafile /path/to/chat.txt --user YourName --resume --max-iters 20000
```

---

### Option B — Fine-tuned GPT-2 (recommended)

**Train** (downloads ~500MB base model on first run):
```bash
python finetune.py --datafile /path/to/chat.txt --user YourName
```

**Resume:**
```bash
python finetune.py --datafile /path/to/chat.txt --user YourName --resume --max-iters 6000
```

**Chat:**
```bash
python chat.py --user YourName --prompt-as OtherName
```

---

### Web interface (both models)

```bash
python server.py --user YourName
```

Open **http://localhost:8000** — switch between models, tune sampling parameters, reset context.

To expose on your local network:
```bash
python server.py --user YourName --host 0.0.0.0
```

---

## CLI arguments

### `main.py`
| Argument | Default | Description |
|---|---|---|
| `--datafile` | — | Path to `.txt` chat export |
| `--user` | `Mauri` | Name of the person the model imitates |
| `--prompt-as` | `Other` | Your name in the chat |
| `--checkpoint` | `tracker_best.pt` | Checkpoint path |
| `--tokenizer` | `tokenizer.json` | BPE tokenizer path |
| `--max-iters` | `5000` | Training iterations |
| `--resume` | — | Resume from existing checkpoint |
| `--temperature` | `1.0` | Sampling temperature |
| `--top-k` | `50` | Top-k sampling |
| `--top-p` | `0.0` | Nucleus sampling |

### `finetune.py`
| Argument | Default | Description |
|---|---|---|
| `--datafile` | — | Path to `.txt` chat export |
| `--user` | `Mauri` | Name of the responder in the data |
| `--output-dir` | `miau_ft` | Where to save the fine-tuned model |
| `--base-model` | `datificate/gpt2-small-spanish` | HuggingFace base model |
| `--max-iters` | `3000` | Training iterations |
| `--lr` | `5e-5` | Learning rate |
| `--resume` | — | Resume from existing fine-tuned model |

### `chat.py`
| Argument | Default | Description |
|---|---|---|
| `--model-dir` | `miau_ft` | Fine-tuned model directory |
| `--user` | `Mauri` | Name of the person the model plays |
| `--prompt-as` | `Other` | Your name in the chat |
| `--temperature` | `0.9` | Sampling temperature |
| `--top-k` | `50` | Top-k sampling |
| `--top-p` | `0.0` | Nucleus sampling |

---

## Architecture (custom model)

| Component | Value |
|---|---|
| Embedding dim | 384 |
| Layers | 6 transformer blocks |
| Attention heads | 6 |
| Context window | 128 tokens |
| FFN activation | GELU |
| Positional encoding | Learned |
| Weight tying | Input embedding ↔ LM head |
| Tokenizer | BPE (2000 tokens, trained on your data) |

Training uses AdamW with cosine LR decay, linear warmup, and gradient clipping at 1.0.
