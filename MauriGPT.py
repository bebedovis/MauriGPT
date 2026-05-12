import torch
import torch.nn as nn
from torch.nn import functional as F

# -------------------------
# Attention block (fixed)
# -------------------------
class Head(nn.Module):
    def __init__(self, head_size, context_size, n_embeddings=32) -> None:
        super().__init__()
        self.key = nn.Linear(n_embeddings, head_size, bias=False)
        self.query = nn.Linear(n_embeddings, head_size, bias=False)
        self.value = nn.Linear(n_embeddings, head_size, bias=False)
        # tril buffer (will move with model.to(device))
        self.register_buffer('tril', torch.tril(torch.ones(context_size, context_size)))
        self.dropout = nn.Dropout(0.2)

    def forward(self, x):
        # x: (B, T, C_in) where C_in == n_embeddings
        B, T, C_in = x.shape
        k = self.key(x)        # (B, T, head_size)
        q = self.query(x)      # (B, T, head_size)   <- FIXED
        v = self.value(x)      # (B, T, head_size)

        head_dim = q.shape[-1]  # head_size after projection
        # attention scores: (B, T, T)
        wei = q @ k.transpose(-2, -1) * (head_dim ** -0.5)

        # mask future positions
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float("-inf"))
        wei = F.softmax(wei, dim=-1)  # must supply dim
        wei =self.dropout(wei)

        out = wei @ v             # (B, T, head_size)
        return out

class MultiHeadAttention(nn.Module):
    def __init__(self, num_heads,head_size,context_size,n_embeddings) -> None:
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size,context_size, n_embeddings) for _ in range(num_heads)])
        self.proj =nn.Linear(head_size*num_heads,n_embeddings)
        self.dropout = nn.Dropout(0.2)
    def forward(self,x):
        out = torch.cat([h(x) for h in self.heads],dim=-1)
        out = self.dropout(self.proj(out))
        return out

class FeedForward(nn.Module):
    def __init__(self,n_embeddings) -> None:
        super().__init__()
        self.net = nn.Sequential(
                nn.Linear(n_embeddings, 4*n_embeddings),
                nn.GELU(),
                nn.Linear(4*n_embeddings, n_embeddings),
                nn.Dropout(0.2),
        )
    def forward(self,x):
        return self.net(x)


class Block(nn.Module):
    def __init__(self,n_embeddings,n_heads, context_size) -> None:
        super().__init__()
        head_size = n_embeddings//n_heads
        self.sa = MultiHeadAttention(n_heads,head_size, context_size, n_embeddings)
        self.ffwd = FeedForward(n_embeddings)
        self.ln1 = nn.LayerNorm(n_embeddings)
        self.ln2 = nn.LayerNorm(n_embeddings)
    def forward(self,x):
        x =x+self.sa(self.ln1(x))
        x =x+self.ffwd(self.ln2(x))
        return x

# -------------------------
# Language model
# -------------------------
class LanguageModel(nn.Module):
    def __init__(self, token_size, context_size, n_embeddings=32) -> None:
        super().__init__()
        self.context_size = context_size
        self.token_embedding_table = nn.Embedding(token_size, n_embeddings)
        self.position_embedding_table = nn.Embedding(context_size, n_embeddings)
        self.blocks = nn.Sequential(*[Block(n_embeddings, 6, context_size) for _ in range(6)])
        self.ln_f = nn.LayerNorm(n_embeddings)
        self.lm_head = nn.Linear(n_embeddings, token_size, bias=False)
        # tie input embedding weights to output projection (GPT-2 style)
        self.lm_head.weight = self.token_embedding_table.weight

    def forward(self, idx, targets=None):
        # idx: (B, T) long tensor
        device = idx.device
        B, T = idx.shape

        tok_emb = self.token_embedding_table(idx)                           # (B, T, C)
        pos_ids = torch.arange(T, device=device)                            # (T,)
        pos_emb = self.position_embedding_table(pos_ids)                    # (T, C)
        x = tok_emb + pos_emb  # broadcasting (B,T,C) + (T,C) -> (B,T,C)

        x = self.blocks(x)
        x =self.ln_f(x)
        logits = self.lm_head(x)  # (B, T, token_size)

        if targets is None:
            return logits, None

        B2, T2, C = logits.shape
        logits = logits.view(B2 * T2, C)
        targets = targets.view(B2 * T2)
        loss = F.cross_entropy(logits, targets)
        return logits, loss

    def generate(self, idx, max_token_size):
        # idx : (B, current_T)
        for _ in range(max_token_size):
            idx_cond = idx[:, -self.context_size:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :]            # (B, token_size)
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)  # (B, 1)
            idx = torch.cat((idx, idx_next), dim=1)
        return idx


# -------------------------
# FileReader
# -------------------------
class FileReader:
    def __init__(self, file, responder="Mauri"):
        with open(file, "r", encoding="utf-8") as f:
            lines = [ln.rstrip("\n") for ln in f]
        self.clean_text(lines, responder)

    def clean_text(self, lines, responder):
        self.text = ""
        messages = []

        for line in lines:
            # Strip leading invisible chars (e.g. UTF-8 LTR mark ‎)
            line = line.lstrip("\u200e\u200f\ufeff")

            # Format A: [DD/MM/YY, HH:MM:SS a.m./p.m.] Name: msg
            if line.startswith("["):
                bracket_end = line.find("]")
                if bracket_end == -1:
                    continue
                rest = line[bracket_end + 1:].strip()
            # Format B: MM/DD/YY, H:MM AM/PM - Name: msg
            elif " - " in line:
                rest = line.split(" - ", 1)[1].strip()
            else:
                continue

            if ":" not in rest:
                continue
            name, msg = rest.split(":", 1)
            name = name.strip()
            msg = msg.strip()

            if not msg:
                continue
            # Skip media placeholders in English and Spanish
            msg_lower = msg.lower()
            if (msg.endswith(">") or "omitid" in msg_lower or "omitted" in msg_lower
                    or msg_lower.startswith("‎")):
                continue

            messages.append((name, msg))

        if not messages:
            raise ValueError(
                f"No messages parsed. Check the file format or that --user '{responder}' "
                f"matches a name in the chat."
            )

        # Group consecutive messages from the same speaker into turns
        turns = []
        for name, msg in messages:
            is_responder = (name == responder)
            if turns and turns[-1][0] == is_responder:
                turns[-1][1].append(msg)
            else:
                turns.append([is_responder, [msg]])

        # Build training text as a continuous stream of [USER]/[RESP] blocks.
        # No \n needed — the model learns that [USER] always follows a response,
        # so generating [USER] is the natural "I'm done" signal.
        pairs = []
        i = 0
        while i < len(turns):
            is_responder, msgs = turns[i]
            if not is_responder and i + 1 < len(turns) and turns[i + 1][0]:
                prompt = " ".join(msgs)
                response = " ".join(turns[i + 1][1])
                pairs.append(f"[USER] {prompt} [RESP] {response}")
                i += 2
            else:
                i += 1
        self.text = " ".join(pairs)

        if not self.text:
            # Show names found to help diagnose
            found = sorted({name for name, _ in messages})
            raise ValueError(
                f"No prompt-response pairs built for responder '{responder}'. "
                f"Names found in file: {found}. Pass the correct name with --user."
            )


# -------------------------
# BPE Tokenizer
# -------------------------
class BPETokenizer:
    """HuggingFace BPE tokenizer with encode/decode interface."""

    def __init__(self, hf_tokenizer):
        self._tok = hf_tokenizer
        self.vocab_size = hf_tokenizer.get_vocab_size()

    def encode(self, text):
        return self._tok.encode(text).ids

    def decode(self, tokens):
        return self._tok.decode(tokens)

    @staticmethod
    def train(data, vocab_size=2000, output_path="bpe_tokenizer.json"):
        """
        data: a file path (str) or an iterable of strings (e.g. text.splitlines())
        Trains on the structured text so the tokenizer sees "USER:" and "Mauri:" patterns.
        """
        from tokenizers import Tokenizer
        from tokenizers.models import BPE
        from tokenizers.trainers import BpeTrainer
        from tokenizers.pre_tokenizers import ByteLevel
        from tokenizers.decoders import ByteLevel as ByteLevelDecoder

        tokenizer = Tokenizer(BPE(unk_token="[UNK]"))
        tokenizer.pre_tokenizer = ByteLevel(add_prefix_space=False)
        tokenizer.decoder = ByteLevelDecoder()
        trainer = BpeTrainer(
            vocab_size=vocab_size,
            # [USER] and [RESP] are structural markers — never split by BPE merges
            special_tokens=["[UNK]", "[USER]", "[RESP]"],
            min_frequency=2,
            show_progress=True,
        )
        if isinstance(data, str):
            tokenizer.train(files=[data], trainer=trainer)
        else:
            tokenizer.train_from_iterator(data, trainer=trainer)
        tokenizer.save(output_path)
        print(f"Trained BPE tokenizer: {tokenizer.get_vocab_size()} tokens → {output_path}")
        return BPETokenizer(tokenizer)

    @staticmethod
    def load(path):
        from tokenizers import Tokenizer
        return BPETokenizer(Tokenizer.from_file(path))


# -------------------------
# DataLoader (fixed)
# -------------------------
class DataLoader:
    def __init__(self, data, context_size, split=0.7, device="cuda"):
        # data expected as 1D LongTensor of token ids
        n = int(split * len(data))
        self.cntxt_size = context_size
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        # convert to tensors on device
        self.train = data[:n].to(self.device)
        self.val = data[n:].to(self.device)

    def batch(self, batch_size, is_val=False):
        data = self.val if is_val else self.train
        L = data.size(0)
        if L <= self.cntxt_size:
            raise ValueError("Dataset too small for context window")
        # sample start indices as python ints
        ix = torch.randint(0, L - self.cntxt_size, (batch_size,), device="cpu").tolist()
        x = torch.stack([data[i:i + self.cntxt_size] for i in ix]).to(self.device)
        y = torch.stack([data[i + 1:i + self.cntxt_size + 1] for i in ix]).to(self.device)
        return x, y


# -------------------------
# Training
# -------------------------
def train(file_path, checkpoint_path="tracker_best.pt", tokenizer_path="bpe_tokenizer.json",
          n_embeddings=384, context_size=128, batch_size=16, max_iters=5000,
          eval_interval=500, eval_iters=200, learning_rate=3e-4, responder="Mauri",
          resume_from=None):
    import os, math
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    file = FileReader(file_path, responder=responder)

    if os.path.exists(tokenizer_path):
        print("Loading existing BPE tokenizer...")
        tokenizer = BPETokenizer.load(tokenizer_path)
    else:
        print("Training BPE tokenizer on structured conversation text...")
        tokenizer = BPETokenizer.train(file.text.splitlines(), vocab_size=2000, output_path=tokenizer_path)

    data_tensor = torch.tensor(tokenizer.encode(file.text), dtype=torch.long)
    data = DataLoader(data_tensor, context_size, device=device)

    model = LanguageModel(tokenizer.vocab_size, context_size, n_embeddings).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.1)

    start_iter = 0
    if resume_from:
        ckpt = torch.load(resume_from, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_iter = ckpt.get("iter", 0) + 1
        print(f"Resumed from step {start_iter - 1}, continuing to {max_iters}...")

    warmup_iters = 100
    def get_lr(it):
        if it < warmup_iters:
            return learning_rate * it / warmup_iters
        decay = (it - warmup_iters) / (max_iters - warmup_iters)
        return learning_rate * 0.5 * (1.0 + math.cos(math.pi * decay))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda it: get_lr(it) / learning_rate)

    @torch.no_grad()
    def estimate_loss():
        out = {}
        model.eval()
        for is_val in [False, True]:
            losses = torch.zeros(eval_iters, device="cpu")
            for k in range(eval_iters):
                X, Y = data.batch(batch_size, is_val=is_val)
                _, loss = model(X, Y)
                losses[k] = loss.detach().cpu()
            out['val' if is_val else 'train'] = losses.mean().item()
        model.train()
        return out

    best_val_loss = float("inf")
    for it in range(start_iter, max_iters):
        if it % eval_interval == 0:
            losses = estimate_loss()
            print(f"step {it}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")
            if losses["val"] < best_val_loss:
                best_val_loss = losses["val"]
                torch.save({
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_loss": best_val_loss,
                    "iter": it,
                    "context_size": context_size,
                    "n_embeddings": n_embeddings,
                    "vocab_size": tokenizer.vocab_size,
                }, checkpoint_path)
                print(f">>> Saved best model at step {it} → {checkpoint_path}")

        xb, yb = data.batch(batch_size)
        logits, loss = model(xb, yb)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

    return model, tokenizer


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python MauriGPT.py <datafile.txt> [checkpoint_out.pt]")
        sys.exit(1)
    train(sys.argv[1], checkpoint_path=sys.argv[2] if len(sys.argv) > 2 else "tracker_best.pt")
