"""
Interactive chat client for MauriGPT.

First run (no trained model yet):
  python main.py --datafile /path/to/mauri_data.txt

Subsequent runs (model already trained):
  python main.py

Override defaults:
  python main.py --checkpoint /path/to/checkpoint.pt --tokenizer /path/to/bpe_tokenizer.json
  python main.py --datafile /path/to/mauri_data.txt --user Rebeca
"""
import argparse
import os
import torch
import torch.nn.functional as F
from MauriGPT import LanguageModel, BPETokenizer, train as train_model

# ---------- sampling helpers ----------
def top_k_logits(logits, k):
    if k <= 0:
        return logits
    values, _ = torch.topk(logits, k)
    min_values = values[:, -1].unsqueeze(1)
    return torch.where(logits < min_values, torch.full_like(logits, -float("Inf")), logits)

def top_p_logits(logits, p):
    # logits: (B, vocab)
    if p <= 0.0 or p >= 1.0:
        return logits
    sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
    cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
    # mask tokens with cumulative prob above threshold
    sorted_indices_to_remove = cumulative_probs > p
    # keep at least one token
    sorted_indices_to_remove[..., 0] = 0
    sorted_logits[sorted_indices_to_remove] = -float("Inf")
    # scatter back to original ordering
    logits_clean = torch.full_like(logits, -float("Inf"))
    logits_clean.scatter_(1, sorted_indices, sorted_logits)
    return logits_clean

def sample_from_logits(logits, temperature=1.0, top_k=0, top_p=0.0):
    """
    logits: (B, vocab)
    returns: sampled token ids (B,1)
    """
    if temperature != 1.0:
        logits = logits / float(temperature)
    if top_k > 0:
        logits = top_k_logits(logits, top_k)
    if 0.0 < top_p < 1.0:
        logits = top_p_logits(logits, top_p)
    probs = F.softmax(logits, dim=-1)
    next_id = torch.multinomial(probs, num_samples=1)
    return next_id

# ---------- validation ----------
def validate_datafile(path):
    assert path.endswith(".txt"), f"--datafile must be a .txt file, got: {path}"
    assert os.path.isfile(path), f"--datafile not found: {path}"

# ---------- load tokenizer ----------
def load_tokenizer(tokenizer_path):
    return BPETokenizer.load(tokenizer_path)

# ---------- main ----------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="tracker_best.pt", help="path to .pt checkpoint (default: tracker_best.pt)")
    parser.add_argument("--tokenizer", default="bpe_tokenizer.json", help="path to bpe_tokenizer.json (default: bpe_tokenizer.json)")
    parser.add_argument("--datafile", default=None, help="path to training data (.txt) — required only if checkpoint/tokenizer are missing")
    parser.add_argument("--user", default="Mauri", help="name of the person the model imitates (default: Mauri)")
    parser.add_argument("--prompt-as", default=None, dest="prompt_as", help="your name in the chat (default: 'Other')")
    parser.add_argument("--n_embeddings", type=int, default=384, help="embedding size (must match training)")
    parser.add_argument("--device", default=None, help="cpu or cuda (default: auto)")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top_k", type=int, default=50)
    parser.add_argument("--top_p", type=float, default=0.0)
    parser.add_argument("--max_new_tokens", type=int, default=200)
    parser.add_argument("--max_context_override", type=int, default=0, help="override model context size (<= trained context)")
    parser.add_argument("--max-iters", type=int, default=5000, dest="max_iters", help="number of training iterations (default: 5000)")
    parser.add_argument("--resume", action="store_true", help="resume training from existing checkpoint")
    args = parser.parse_args()

    needs_training = not os.path.isfile(args.checkpoint)

    # Check tokenizer exists AND is a valid HF BPE file (not the old char-level format)
    needs_tokenizer = True
    if os.path.isfile(args.tokenizer):
        try:
            BPETokenizer.load(args.tokenizer)
            needs_tokenizer = False
        except Exception:
            print(f"Warning: {args.tokenizer} is not a valid BPE tokenizer — will retrain.")
            os.remove(args.tokenizer)
    needs_training = needs_training or needs_tokenizer

    if needs_training or args.resume:
        if not args.datafile:
            parser.error("--datafile is required for training")
        validate_datafile(args.datafile)
        resume_from = args.checkpoint if args.resume and os.path.isfile(args.checkpoint) else None
        if resume_from:
            print(f"Resuming training from {resume_from}...")
        else:
            print("No trained model found — training from scratch...")
        train_model(args.datafile, checkpoint_path=args.checkpoint, tokenizer_path=args.tokenizer,
                    n_embeddings=args.n_embeddings, responder=args.user, max_iters=args.max_iters,
                    resume_from=resume_from)

    device = args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu")

    tokenizer = load_tokenizer(args.tokenizer)
    token_size = tokenizer.vocab_size

    context_size = args.max_context_override if args.max_context_override > 0 else 128

    print(f"Loaded tokenizer: vocab_size={token_size}, context_size={context_size}")

    model = LanguageModel(token_size, context_size, n_embeddings=args.n_embeddings)
    ckpt = torch.load(args.checkpoint, map_location="cpu")
    state_dict = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    print("Model loaded and set to eval on", device)

    prompt_label = args.prompt_as or "Other"
    # Resolve [USER] token ID once — detection is a simple int compare, no decoding needed
    user_token_id = tokenizer.encode("[USER]")[0]

    print(f"\nModel plays: {args.user}  |  You play: {prompt_label}")
    print("Type 'quit' or 'exit' to stop.\n")
    context_tokens = []

    while True:
        try:
            user_input = input(f"{prompt_label}: ")
        except EOFError:
            break
        if user_input.strip().lower() in ("quit", "exit"):
            break

        # Matches training format: "[USER] <input> [RESP] <response>"
        new_tokens = tokenizer.encode(f"[USER] {user_input} [RESP]")
        context_tokens.extend(new_tokens)

        if len(context_tokens) > context_size:
            context_tokens = context_tokens[-context_size:]

        idx = torch.tensor([context_tokens], dtype=torch.long, device=device)
        tokens_before_gen = idx.shape[1]

        with torch.no_grad():
            for _ in range(args.max_new_tokens):
                idx_cond = idx[:, -context_size:]
                logits, _ = model(idx_cond)
                next_logits = logits[:, -1, :]
                next_id = sample_from_logits(next_logits, temperature=args.temperature, top_k=args.top_k, top_p=args.top_p)
                token_id = int(next_id.item())
                # Stop the moment [USER] token is generated — no decoding needed
                if token_id == user_token_id:
                    break
                idx = torch.cat([idx, next_id], dim=1)
                context_tokens.append(token_id)

        generated_ids = idx[0, tokens_before_gen:].cpu().tolist()
        response = tokenizer.decode(generated_ids).strip()
        print(f"{args.user}: {response}")


if __name__ == "__main__":
    main()
