"""
Chat with your fine-tuned model.

Usage:
  python chat.py --user Miau --prompt-as Rebeca
  python chat.py --user Miau --prompt-as Rebeca --temperature 0.8 --top-p 0.9
"""
import argparse
import os
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer


# -------------------------
# Sampling helpers
# -------------------------
def top_k_logits(logits, k):
    if k <= 0:
        return logits
    values, _ = torch.topk(logits, k)
    return torch.where(logits < values[:, -1:], torch.full_like(logits, -float("inf")), logits)


def top_p_logits(logits, p):
    if p <= 0.0 or p >= 1.0:
        return logits
    sorted_logits, sorted_idx = torch.sort(logits, descending=True, dim=-1)
    cumprobs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
    remove = cumprobs > p
    remove[..., 0] = False   # always keep the top token
    sorted_logits[remove] = -float("inf")
    out = torch.full_like(logits, -float("inf"))
    out.scatter_(1, sorted_idx, sorted_logits)
    return out


def sample(logits, temperature=1.0, top_k=50, top_p=0.0):
    if temperature != 1.0:
        logits = logits / temperature
    logits = top_k_logits(logits, top_k)
    logits = top_p_logits(logits, top_p)
    return torch.multinomial(F.softmax(logits, dim=-1), num_samples=1)


# -------------------------
# Main
# -------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir",      default="miau_ft",  dest="model_dir",      help="fine-tuned model directory (default: miau_ft)")
    parser.add_argument("--user",           default="Mauri",                           help="name of the person the model plays (default: Mauri)")
    parser.add_argument("--prompt-as",      default="Other",    dest="prompt_as",      help="your name in the chat (default: Other)")
    parser.add_argument("--device",         default=None,                              help="cpu or cuda (default: auto)")
    parser.add_argument("--temperature",    type=float, default=0.9,                  help="sampling temperature (default: 0.9)")
    parser.add_argument("--top-k",          type=int,   default=50,  dest="top_k",    help="top-k sampling (default: 50)")
    parser.add_argument("--top-p",          type=float, default=0.0, dest="top_p",    help="nucleus sampling p (default: 0.0)")
    parser.add_argument("--max-new-tokens", type=int,   default=200, dest="max_new_tokens")
    args = parser.parse_args()

    assert os.path.isdir(args.model_dir), (
        f"Model directory '{args.model_dir}' not found. "
        f"Run: python finetune.py --datafile <chat.txt> --user {args.user}"
    )

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

    print(f"Loading model from {args.model_dir} ...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
    model     = AutoModelForCausalLM.from_pretrained(args.model_dir)
    model.to(device)
    model.eval()

    user_token_id = tokenizer.convert_tokens_to_ids("[USER]")
    context_size  = model.config.n_positions   # respect model's max context (1024 for GPT-2)

    print(f"\nModel plays: {args.user}  |  You play: {args.prompt_as}")
    print("Type 'quit' or 'exit' to stop.\n")

    context_tokens = []

    while True:
        try:
            user_input = input(f"{args.prompt_as}: ")
        except EOFError:
            break
        if user_input.strip().lower() in ("quit", "exit"):
            break

        new_tokens = tokenizer.encode(f"[USER] {user_input} [RESP]", add_special_tokens=False)
        context_tokens.extend(new_tokens)

        if len(context_tokens) > context_size:
            context_tokens = context_tokens[-context_size:]

        idx          = torch.tensor([context_tokens], dtype=torch.long, device=device)
        tokens_before = idx.shape[1]

        with torch.no_grad():
            for _ in range(args.max_new_tokens):
                logits  = model(input_ids=idx).logits[:, -1, :]
                next_id = sample(logits, temperature=args.temperature,
                                 top_k=args.top_k, top_p=args.top_p)
                token_id = int(next_id.item())
                # [USER] means the model is done with its response
                if token_id == user_token_id:
                    break
                idx = torch.cat([idx, next_id], dim=1)
                context_tokens.append(token_id)

        generated_ids = idx[0, tokens_before:].cpu().tolist()
        response = tokenizer.decode(generated_ids, skip_special_tokens=False)
        response = response.replace("[RESP]", "").replace("[USER]", "").strip()
        print(f"{args.user}: {response}")


if __name__ == "__main__":
    main()
