"""
Fine-tune a pre-trained Spanish GPT-2 on your chat data.

First run (downloads base model ~500MB):
  python finetune.py --datafile /path/to/chat.txt --user Miau

Resume training:
  python finetune.py --datafile /path/to/chat.txt --user Miau --resume --max-iters 6000
"""
import os
import math
import argparse
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from MauriGPT import FileReader

BASE_MODEL   = "datificate/gpt2-small-spanish"
SPECIAL_TOKENS = ["[USER]", "[RESP]"]


# -------------------------
# Model loading
# -------------------------
def load_base(base_model):
    print(f"Downloading base model: {base_model} ...")
    tokenizer = AutoTokenizer.from_pretrained(base_model)
    tokenizer.add_special_tokens({"additional_special_tokens": SPECIAL_TOKENS})
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(base_model)
    model.resize_token_embeddings(len(tokenizer))
    print(f"Special tokens added — vocab size now {len(tokenizer)}")
    return tokenizer, model


def load_finetuned(output_dir):
    print(f"Loading fine-tuned model from {output_dir} ...")
    tokenizer = AutoTokenizer.from_pretrained(output_dir)
    model     = AutoModelForCausalLM.from_pretrained(output_dir)
    return tokenizer, model


# -------------------------
# Training
# -------------------------
def fine_tune(file_path, output_dir="miau_ft", base_model=BASE_MODEL,
              responder="Mauri", context_size=256, batch_size=4, max_iters=3000,
              eval_interval=300, eval_iters=50, learning_rate=5e-5, resume=False):

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    # Parse conversation data
    file = FileReader(file_path, responder=responder)

    # Load model
    if resume and os.path.isdir(output_dir):
        tokenizer, model = load_finetuned(output_dir)
    else:
        tokenizer, model = load_base(base_model)
    model = model.to(device)

    # Build per-exchange samples: tokenize each [USER]...[RESP]... pair individually.
    # Labels are -100 (ignored) for the prompt tokens — loss is only computed on the response.
    resp_token_id = tokenizer.convert_tokens_to_ids("[RESP]")
    exchanges = [e.strip() for e in file.text.split("[USER]") if e.strip()]
    print(f"Dataset: {len(exchanges)} exchanges")

    samples_input  = []   # input_ids padded to context_size
    samples_labels = []   # same, but prompt tokens masked to -100

    for ex in exchanges:
        ids = tokenizer.encode("[USER] " + ex, add_special_tokens=False)
        if len(ids) > context_size:
            ids = ids[:context_size]
        # find where [RESP] is — everything before it is prompt (masked), after is response (loss)
        try:
            resp_pos = ids.index(resp_token_id)
        except ValueError:
            continue   # malformed exchange, skip
        labels = [-100] * (resp_pos + 1) + ids[resp_pos + 1:]  # mask prompt + [RESP] token
        # pad to context_size
        pad_len = context_size - len(ids)
        ids    = ids    + [tokenizer.pad_token_id] * pad_len
        labels = labels + [-100]                  * pad_len
        samples_input.append(ids)
        samples_labels.append(labels)

    if not samples_input:
        raise ValueError("No valid exchanges found after tokenizing.")

    all_input  = torch.tensor(samples_input,  dtype=torch.long)
    all_labels = torch.tensor(samples_labels, dtype=torch.long)

    n          = int(0.9 * len(all_input))
    train_input,  val_input  = all_input[:n].to(device),  all_input[n:].to(device)
    train_labels, val_labels = all_labels[:n].to(device), all_labels[n:].to(device)

    def get_batch(inp, lab):
        ix = torch.randint(0, len(inp), (batch_size,), device="cpu").tolist()
        return inp[ix], lab[ix]

    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)

    def lr_lambda(it):
        warmup = 100
        if it < warmup:
            return it / warmup
        decay = (it - warmup) / max(1, max_iters - warmup)
        return 0.5 * (1.0 + math.cos(math.pi * decay))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    # Resume optimizer state if available
    start_iter    = 0
    best_val_loss = float("inf")
    if resume and os.path.isdir(output_dir):
        opt_path = os.path.join(output_dir, "optimizer.pt")
        if os.path.isfile(opt_path):
            ckpt = torch.load(opt_path, map_location=device)
            optimizer.load_state_dict(ckpt["optimizer"])
            start_iter    = ckpt.get("iter", 0) + 1
            best_val_loss = ckpt.get("best_val_loss", float("inf"))
            print(f"Resumed from step {start_iter - 1}, continuing to {max_iters} ...")

    @torch.no_grad()
    def estimate_loss():
        model.eval()
        out = {}
        for name, inp, lab in [("train", train_input, train_labels),
                                ("val",   val_input,   val_labels)]:
            losses = torch.zeros(eval_iters)
            for k in range(eval_iters):
                x, y = get_batch(inp, lab)
                losses[k] = model(input_ids=x, labels=y).loss.item()
            out[name] = losses.mean().item()
        model.train()
        return out

    print(f"Fine-tuning steps {start_iter} → {max_iters} ...")
    for it in range(start_iter, max_iters):
        if it % eval_interval == 0:
            losses = estimate_loss()
            print(f"step {it}: train {losses['train']:.4f}  val {losses['val']:.4f}")
            if losses["val"] < best_val_loss:
                best_val_loss = losses["val"]
                model.save_pretrained(output_dir)
                tokenizer.save_pretrained(output_dir)
                torch.save(
                    {"optimizer": optimizer.state_dict(),
                     "iter": it,
                     "best_val_loss": best_val_loss},
                    os.path.join(output_dir, "optimizer.pt"),
                )
                print(f">>> Saved best model at step {it} → {output_dir}/")

        x, y = get_batch(train_input, train_labels)
        loss = model(input_ids=x, labels=y).loss
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

    return model, tokenizer


# -------------------------
# Entry point
# -------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--datafile",   required=True,              help="path to .txt chat file")
    parser.add_argument("--user",       default="Mauri",            help="name of the responder (default: Mauri)")
    parser.add_argument("--output-dir", default="miau_ft",          dest="output_dir", help="where to save fine-tuned model (default: miau_ft)")
    parser.add_argument("--base-model", default=BASE_MODEL,         dest="base_model", help=f"HuggingFace base model (default: {BASE_MODEL})")
    parser.add_argument("--max-iters",  type=int, default=3000,     dest="max_iters")
    parser.add_argument("--batch-size", type=int, default=4,        dest="batch_size")
    parser.add_argument("--lr",         type=float, default=5e-5,   dest="learning_rate")
    parser.add_argument("--resume",     action="store_true",        help="resume from existing fine-tuned model")
    args = parser.parse_args()

    assert args.datafile.endswith(".txt"), "--datafile must be a .txt file"
    assert os.path.isfile(args.datafile),  f"--datafile not found: {args.datafile}"

    fine_tune(
        args.datafile,
        output_dir=args.output_dir,
        base_model=args.base_model,
        responder=args.user,
        max_iters=args.max_iters,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        resume=args.resume,
    )
