"""
MauriGPT web server — serves both the custom and fine-tuned models.

Run:
  python server.py
  python server.py --host 0.0.0.0 --port 8000

Then open http://localhost:8000
"""
import argparse
import os
import torch
import torch.nn.functional as F
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel

app = FastAPI()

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
    remove[..., 0] = False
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
# Model wrappers
# -------------------------
class CustomModelWrapper:
    def __init__(self, checkpoint, tokenizer_path, user, n_embeddings=384, context_size=128):
        from MauriGPT import LanguageModel, BPETokenizer
        self.device   = "cuda" if torch.cuda.is_available() else "cpu"
        self.user     = user
        self.ctx_size = context_size
        self.tokenizer = BPETokenizer.load(tokenizer_path)
        self.user_token_id = self.tokenizer.encode("[USER]")[0]
        vocab_size = self.tokenizer.vocab_size
        self.model = LanguageModel(vocab_size, context_size, n_embeddings)
        ckpt = torch.load(checkpoint, map_location="cpu")
        state = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
        self.model.load_state_dict(state)
        self.model.to(self.device)
        self.model.eval()
        self.context_tokens = []

    def chat(self, user_input, temperature=1.0, top_k=50, top_p=0.0, max_new_tokens=200):
        new_tokens = self.tokenizer.encode(f"[USER] {user_input} [RESP]")
        self.context_tokens.extend(new_tokens)
        if len(self.context_tokens) > self.ctx_size:
            self.context_tokens = self.context_tokens[-self.ctx_size:]

        idx = torch.tensor([self.context_tokens], dtype=torch.long, device=self.device)
        tokens_before = idx.shape[1]

        with torch.no_grad():
            for _ in range(max_new_tokens):
                idx_cond = idx[:, -self.ctx_size:]
                logits   = self.model(idx_cond)[0][:, -1, :]
                next_id  = sample(logits, temperature, top_k, top_p)
                token_id = int(next_id.item())
                if token_id == self.user_token_id:
                    break
                idx = torch.cat([idx, next_id], dim=1)
                self.context_tokens.append(token_id)

        generated = idx[0, tokens_before:].cpu().tolist()
        return self.tokenizer.decode(generated).strip()

    def reset(self):
        self.context_tokens = []


class FineTunedModelWrapper:
    def __init__(self, model_dir, user):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.user   = user
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.model     = AutoModelForCausalLM.from_pretrained(model_dir)
        self.model.to(self.device)
        self.model.eval()
        self.user_token_id = self.tokenizer.convert_tokens_to_ids("[USER]")
        self.ctx_size      = self.model.config.n_positions
        self.context_tokens = []

    def chat(self, user_input, temperature=0.9, top_k=50, top_p=0.0, max_new_tokens=200):
        new_tokens = self.tokenizer.encode(f"[USER] {user_input} [RESP]", add_special_tokens=False)
        self.context_tokens.extend(new_tokens)
        if len(self.context_tokens) > self.ctx_size:
            self.context_tokens = self.context_tokens[-self.ctx_size:]

        idx = torch.tensor([self.context_tokens], dtype=torch.long, device=self.device)
        tokens_before = idx.shape[1]

        with torch.no_grad():
            for _ in range(max_new_tokens):
                logits  = self.model(input_ids=idx).logits[:, -1, :]
                next_id = sample(logits, temperature, top_k, top_p)
                token_id = int(next_id.item())
                if token_id == self.user_token_id:
                    break
                idx = torch.cat([idx, next_id], dim=1)
                self.context_tokens.append(token_id)

        generated = idx[0, tokens_before:].cpu().tolist()
        response  = self.tokenizer.decode(generated, skip_special_tokens=False)
        return response.replace("[RESP]", "").replace("[USER]", "").strip()

    def reset(self):
        self.context_tokens = []


# -------------------------
# Load models at startup
# -------------------------
MODELS = {}

def load_models(args):
    if os.path.isfile(args.checkpoint) and os.path.isfile(args.tokenizer):
        try:
            print("Loading custom model...")
            MODELS["custom"] = CustomModelWrapper(
                checkpoint=args.checkpoint,
                tokenizer_path=args.tokenizer,
                user=args.user,
                n_embeddings=args.n_embeddings,
            )
            print("Custom model ready.")
        except Exception as e:
            print(f"Could not load custom model: {e}")

    if os.path.isdir(args.ft_model):
        try:
            print("Loading fine-tuned model...")
            MODELS["finetuned"] = FineTunedModelWrapper(
                model_dir=args.ft_model,
                user=args.user,
            )
            print("Fine-tuned model ready.")
        except Exception as e:
            print(f"Could not load fine-tuned model: {e}")

    if not MODELS:
        print("Warning: no models loaded. Train a model first.")


# -------------------------
# API
# -------------------------
class ChatRequest(BaseModel):
    message:     str
    model:       str   = "finetuned"
    temperature: float = 0.9
    top_k:       int   = 50
    top_p:       float = 0.0
    max_tokens:  int   = 200

class ChatResponse(BaseModel):
    response: str
    model:    str

@app.get("/api/models")
def get_models():
    return {
        "available": list(MODELS.keys()),
        "users": {k: v.user for k, v in MODELS.items()},
    }

@app.post("/api/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    if req.model not in MODELS:
        raise HTTPException(status_code=404, detail=f"Model '{req.model}' not loaded.")
    wrapper  = MODELS[req.model]
    response = wrapper.chat(
        req.message,
        temperature=req.temperature,
        top_k=req.top_k,
        top_p=req.top_p,
        max_new_tokens=req.max_tokens,
    )
    return ChatResponse(response=response, model=req.model)

@app.post("/api/reset")
def reset(model: str = "all"):
    targets = list(MODELS.keys()) if model == "all" else [model]
    for m in targets:
        if m in MODELS:
            MODELS[m].reset()
    return {"reset": targets}

# Serve frontend
app.mount("/static", StaticFiles(directory="static"), name="static")

@app.get("/")
def index():
    return FileResponse("static/index.html")


# -------------------------
# Entry point
# -------------------------
if __name__ == "__main__":
    import uvicorn
    parser = argparse.ArgumentParser()
    parser.add_argument("--host",        default="127.0.0.1")
    parser.add_argument("--port",        type=int, default=8000)
    parser.add_argument("--checkpoint",  default="tracker_best.pt")
    parser.add_argument("--tokenizer",   default="tokenizer.json")
    parser.add_argument("--ft-model",    default="miau_ft",   dest="ft_model")
    parser.add_argument("--user",        default="Miau")
    parser.add_argument("--n-embeddings",type=int, default=384, dest="n_embeddings")
    args = parser.parse_args()

    load_models(args)
    uvicorn.run(app, host=args.host, port=args.port)
