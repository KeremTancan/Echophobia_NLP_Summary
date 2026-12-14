"""
Reproducible Fine-Tuning & Inference Script for Multilingual T5 (google/mt5-small)
Architecture: 8-layer Encoder-Decoder Transformer (~300M params), SentencePiece Unigram tokenizer (250k vocab).

Design aligned with Course Material:
- Uses Unicode NFC normalized Turkish linearized telemetry inputs (Week 2 Slide 34).
- Strictly separates train / val / test splits; best checkpoint selected on val.json only (Week 3 Slide 45).
- Records validation cross-entropy loss, bits/token, and perplexity per epoch (Week 4 Slides 42-45).
- Supports Greedy, Beam Search, and Top-p Nucleus Sampling decoding strategies (Week 4 Slides 46-48).
"""

import os
import sys
import json
import math
import time
import random
from pathlib import Path
from typing import List, Dict, Any, Tuple

# Disable hub kernel network probing on train()/eval() switches in transformers 5.x
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, Adafactor, get_cosine_schedule_with_warmup

SRC_DIR = Path(__file__).resolve().parent.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from text_utils import normalize_nfc, parse_structured_output
from linearizer import linearize_telemetry

SEED = 42
BASE_MODEL_NAME = "google/mt5-small"


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class TelemetryMT5Dataset(Dataset):
    """Pairs each linearized telemetry input with its 2 human reference target sequences."""

    def __init__(self, records: List[Dict[str, Any]], tokenizer, max_src_len: int = 96, max_tgt_len: int = 80):
        self.samples: List[Tuple[str, str]] = []
        for item in records:
            src = normalize_nfc(item["linearized_input"])
            for ref in item["references"]:
                tgt = normalize_nfc(ref.get("target_seq", f"BAŞLIK: {ref['title']} | ÖZET: {ref['summary']}"))
                self.samples.append((src, tgt))
        self.tokenizer = tokenizer
        self.max_src_len = max_src_len
        self.max_tgt_len = max_tgt_len

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[str, str]:
        return self.samples[idx]


def make_collate_fn(tokenizer, max_src_len: int = 96, max_tgt_len: int = 80):
    def collate(batch: List[Tuple[str, str]]) -> Dict[str, torch.Tensor]:
        srcs = [b[0] for b in batch]
        tgts = [b[1] for b in batch]
        model_inputs = tokenizer(
            srcs,
            max_length=max_src_len,
            padding=True,
            truncation=True,
            return_tensors="pt",
        )
        labels = tokenizer(
            text_target=tgts,
            max_length=max_tgt_len,
            padding=True,
            truncation=True,
            return_tensors="pt",
        )["input_ids"]
        labels[labels == tokenizer.pad_token_id] = -100
        model_inputs["labels"] = labels
        return model_inputs

    return collate


def evaluate_mt5_loss(model, loader: DataLoader, device: torch.device, use_bf16: bool) -> Tuple[float, float, float]:
    """Computes token-averaged NLL (nats), bits/token, and Perplexity on held-out split."""
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    with torch.no_grad():
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            valid_tokens = (batch["labels"] != -100).sum().item()
            if use_bf16:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = model(**batch)
            else:
                out = model(**batch)
            total_loss += out.loss.item() * valid_tokens
            total_tokens += valid_tokens
    avg_nll = total_loss / max(1, total_tokens)
    bits_per_tok = avg_nll / math.log(2.0)
    ppl = math.exp(min(avg_nll, 20.0))
    return round(avg_nll, 4), round(bits_per_tok, 4), round(ppl, 4)


def train_mt5(
    epochs: int = 25,
    batch_size: int = 8,
    grad_accum: int = 2,
    lr: float = 5e-4,
    weight_decay: float = 0.01,
) -> Dict[str, Any]:
    set_seed(SEED)
    project_root = SRC_DIR.parent
    proc_dir = project_root / "data" / "processed"
    save_dir = project_root / "models_saved" / "mt5_echophobia"
    save_dir.mkdir(parents=True, exist_ok=True)

    train_data = json.loads((proc_dir / "train.json").read_text(encoding="utf-8"))
    val_data = json.loads((proc_dir / "val.json").read_text(encoding="utf-8"))
    test_data = json.loads((proc_dir / "test.json").read_text(encoding="utf-8"))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    print(f"Fine-tuning {BASE_MODEL_NAME} on {device} (bf16={use_bf16}, Adafactor + grad_checkpointing)", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_NAME, local_files_only=True)
    model = AutoModelForSeq2SeqLM.from_pretrained(BASE_MODEL_NAME, local_files_only=True, use_kernels=False).to(device)
    model.config.tie_word_embeddings = False
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    param_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"mT5-small Trainable Parameters: {param_count:,}", flush=True)

    collate_fn = make_collate_fn(tokenizer)
    train_loader = DataLoader(TelemetryMT5Dataset(train_data, tokenizer), batch_size=batch_size, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(TelemetryMT5Dataset(val_data, tokenizer), batch_size=batch_size, shuffle=False, collate_fn=collate_fn)
    test_loader = DataLoader(TelemetryMT5Dataset(test_data, tokenizer), batch_size=batch_size, shuffle=False, collate_fn=collate_fn)

    optimizer = Adafactor(
        model.parameters(),
        lr=lr,
        eps=(1e-30, 1e-3),
        clip_threshold=1.0,
        decay_rate=-0.8,
        weight_decay=weight_decay,
        scale_parameter=False,
        relative_step=False,
        warmup_init=False,
    )
    total_steps = math.ceil(len(train_loader) / grad_accum) * epochs
    warmup_steps = max(1, int(total_steps * 0.08))
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps)

    best_val_loss = float("inf")
    best_epoch = 0
    best_state = None
    history = []
    start_time = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        running_loss = 0.0
        running_tokens = 0

        for step, batch in enumerate(train_loader, 1):
            batch = {k: v.to(device) for k, v in batch.items()}
            valid_tokens = (batch["labels"] != -100).sum().item()

            if use_bf16:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = model(**batch)
                    loss = out.loss / grad_accum
            else:
                out = model(**batch)
                loss = out.loss / grad_accum

            loss.backward()
            running_loss += out.loss.item() * valid_tokens
            running_tokens += valid_tokens

            if step % grad_accum == 0 or step == len(train_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

        train_nll = round(running_loss / max(1, running_tokens), 4)
        val_nll, val_bits, val_ppl = evaluate_mt5_loss(model, val_loader, device, use_bf16)
        current_lr = scheduler.get_last_lr()[0]

        history.append({
            "epoch": epoch,
            "train_loss": train_nll,
            "val_loss": val_nll,
            "val_bits_per_token": val_bits,
            "val_ppl": val_ppl,
            "lr": round(current_lr, 6),
        })

        improved = ""
        if val_nll < best_val_loss:
            best_val_loss = val_nll
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            improved = " *BEST*"

        print(
            f"Epoch {epoch:02d}/{epochs} | train_loss: {train_nll:.4f} | "
            f"val_loss: {val_nll:.4f} | val_ppl: {val_ppl:.2f} | lr: {current_lr:.6f}{improved}",
            flush=True,
        )

    train_time = round(time.time() - start_time, 2)

    # Restore best weights, save once to disk, and evaluate on held-out test set
    model.load_state_dict(best_state)
    model.config.use_cache = True
    model.save_pretrained(str(save_dir))
    tokenizer.save_pretrained(str(save_dir))
    test_nll, test_bits, test_ppl = evaluate_mt5_loss(model, test_loader, device, use_bf16)

    meta = {
        "base_model": BASE_MODEL_NAME,
        "tokenizer_type": "SentencePiece Unigram (250,112 vocab)",
        "param_count": param_count,
        "epochs": epochs,
        "best_epoch": best_epoch,
        "batch_size": batch_size,
        "grad_accum": grad_accum,
        "effective_batch_size": batch_size * grad_accum,
        "lr": lr,
        "bf16": use_bf16,
        "seed": SEED,
        "metrics": {
            "best_val_loss": best_val_loss,
            "test_loss": test_nll,
            "test_bits_per_token": test_bits,
            "test_ppl": test_ppl,
            "train_time_sec": train_time,
        },
        "history": history,
    }
    (save_dir / "training_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    print(
        f"\nSaved best mT5-small (epoch {best_epoch}) to {save_dir}\n"
        f"Best Val Loss: {best_val_loss:.4f} | Test Loss: {test_nll:.4f} | "
        f"Test Bits/Tok: {test_bits:.4f} | Test PPL: {test_ppl:.2f} | Time: {train_time}s"
    )
    return meta["metrics"]


class MT5Generator:
    """Inference wrapper for fine-tuned mT5-small supporting multiple decoding strategies."""

    def __init__(self, model_dir: Path, device: str = None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(str(model_dir), local_files_only=True, use_kernels=False).to(self.device).eval()
        meta_file = model_dir / "training_meta.json"
        self.meta = json.loads(meta_file.read_text(encoding="utf-8")) if meta_file.exists() else {}

    def generate(
        self,
        telemetry: Dict[str, Any],
        linearized_input: str = None,
        strategy: str = "beam",
        max_new_tokens: int = 64,
        seed: int = 42,
    ) -> Dict[str, Any]:
        """
        Generates structured title and micro-summary.
        strategy:
          - 'greedy'   : num_beams=1, do_sample=False (Course Week 4 Slide 46-48)
          - 'beam'     : num_beams=4, no_repeat_ngram_size=3, repetition_penalty=1.15
          - 'sampling' : do_sample=True, top_p=0.9, temperature=0.85
        """
        inp = normalize_nfc(linearized_input or linearize_telemetry(telemetry))
        enc = self.tokenizer(inp, return_tensors="pt", max_length=96, truncation=True).to(self.device)

        gen_kwargs: Dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "no_repeat_ngram_size": 3,
            "repetition_penalty": 1.15,
        }

        if strategy == "greedy":
            gen_kwargs.update({"num_beams": 1, "do_sample": False})
        elif strategy == "sampling":
            torch.manual_seed(seed)
            if self.device.type == "cuda":
                torch.cuda.manual_seed_all(seed)
            gen_kwargs.update({"do_sample": True, "top_p": 0.9, "temperature": 0.85, "num_beams": 1})
        else:  # beam (default)
            gen_kwargs.update({"num_beams": 4, "early_stopping": True, "do_sample": False})

        with torch.no_grad():
            out_ids = self.model.generate(**enc, **gen_kwargs)

        raw_txt = self.tokenizer.decode(out_ids[0], skip_special_tokens=True)
        parsed = parse_structured_output(raw_txt)
        parsed["strategy"] = strategy
        return parsed


if __name__ == "__main__":
    train_mt5()
