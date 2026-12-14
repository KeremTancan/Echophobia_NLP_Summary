"""
Reproducible Training & Inference Script for PyTorch BiGRU Seq2Seq + Bahdanau Attention.
- Builds vocabulary strictly from train.json (zero data leakage, Week 2 Slide 52).
- Uses Unicode NFC + Turkish-aware tokenization (Week 2 Slide 34 & Week 3 Slide 8).
- Tracks token-level Cross-Entropy loss, bits/token (log2), and Perplexity on val.json (Week 4).
- Saves best checkpoint by validation loss to models_saved/seq2seq_attention.pt.
"""

import sys
import json
import math
import time
import random
from pathlib import Path
from typing import List, Dict, Any, Tuple

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

# Ensure src/ is importable
SRC_DIR = Path(__file__).resolve().parent.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from text_utils import parse_structured_output, tokenize_seq2seq
from linearizer import linearize_telemetry
from models.seq2seq_model import Vocabulary, build_vocabularies
from models.pytorch_seq2seq import Encoder, Decoder, Seq2Seq, PAD_IDX, SOS_IDX, EOS_IDX, UNK_IDX


SEED = 42


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class TelemetrySeq2SeqDataset(Dataset):
    """Expands each scenario with its 2 human references into (src_ids, tgt_ids) pairs."""

    def __init__(self, records: List[Dict[str, Any]], src_vocab: Vocabulary, tgt_vocab: Vocabulary):
        self.pairs: List[Tuple[List[int], List[int]]] = []
        for item in records:
            src_ids = src_vocab.encode(item["linearized_input"], add_sos_eos=False)
            for ref in item["references"]:
                tgt_seq = ref.get("target_seq", f"BAŞLIK: {ref['title']} | ÖZET: {ref['summary']}")
                tgt_ids = tgt_vocab.encode(tgt_seq, add_sos_eos=True)
                self.pairs.append((src_ids, tgt_ids))

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> Tuple[List[int], List[int]]:
        return self.pairs[idx]


def collate_fn(batch: List[Tuple[List[int], List[int]]]) -> Tuple[torch.Tensor, torch.Tensor]:
    src_max = max(len(x[0]) for x in batch)
    tgt_max = max(len(x[1]) for x in batch)
    src_padded = [x[0] + [PAD_IDX] * (src_max - len(x[0])) for x in batch]
    tgt_padded = [x[1] + [PAD_IDX] * (tgt_max - len(x[1])) for x in batch]
    return torch.tensor(src_padded, dtype=torch.long), torch.tensor(tgt_padded, dtype=torch.long)


def evaluate_loss(model: Seq2Seq, loader: DataLoader, criterion: nn.Module, device: torch.device) -> Tuple[float, float, float]:
    """
    Returns (avg_nll_nats, avg_bits_per_token, perplexity_e) using teacher forcing (ratio=1.0)
    so each position is conditioned on the true prefix (Course Week 4, Slide 37).
    """
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    with torch.no_grad():
        for src, tgt in loader:
            src, tgt = src.to(device), tgt.to(device)
            outputs = model(src, tgt, teacher_forcing_ratio=1.0)
            output_dim = outputs.shape[-1]
            logits = outputs[:, 1:, :].reshape(-1, output_dim)
            targets = tgt[:, 1:].reshape(-1)
            non_pad = (targets != PAD_IDX).sum().item()
            loss = criterion(logits, targets)
            total_loss += loss.item() * non_pad
            total_tokens += non_pad
    avg_nll = total_loss / max(1, total_tokens)
    bits_per_tok = avg_nll / math.log(2.0)
    ppl = math.exp(min(avg_nll, 20.0))
    return round(avg_nll, 4), round(bits_per_tok, 4), round(ppl, 4)


def train_seq2seq(
    epochs: int = 45,
    batch_size: int = 16,
    emb_dim: int = 128,
    hid_dim: int = 256,
    dropout: float = 0.2,
    lr: float = 1.5e-3,
) -> Dict[str, Any]:
    set_seed(SEED)
    project_root = SRC_DIR.parent
    proc_dir = project_root / "data" / "processed"
    save_dir = project_root / "models_saved"
    save_dir.mkdir(parents=True, exist_ok=True)

    train_data = json.loads((proc_dir / "train.json").read_text(encoding="utf-8"))
    val_data = json.loads((proc_dir / "val.json").read_text(encoding="utf-8"))
    test_data = json.loads((proc_dir / "test.json").read_text(encoding="utf-8"))

    # Vocabularies strictly from training set (zero data leakage)
    src_vocab, tgt_vocab = build_vocabularies(train_data)
    print(f"Source Vocab Size: {len(src_vocab)} | Target Vocab Size: {len(tgt_vocab)}")

    train_ds = TelemetrySeq2SeqDataset(train_data, src_vocab, tgt_vocab)
    val_ds = TelemetrySeq2SeqDataset(val_data, src_vocab, tgt_vocab)
    test_ds = TelemetrySeq2SeqDataset(test_data, src_vocab, tgt_vocab)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training BiGRU Seq2Seq+Attention on: {device}")

    enc = Encoder(len(src_vocab), emb_dim, hid_dim, hid_dim, dropout)
    dec = Decoder(len(tgt_vocab), emb_dim, hid_dim, hid_dim, dropout)
    model = Seq2Seq(enc, dec, device).to(device)
    param_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable Parameters: {param_count:,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=6)
    criterion = nn.CrossEntropyLoss(ignore_index=PAD_IDX)

    best_val_loss = float("inf")
    best_state = None
    history = []
    start_time = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        tf_ratio = max(0.3, 0.85 - (epoch / epochs) * 0.5)
        train_loss_sum = 0.0
        train_tokens = 0

        for src, tgt in train_loader:
            src, tgt = src.to(device), tgt.to(device)
            optimizer.zero_grad()
            outputs = model(src, tgt, teacher_forcing_ratio=tf_ratio)
            output_dim = outputs.shape[-1]
            logits = outputs[:, 1:, :].reshape(-1, output_dim)
            targets = tgt[:, 1:].reshape(-1)
            loss = criterion(logits, targets)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            non_pad = (targets != PAD_IDX).sum().item()
            train_loss_sum += loss.item() * non_pad
            train_tokens += non_pad

        train_nll = round(train_loss_sum / max(1, train_tokens), 4)
        val_nll, val_bits, val_ppl = evaluate_loss(model, val_loader, criterion, device)
        scheduler.step(val_nll)
        current_lr = optimizer.param_groups[0]["lr"]

        history.append({
            "epoch": epoch,
            "train_loss": train_nll,
            "val_loss": val_nll,
            "val_bits_per_token": val_bits,
            "val_ppl": val_ppl,
            "lr": round(current_lr, 6),
        })

        if val_nll < best_val_loss:
            best_val_loss = val_nll
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            print(
                f"Epoch {epoch:02d}/{epochs} | train_loss: {train_nll:.4f} | "
                f"val_loss: {val_nll:.4f} | val_ppl: {val_ppl:.2f} | lr: {current_lr:.6f}"
            )

    train_time = round(time.time() - start_time, 2)
    model.load_state_dict(best_state)
    test_nll, test_bits, test_ppl = evaluate_loss(model, test_loader, criterion, device)

    ckpt_path = save_dir / "seq2seq_attention.pt"
    ckpt = {
        "model_state": best_state,
        "src_vocab": src_vocab.to_dict(),
        "tgt_vocab": tgt_vocab.to_dict(),
        "config": {
            "emb_dim": emb_dim,
            "hid_dim": hid_dim,
            "dropout": dropout,
            "param_count": param_count,
            "src_vocab_size": len(src_vocab),
            "tgt_vocab_size": len(tgt_vocab),
            "seed": SEED,
        },
        "metrics": {
            "best_val_loss": best_val_loss,
            "test_loss": test_nll,
            "test_bits_per_token": test_bits,
            "test_ppl": test_ppl,
            "train_time_sec": train_time,
        },
        "history": history,
    }
    torch.save(ckpt, ckpt_path)
    print(
        f"\nSaved Seq2Seq checkpoint to {ckpt_path}\n"
        f"Best Val Loss: {best_val_loss:.4f} | Test Loss: {test_nll:.4f} | "
        f"Test Bits/Tok: {test_bits:.4f} | Test PPL: {test_ppl:.2f} | Time: {train_time}s"
    )
    return ckpt["metrics"]


class Seq2SeqGenerator:
    """Inference wrapper for trained PyTorch BiGRU Seq2Seq + Bahdanau Attention."""

    def __init__(self, checkpoint_path: Path, device: str = None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        ckpt = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        self.src_vocab = Vocabulary.from_dict(ckpt["src_vocab"])
        self.tgt_vocab = Vocabulary.from_dict(ckpt["tgt_vocab"])
        self.config = ckpt["config"]
        self.metrics = ckpt.get("metrics", {})
        self.history = ckpt.get("history", [])

        enc = Encoder(len(self.src_vocab), self.config["emb_dim"], self.config["hid_dim"], self.config["hid_dim"], self.config["dropout"])
        dec = Decoder(len(self.tgt_vocab), self.config["emb_dim"], self.config["hid_dim"], self.config["hid_dim"], self.config["dropout"])
        self.model = Seq2Seq(enc, dec, self.device).to(self.device)
        self.model.load_state_dict(ckpt["model_state"])
        self.model.eval()

    def generate(self, telemetry: Dict[str, Any], linearized_input: str = None, max_len: int = 45) -> Dict[str, Any]:
        inp = linearized_input or linearize_telemetry(telemetry)
        tokens = tokenize_seq2seq(inp)
        oov_tokens = [t for t in tokens if t not in self.src_vocab.word2idx]
        ids = self.src_vocab.encode(inp, add_sos_eos=False)
        src_t = torch.tensor([ids], dtype=torch.long, device=self.device)
        out_ids = self.model.generate(src_t, max_len=max_len)
        raw_out = self.tgt_vocab.decode(out_ids)
        parsed = parse_structured_output(raw_out)
        parsed["oov_tokens"] = oov_tokens
        return parsed


if __name__ == "__main__":
    train_seq2seq()
