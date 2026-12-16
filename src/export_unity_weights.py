"""
Exports the trained PyTorch BiGRU Seq2Seq + Bahdanau Attention model
(models_saved/seq2seq_attention.pt) into a compact, zero-dependency binary format
for 100% offline inference inside Unity (CodeName_Echo).

Outputs:
  - seq2seq_weights.bin : Header + raw contiguous float16 (or float32) weights
  - seq2seq_vocab.json  : Source/target vocabularies + tensor manifest + config
"""

import argparse
import json
import os
import struct
import sys
from pathlib import Path
from typing import List

import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from linearizer import linearize_telemetry
from models.pytorch_seq2seq import Decoder, Encoder, Seq2Seq, EOS_IDX, PAD_IDX, SOS_IDX, UNK_IDX
from text_utils import detokenize_seq2seq, parse_structured_output, tokenize_seq2seq

# Fixed canonical tensor order expected by EchophobiaSeq2SeqInference.cs
TENSOR_ORDER: List[str] = [
    "encoder.embedding.weight",
    "encoder.rnn.weight_ih_l0",
    "encoder.rnn.weight_hh_l0",
    "encoder.rnn.bias_ih_l0",
    "encoder.rnn.bias_hh_l0",
    "encoder.rnn.weight_ih_l0_reverse",
    "encoder.rnn.weight_hh_l0_reverse",
    "encoder.rnn.bias_ih_l0_reverse",
    "encoder.rnn.bias_hh_l0_reverse",
    "encoder.fc.weight",
    "encoder.fc.bias",
    "decoder.attention.attn.weight",
    "decoder.attention.attn.bias",
    "decoder.attention.v.weight",
    "decoder.embedding.weight",
    "decoder.rnn.weight_ih_l0",
    "decoder.rnn.weight_hh_l0",
    "decoder.rnn.bias_ih_l0",
    "decoder.rnn.bias_hh_l0",
    "decoder.fc_out.weight",
    "decoder.fc_out.bias",
]


def _decode_with_model(model: Seq2Seq, src_stoi: dict, tgt_itos: list, text: str) -> str:
    tokens = tokenize_seq2seq(text)
    ids = [SOS_IDX] + [src_stoi.get(t, UNK_IDX) for t in tokens] + [EOS_IDX]
    src_tensor = torch.tensor([ids], dtype=torch.long)
    out_ids = model.generate(src_tensor, max_len=45)
    out_tokens = [tgt_itos[i] for i in out_ids if i not in (PAD_IDX, SOS_IDX, EOS_IDX)]
    return detokenize_seq2seq(out_tokens)


def _extract_vocab(vocab_dict: dict) -> tuple[dict, list]:
    stoi = dict(vocab_dict["word2idx"])
    size = max(stoi.values()) + 1
    itos = [""] * size
    for tok, idx in stoi.items():
        itos[int(idx)] = tok
    return stoi, itos


def check_fp16_parity(ckpt: dict, test_json_path: Path) -> tuple[int, int]:
    cfg = ckpt["config"]
    src_stoi, _ = _extract_vocab(ckpt["src_vocab"])
    _, tgt_itos = _extract_vocab(ckpt["tgt_vocab"])

    def build_model(state_dict):
        enc = Encoder(cfg["src_vocab_size"], cfg["emb_dim"], cfg["hid_dim"], cfg["hid_dim"], dropout=0.0)
        dec = Decoder(cfg["tgt_vocab_size"], cfg["emb_dim"], cfg["hid_dim"], cfg["hid_dim"], dropout=0.0)
        m = Seq2Seq(enc, dec, torch.device("cpu"))
        m.load_state_dict(state_dict)
        m.eval()
        return m

    sd_fp32 = ckpt["model_state"]
    sd_fp16 = {k: v.detach().cpu().half().float() for k, v in sd_fp32.items()}

    m32 = build_model(sd_fp32)
    m16 = build_model(sd_fp16)

    with open(test_json_path, "r", encoding="utf-8") as f:
        records = json.load(f)

    exact = 0
    for rec in records:
        lin = linearize_telemetry(rec["telemetry"])
        o32 = _decode_with_model(m32, src_stoi, tgt_itos, lin)
        o16 = _decode_with_model(m16, src_stoi, tgt_itos, lin)
        if o32 == o16:
            exact += 1
    return exact, len(records)


def export_model(ckpt_path: Path, out_dirs: List[Path], dtype_bits: int = 16) -> None:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ckpt["model_state"]
    cfg = ckpt["config"]

    missing = [k for k in TENSOR_ORDER if k not in sd]
    extra = [k for k in sd.keys() if k not in TENSOR_ORDER]
    if missing or extra:
        raise RuntimeError(f"Tensor mismatch! missing={missing}, extra={extra}")

    test_json = PROJECT_ROOT / "data" / "processed" / "test.json"
    if dtype_bits == 16 and test_json.exists():
        exact, total = check_fp16_parity(ckpt, test_json)
        print(f"[Parity] fp16 vs fp32 exact match on test set: {exact}/{total}")
        if exact < total:
            print("[Parity] Falling back to fp32 for 100% bit-exact output parity.")
            dtype_bits = 32

    np_dtype = np.float16 if dtype_bits == 16 else np.float32
    header = struct.pack(
        "<4s7I",
        b"ENLP",
        1,  # format version
        int(cfg["src_vocab_size"]),
        int(cfg["tgt_vocab_size"]),
        int(cfg["emb_dim"]),
        int(cfg["hid_dim"]),
        len(TENSOR_ORDER),
        int(dtype_bits),
    )

    manifest = []
    chunks = [header]
    byte_offset = len(header)

    for name in TENSOR_ORDER:
        arr = sd[name].detach().cpu().numpy().astype(np_dtype, copy=False)
        raw = np.ascontiguousarray(arr).tobytes()
        manifest.append(
            {
                "name": name,
                "shape": list(arr.shape),
                "count": int(arr.size),
                "byte_offset": byte_offset,
                "byte_length": len(raw),
            }
        )
        chunks.append(raw)
        byte_offset += len(raw)

    bin_bytes = b"".join(chunks)

    _, src_itos = _extract_vocab(ckpt["src_vocab"])
    _, tgt_itos = _extract_vocab(ckpt["tgt_vocab"])

    vocab_payload = {
        "format_version": 1,
        "dtype_bits": dtype_bits,
        "src_vocab_size": int(cfg["src_vocab_size"]),
        "tgt_vocab_size": int(cfg["tgt_vocab_size"]),
        "emb_dim": int(cfg["emb_dim"]),
        "hid_dim": int(cfg["hid_dim"]),
        "pad_idx": PAD_IDX,
        "sos_idx": SOS_IDX,
        "eos_idx": EOS_IDX,
        "unk_idx": UNK_IDX,
        "src_itos": src_itos,
        "tgt_itos": tgt_itos,
        "tensors": manifest,
    }

    for out_dir in out_dirs:
        out_dir.mkdir(parents=True, exist_ok=True)
        bin_path = out_dir / "seq2seq_weights.bin"
        vocab_path = out_dir / "seq2seq_vocab.json"
        with open(bin_path, "wb") as f:
            f.write(bin_bytes)
        with open(vocab_path, "w", encoding="utf-8") as f:
            json.dump(vocab_payload, f, ensure_ascii=False, indent=2)
        print(
            f"[Exported] {bin_path} ({len(bin_bytes) / (1024 * 1024):.2f} MB, fp{dtype_bits}) "
            f"+ {vocab_path} ({vocab_path.stat().st_size / 1024:.1f} KB)"
        )


def main():
    parser = argparse.ArgumentParser(description="Export BiGRU Seq2Seq+Attention weights for Unity.")
    parser.add_argument(
        "--ckpt",
        type=Path,
        default=PROJECT_ROOT / "models_saved" / "seq2seq_attention.pt",
    )
    parser.add_argument(
        "--unity-dir",
        type=Path,
        default=Path(r"c:\Users\tanca\OneDrive\Belgeler\GitHub\CodeName_Echo\Assets\StreamingAssets\EchophobiaNLP"),
    )
    parser.add_argument("--dtype", type=int, choices=[16, 32], default=16)
    args = parser.parse_args()

    out_dirs = [args.unity_dir, PROJECT_ROOT / "models_saved" / "unity_export"]
    export_model(args.ckpt, out_dirs, dtype_bits=args.dtype)


if __name__ == "__main__":
    main()
