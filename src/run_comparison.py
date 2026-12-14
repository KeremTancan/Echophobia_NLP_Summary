"""
Comprehensive Benchmark, Ablation, Stress-Test, and Error Analysis Pipeline
Evaluates all 3 approaches on the held-out Echophobia test set (32 scenarios),
OOD stress test (12 unseen extreme scenarios), and Targeted Minimal Pairs (6 contrast pairs):
  1. Baseline: Rule-Based Slot-Filling Generator
  2. Neural Scratch: PyTorch BiGRU Seq2Seq + Bahdanau Attention (word-level vocab)
  3. Pretrained Transformer: Fine-tuned google/mt5-small (SentencePiece Unigram)
     + Decoding Strategy Ablation: Greedy vs. Beam Search vs. Top-p Sampling (Week 4 Slides 46-48)

Saves structured JSON results to data/evaluation_results.json and prints summary tables.
"""

import sys
import json
import time
from pathlib import Path
from typing import List, Dict, Any

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from baseline.rule_based_generator import RuleBasedGenerator
from models.train_seq2seq import Seq2SeqGenerator
from models.train_mt5 import MT5Generator
from evaluation.metrics import evaluate_generated_texts
from evaluation.faithfulness import evaluate_faithfulness_corpus, check_single_faithfulness


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def evaluate_model_on_split(
    name: str,
    generate_fn,
    records: List[Dict[str, Any]],
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    predictions = []
    oov_total = 0
    oov_records = 0

    for item in records:
        pred = generate_fn(item)
        predictions.append(pred)
        if pred.get("oov_tokens"):
            oov_total += len(pred["oov_tokens"])
            oov_records += 1

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    avg_latency_ms = round(elapsed_ms / max(1, len(records)), 2)

    nlp_metrics = evaluate_generated_texts(predictions, records)
    faith_metrics = evaluate_faithfulness_corpus(predictions, records)

    detailed_outputs = []
    for rec, pred in zip(records, predictions):
        audit = check_single_faithfulness(pred, rec["telemetry"])
        detailed_outputs.append({
            "match_id": rec["match_id"],
            "scenario_type": rec.get("scenario_type", ""),
            "linearized_input": rec.get("linearized_input", ""),
            "telemetry": rec["telemetry"],
            "title": pred["title"],
            "summary": pred["summary"],
            "full_text": pred["full_text"],
            "is_faithful": audit["is_faithful"],
            "errors": audit["errors"],
            "omissions": audit["omissions"],
            "oov_tokens": pred.get("oov_tokens", []),
            "ref_1": rec["references"][0]["full_text"] if rec.get("references") else None,
        })

    return {
        "model_name": name,
        "avg_latency_ms": avg_latency_ms,
        "oov_total_tokens": oov_total,
        "oov_affected_records": oov_records,
        "metrics": nlp_metrics,
        "faithfulness": faith_metrics,
        "predictions": detailed_outputs,
    }


def evaluate_minimal_pairs(
    models: Dict[str, Any],
    minimal_pairs: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Course Week 1 Slide 56 (Hedefli Sınama Çiftleri):
    Checks whether changing a single telemetry field yields two distinct, individually faithful outputs.
    """
    pair_results: Dict[str, Any] = {}
    for m_key, gen_fn in models.items():
        passed = 0
        cases = []
        for pair in minimal_pairs:
            out_a = gen_fn(pair["item_a"])
            out_b = gen_fn(pair["item_b"])
            audit_a = check_single_faithfulness(out_a, pair["item_a"]["telemetry"])
            audit_b = check_single_faithfulness(out_b, pair["item_b"]["telemetry"])
            changed = out_a["full_text"].strip() != out_b["full_text"].strip()
            both_faithful = audit_a["is_faithful"] and audit_b["is_faithful"]
            ok = changed and both_faithful
            if ok:
                passed += 1
            cases.append({
                "pair_id": pair["pair_id"],
                "changed_field": pair["changed_field"],
                "description": pair["description"],
                "output_a": out_a["full_text"],
                "output_b": out_b["full_text"],
                "changed": changed,
                "faithful_a": audit_a["is_faithful"],
                "faithful_b": audit_b["is_faithful"],
                "errors_a": audit_a["errors"],
                "errors_b": audit_b["errors"],
                "passed": ok,
            })
        pair_results[m_key] = {
            "passed_count": passed,
            "total_pairs": len(minimal_pairs),
            "pass_rate_percent": round(passed / max(1, len(minimal_pairs)) * 100.0, 2),
            "cases": cases,
        }
    return pair_results


def print_summary_table(test_res: Dict[str, Any]) -> None:
    keys = ["baseline", "seq2seq_attention", "mt5_beam"]
    labels = {
        "baseline": "Kural Tabanlı (Baseline)",
        "seq2seq_attention": "BiGRU Seq2Seq+Attn",
        "mt5_beam": "mT5-small (Beam=4)",
    }

    print("\n" + "=" * 95)
    print("TEST KÜMESİ (N=32) ANA KARŞILAŞTIRMA TABLOSU")
    print("=" * 95)
    header = f"{'Ölçüt':<32} | " + " | ".join(f"{labels[k]:^18}" for k in keys)
    print(header)
    print("-" * len(header))

    def row(title: str, fn):
        vals = " | ".join(f"{fn(test_res[k]):^18}" for k in keys)
        print(f"{title:<32} | {vals}")

    row("BLEU (sacrebleu)", lambda r: f"{r['metrics']['bleu']:.2f}")
    row("ROUGE-1 F1", lambda r: f"{r['metrics']['rouge_1']:.4f}")
    row("ROUGE-L F1", lambda r: f"{r['metrics']['rouge_L']:.4f}")
    row("Distinct-1 (Kelime Çeşitliliği)", lambda r: f"{r['metrics']['distinct_1']:.4f}")
    row("Distinct-2 (2-gram Çeşitliliği)", lambda r: f"{r['metrics']['distinct_2']:.4f}")
    row("Benzersiz Başlık Sayısı", lambda r: f"{r['metrics']['unique_titles_count']}")
    row("Sayısal Sadakat (%)", lambda r: f"%{r['faithfulness']['faithfulness_rate_percent']:.1f}")
    row("Halüsinasyon Oranı (%)", lambda r: f"%{r['faithfulness']['hallucination_rate_percent']:.1f}")
    row("Ort. Atlanan Bilgi (0-4)", lambda r: f"{r['faithfulness']['avg_omissions_per_match']:.2f}")
    row("Atlanan Bilgi Oranı (%)", lambda r: f"%{r['faithfulness']['omission_rate_percent']:.1f}")
    row("Tekrar Hatası (Adet)", lambda r: f"{r['faithfulness']['repetition_count']}")
    row("Ort. Başlık Uzunluğu (Sözcük)", lambda r: f"{r['metrics']['title_length']['avg_words']:.2f}")
    row("Ort. Özet Uzunluğu (Sözcük)", lambda r: f"{r['metrics']['summary_length']['avg_words']:.2f}")
    row("Uzunluk İhlali (>20 Sözcük)", lambda r: f"{r['metrics']['summary_length']['violation_count']}")
    row("Ort. Çıkarım Süresi (ms)", lambda r: f"{r['avg_latency_ms']:.1f}")


def main() -> None:
    project_root = SRC_DIR.parent
    proc_dir = project_root / "data" / "processed"
    models_dir = project_root / "models_saved"

    test_data = load_json(proc_dir / "test.json")
    ood_data = load_json(proc_dir / "ood_stress_test.json")
    minimal_pairs = load_json(proc_dir / "minimal_pairs_test.json")
    role_intros = load_json(proc_dir / "role_intros.json")

    print(f"Loaded: Test={len(test_data)}, OOD={len(ood_data)}, MinimalPairs={len(minimal_pairs)}, RoleIntros={len(role_intros)}")

    # Initialize all 3 systems
    baseline = RuleBasedGenerator()
    seq2seq = Seq2SeqGenerator(models_dir / "seq2seq_attention.pt")
    mt5 = MT5Generator(models_dir / "mt5_echophobia")

    generators_main = {
        "baseline": lambda item: baseline.generate(item["telemetry"]),
        "seq2seq_attention": lambda item: seq2seq.generate(item["telemetry"], item.get("linearized_input")),
        "mt5_beam": lambda item: mt5.generate(item["telemetry"], item.get("linearized_input"), strategy="beam"),
    }

    generators_decoding = {
        "mt5_greedy": lambda item: mt5.generate(item["telemetry"], item.get("linearized_input"), strategy="greedy"),
        "mt5_beam": lambda item: mt5.generate(item["telemetry"], item.get("linearized_input"), strategy="beam"),
        "mt5_sampling": lambda item: mt5.generate(item["telemetry"], item.get("linearized_input"), strategy="sampling", seed=42),
    }

    print("\n[1/4] Evaluating all 3 models on held-out Test Set (N=32)...")
    test_results = {
        k: evaluate_model_on_split(k, fn, test_data) for k, fn in generators_main.items()
    }

    print("[2/4] Running Decoding Strategy Ablation on mT5-small (Greedy vs. Beam vs. Sampling)...")
    decoding_ablation = {
        "mt5_greedy": evaluate_model_on_split("mt5_greedy", generators_decoding["mt5_greedy"], test_data),
        "mt5_beam": test_results["mt5_beam"],
        "mt5_sampling": evaluate_model_on_split("mt5_sampling", generators_decoding["mt5_sampling"], test_data),
    }

    print("[3/4] Running Out-of-Distribution (OOD) Stress Test (N=12)...")
    ood_results = {
        k: evaluate_model_on_split(k, fn, ood_data) for k, fn in generators_main.items()
    }

    print("[4/4] Running Targeted Minimal Pairs Test (N=6 contrast pairs)...")
    minimal_pair_results = evaluate_minimal_pairs(generators_main, minimal_pairs)

    print_summary_table(test_results)

    print("\n--- DECODING ABLATION (mT5-small on Test N=32) ---")
    for dk in ["mt5_greedy", "mt5_beam", "mt5_sampling"]:
        r = decoding_ablation[dk]
        print(
            f"  {dk:<14} | BLEU={r['metrics']['bleu']:5.2f} | ROUGE-L={r['metrics']['rouge_L']:.4f} | "
            f"Dist-2={r['metrics']['distinct_2']:.4f} | Faith=%{r['faithfulness']['faithfulness_rate_percent']:5.1f} | "
            f"Omit={r['faithfulness']['avg_omissions_per_match']:.2f}"
        )

    print("\n--- OOD STRESS TEST (N=12 Extreme Scenarios) ---")
    for k in ["baseline", "seq2seq_attention", "mt5_beam"]:
        r = ood_results[k]
        print(
            f"  {k:<18} | Faith=%{r['faithfulness']['faithfulness_rate_percent']:5.1f} | "
            f"Halluc=%{r['faithfulness']['hallucination_rate_percent']:5.1f} | "
            f"Omit={r['faithfulness']['avg_omissions_per_match']:.2f} | "
            f"Dist-2={r['metrics']['distinct_2']:.4f} | OOV_tokens={r['oov_total_tokens']}"
        )

    print("\n--- TARGETED MINIMAL PAIRS (N=6 Contrast Pairs) ---")
    for k in ["baseline", "seq2seq_attention", "mt5_beam"]:
        r = minimal_pair_results[k]
        print(f"  {k:<18} | Passed: {r['passed_count']}/{r['total_pairs']} (%{r['pass_rate_percent']:.1f})")

    output_bundle = {
        "metadata": {
            "test_size": len(test_data),
            "ood_size": len(ood_data),
            "minimal_pairs_size": len(minimal_pairs),
            "role_intros_size": len(role_intros),
            "seq2seq_training": {
                "config": seq2seq.config,
                "metrics": seq2seq.metrics,
            },
            "mt5_training": {
                "base_model": mt5.meta.get("base_model", "google/mt5-small"),
                "param_count": mt5.meta.get("param_count"),
                "best_epoch": mt5.meta.get("best_epoch"),
                "metrics": mt5.meta.get("metrics", {}),
            },
        },
        "test_results": test_results,
        "decoding_ablation": decoding_ablation,
        "ood_results": ood_results,
        "minimal_pairs": minimal_pair_results,
    }

    results_path = project_root / "data" / "evaluation_results.json"
    results_path.write_text(json.dumps(output_bundle, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nFull benchmark results saved to: {results_path}")


if __name__ == "__main__":
    main()
