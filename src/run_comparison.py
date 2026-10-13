"""
Benchmark and Comparison Pipeline for Echophobia NLP Summary
Compares Baseline (Rule-Based Slot Filler) vs. Learned NLP Model (Conditional Data-to-Text).
Evaluates BLEU, ROUGE-1, ROUGE-L, Distinct-1, Distinct-2, Length, and Numerical Faithfulness.
"""

import sys
import json
from pathlib import Path
from typing import List, Dict, Any, Tuple

# Fix Windows console UTF-8 output
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from baseline.rule_based_generator import RuleBasedGenerator
from models.learned_generator import LearnedDataToTextGenerator
from evaluation.metrics import evaluate_generated_texts
from evaluation.faithfulness import evaluate_faithfulness_corpus


def load_dataset(file_path: Path) -> List[Dict[str, Any]]:
    with open(file_path, "r", encoding="utf-8") as f:
        return json.load(f)


def run_baseline_evaluation(test_data: List[Dict[str, Any]]) -> Tuple[List[Dict[str, str]], Dict[str, Any], Dict[str, Any]]:
    generator = RuleBasedGenerator()
    predictions = [generator.generate(item["telemetry"]) for item in test_data]
    nlp_metrics = evaluate_generated_texts(predictions, test_data)
    faith_metrics = evaluate_faithfulness_corpus(predictions, test_data)
    return predictions, nlp_metrics, faith_metrics


def run_learned_evaluation(
    train_data: List[Dict[str, Any]],
    test_data: List[Dict[str, Any]]
) -> Tuple[List[Dict[str, str]], Dict[str, Any], Dict[str, Any]]:
    model = LearnedDataToTextGenerator()
    model.train(train_data)
    predictions = [model.generate(item["telemetry"], seed=42 + i) for i, item in enumerate(test_data)]
    nlp_metrics = evaluate_generated_texts(predictions, test_data)
    faith_metrics = evaluate_faithfulness_corpus(predictions, test_data)
    return predictions, nlp_metrics, faith_metrics


def format_markdown_table(results: Dict[str, Dict[str, Any]]) -> str:
    headers = [
        "Metrik / Değerlendirme Ölçütü",
        "Kural Tabanlı (Baseline)",
        "Öğrenilmiş NLP Modeli",
        "Hedef / İdeal Değer",
        "Yorum ve Analiz"
    ]

    bm = results["baseline"]["metrics"]
    bf = results["baseline"]["faithfulness"]

    lm = results["learned_model"]["metrics"]
    lf = results["learned_model"]["faithfulness"]

    rows = [
        [
            "BLEU Skoru",
            f"{bm['bleu']:.2f}",
            f"{lm['bleu']:.2f}",
            "30.00 - 60.00",
            "Referans metinlerle n-gram örtüşmesi"
        ],
        [
            "ROUGE-1 F1",
            f"{bm['rouge_1']:.4f}",
            f"{lm['rouge_1']:.4f}",
            "0.40 - 0.70",
            "Kelime düzeyinde örtüşme başarısı"
        ],
        [
            "ROUGE-L F1",
            f"{bm['rouge_L']:.4f}",
            f"{lm['rouge_L']:.4f}",
            "0.35 - 0.65",
            "En uzun ortak alt dizi (akıcılık)"
        ],
        [
            "Distinct-1 (Tekil 1-gram)",
            f"{bm['distinct_1']:.4f}",
            f"{lm['distinct_1']:.4f}",
            "> 0.20",
            "Sözcük çeşitliliği (Yüksek = Zengin dil)"
        ],
        [
            "Distinct-2 (Tekil 2-gram)",
            f"{bm['distinct_2']:.4f}",
            f"{lm['distinct_2']:.4f}",
            "> 0.35",
            "İkili ifade zenginliği (Az tekrar)"
        ],
        [
            "Sayısal Sadakat (Faithfulness)",
            f"%{bf['faithfulness_rate_percent']:.1f}",
            f"%{lf['faithfulness_rate_percent']:.1f}",
            "%100.0",
            "Tablodaki verilere sadakat derecesi"
        ],
        [
            "Sayısal Halüsinasyon Oranı",
            f"%{bf['hallucination_rate_percent']:.1f}",
            f"%{lf['hallucination_rate_percent']:.1f}",
            "%0.0",
            "Uydurulan / karıştırılan sayı oranı"
        ],
        [
            "Ort. Başlık Uzunluğu (Sözcük)",
            f"{bm['title_length']['avg_words']}",
            f"{lm['title_length']['avg_words']}",
            "2 - 3 sözcük",
            "Başlık ekran sınırına uygunluk"
        ],
        [
            "Ort. Özet Uzunluğu (Sözcük)",
            f"{bm['summary_length']['avg_words']}",
            f"{lm['summary_length']['avg_words']}",
            "12 - 18 sözcük",
            "10 saniyelik lobi süresine uygunluk"
        ],
    ]

    header_line = "| " + " | ".join(headers) + " |"
    separator_line = "| " + " | ".join(["---"] * len(headers)) + " |"
    table_lines = [header_line, separator_line]
    for row in rows:
        table_lines.append("| " + " | ".join(row) + " |")

    return "\n".join(table_lines)


def main():
    project_root = Path(__file__).resolve().parent.parent
    train_file = project_root / "data" / "processed" / "train.json"
    test_file = project_root / "data" / "processed" / "test.json"

    if not train_file.exists() or not test_file.exists():
        print("Data files not found. Please run data_generator.py first.")
        return

    train_data = load_dataset(train_file)
    test_data = load_dataset(test_file)
    print(f"Loaded {len(train_data)} train scenarios and {len(test_data)} test scenarios.")

    print("\n--- 1. Evaluating Baseline (Rule-Based Generator) ---")
    base_preds, base_metrics, base_faith = run_baseline_evaluation(test_data)

    print("\n--- 2. Evaluating Learned NLP Model (Conditional Data-to-Text) ---")
    learned_preds, learned_metrics, learned_faith = run_learned_evaluation(train_data, test_data)

    results = {
        "baseline": {
            "metrics": base_metrics,
            "faithfulness": base_faith,
            "sample_predictions": base_preds[:3]
        },
        "learned_model": {
            "metrics": learned_metrics,
            "faithfulness": learned_faith,
            "sample_predictions": learned_preds[:3]
        }
    }

    # Save results
    results_path = project_root / "data" / "evaluation_results.json"
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    table_md = format_markdown_table(results)
    print("\n" + table_md)
    print(f"\nDetailed results saved to: {results_path}")


if __name__ == "__main__":
    main()
