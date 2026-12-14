"""
Evaluation Metrics Module for Echophobia NLP Summary
Computes corpus-level BLEU (sacrebleu), ROUGE-1 / ROUGE-L F1 (rouge-score),
Distinct-1 / Distinct-2 lexical diversity, and 10-second screen length compliance.
"""

from typing import List, Dict, Any
from text_utils import tokenize_words, normalize_nfc


def calculate_distinct_n(texts: List[str], n: int = 1) -> float:
    """Computes Distinct-N: ratio of unique n-grams to total n-grams across corpus."""
    total_ngrams = 0
    unique_ngrams = set()

    for text in texts:
        tokens = tokenize_words(text)
        if len(tokens) < n:
            continue
        for i in range(len(tokens) - n + 1):
            unique_ngrams.add(tuple(tokens[i : i + n]))
            total_ngrams += 1

    if total_ngrams == 0:
        return 0.0
    return round(len(unique_ngrams) / total_ngrams, 4)


def calculate_length_stats(texts: List[str], max_allowed: int) -> Dict[str, Any]:
    """Computes average, min, max word counts and constraint violation rate."""
    if not texts:
        return {"avg_words": 0.0, "min_words": 0, "max_words": 0, "violation_count": 0, "violation_rate_percent": 0.0}
    lengths = [len(tokenize_words(t)) for t in texts]
    violations = sum(1 for l in lengths if l > max_allowed or l == 0)
    return {
        "avg_words": round(sum(lengths) / len(lengths), 2),
        "min_words": min(lengths),
        "max_words": max(lengths),
        "violation_count": violations,
        "violation_rate_percent": round(violations / len(lengths) * 100.0, 2),
    }


def compute_rouge_scores(predictions: List[str], references: List[List[str]]) -> Dict[str, float]:
    """Computes multi-reference ROUGE-1 and ROUGE-L F1 using official rouge-score library."""
    from rouge_score import rouge_scorer

    # Custom Turkish-friendly tokenizer via whitespace/unicode word regex
    class UnicodeTokenizer:
        def tokenize(self, text: str) -> List[str]:
            return tokenize_words(text)

    scorer = rouge_scorer.RougeScorer(["rouge1", "rougeL"], use_stemmer=False, tokenizer=UnicodeTokenizer())
    r1_list, rl_list = [], []
    for pred, refs in zip(predictions, references):
        best_r1, best_rl = 0.0, 0.0
        p_norm = normalize_nfc(pred)
        for ref in refs:
            scores = scorer.score(normalize_nfc(ref), p_norm)
            best_r1 = max(best_r1, scores["rouge1"].fmeasure)
            best_rl = max(best_rl, scores["rougeL"].fmeasure)
        r1_list.append(best_r1)
        rl_list.append(best_rl)

    return {
        "rouge_1": round(sum(r1_list) / max(1, len(r1_list)), 4),
        "rouge_L": round(sum(rl_list) / max(1, len(rl_list)), 4),
    }


def compute_bleu_score(predictions: List[str], references: List[List[str]]) -> float:
    """Computes corpus BLEU using sacrebleu over multi-reference streams."""
    import sacrebleu

    norm_preds = [normalize_nfc(p) for p in predictions]
    num_refs = max(len(r) for r in references)
    transposed_refs = [
        [normalize_nfc(r[i] if i < len(r) else r[0]) for r in references]
        for i in range(num_refs)
    ]
    bleu = sacrebleu.corpus_bleu(norm_preds, transposed_refs)
    return round(bleu.score, 2)


def evaluate_generated_texts(
    predictions: List[Dict[str, str]],
    dataset_records: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Evaluates predictions against multi-reference dataset records.
    If dataset_records has no 'references' (e.g., OOD stress test), skips BLEU/ROUGE
    and computes diversity + length metrics only.
    """
    pred_titles = [p.get("title", "") for p in predictions]
    pred_summaries = [p.get("summary", "") for p in predictions]
    pred_fulls = [p.get("full_text", "") for p in predictions]

    has_refs = bool(dataset_records) and all("references" in item and item["references"] for item in dataset_records)

    metrics: Dict[str, Any] = {
        "distinct_1": calculate_distinct_n(pred_fulls, n=1),
        "distinct_2": calculate_distinct_n(pred_fulls, n=2),
        "title_distinct_1": calculate_distinct_n(pred_titles, n=1),
        "summary_distinct_2": calculate_distinct_n(pred_summaries, n=2),
        "unique_titles_count": len({normalize_nfc(t).upper() for t in pred_titles if t}),
        "title_length": calculate_length_stats(pred_titles, max_allowed=4),
        "summary_length": calculate_length_stats(pred_summaries, max_allowed=20),
    }

    if has_refs:
        ref_fulls = [[r["full_text"] for r in item["references"]] for item in dataset_records]
        ref_summaries = [[r["summary"] for r in item["references"]] for item in dataset_records]
        rouge_full = compute_rouge_scores(pred_fulls, ref_fulls)
        rouge_sum = compute_rouge_scores(pred_summaries, ref_summaries)
        bleu_full = compute_bleu_score(pred_fulls, ref_fulls)
        bleu_sum = compute_bleu_score(pred_summaries, ref_summaries)

        metrics.update({
            "bleu": bleu_full,
            "summary_bleu": bleu_sum,
            "rouge_1": rouge_full["rouge_1"],
            "rouge_L": rouge_full["rouge_L"],
            "summary_rouge_1": rouge_sum["rouge_1"],
            "summary_rouge_L": rouge_sum["rouge_L"],
        })

    return metrics
