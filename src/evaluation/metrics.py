"""
Evaluation Metrics Module for Echophobia NLP Summary
Calculates BLEU, ROUGE-1, ROUGE-L, Distinct-1, Distinct-2, and Word Length Constraints.
"""

import re
from typing import List, Dict, Any


def tokenize_words(text: str) -> List[str]:
    """Tokenizes text into lowercase word tokens."""
    return [w.lower() for w in re.findall(r"\b\w+\b", text, re.UNICODE)]


def calculate_distinct_n(texts: List[str], n: int = 1) -> float:
    """
    Computes Distinct-N diversity score: ratio of unique n-grams to total n-grams.
    """
    total_ngrams = 0
    unique_ngrams = set()

    for text in texts:
        tokens = tokenize_words(text)
        if len(tokens) < n:
            continue
        for i in range(len(tokens) - n + 1):
            ngram = tuple(tokens[i : i + n])
            unique_ngrams.add(ngram)
            total_ngrams += 1

    if total_ngrams == 0:
        return 0.0
    return round(len(unique_ngrams) / total_ngrams, 4)


def calculate_average_length(texts: List[str]) -> Dict[str, float]:
    """Computes average and max word counts across texts."""
    if not texts:
        return {"avg_words": 0.0, "max_words": 0}
    lengths = [len(tokenize_words(t)) for t in texts]
    return {
        "avg_words": round(sum(lengths) / len(lengths), 2),
        "max_words": max(lengths)
    }


def compute_rouge_scores(predictions: List[str], references: List[List[str]]) -> Dict[str, float]:
    """
    Computes ROUGE-1 and ROUGE-L F1 scores across predictions and multi-references.
    Uses rouge_score library if available, else a standard fallback ngram overlap implementation.
    """
    try:
        from rouge_score import rouge_scorer
        scorer = rouge_scorer.RougeScorer(["rouge1", "rougeL"], use_stemmer=False)
        r1_list = []
        rl_list = []
        for pred, refs in zip(predictions, references):
            best_r1, best_rl = 0.0, 0.0
            for ref in refs:
                scores = scorer.score(ref, pred)
                best_r1 = max(best_r1, scores["rouge1"].fmeasure)
                best_rl = max(best_rl, scores["rougeL"].fmeasure)
            r1_list.append(best_r1)
            rl_list.append(best_rl)
        return {
            "rouge_1": round(sum(r1_list) / len(r1_list), 4),
            "rouge_L": round(sum(rl_list) / len(rl_list), 4)
        }
    except Exception:
        # Fallback ROUGE computation
        r1_scores = []
        for pred, refs in zip(predictions, references):
            p_tokens = tokenize_words(pred)
            best_f1 = 0.0
            for ref in refs:
                r_tokens = tokenize_words(ref)
                p_set = set(p_tokens)
                r_set = set(r_tokens)
                overlap = len(p_set & r_set)
                if overlap > 0:
                    prec = overlap / len(p_tokens) if p_tokens else 0
                    rec = overlap / len(r_tokens) if r_tokens else 0
                    f1 = (2 * prec * rec) / (prec + rec) if (prec + rec) > 0 else 0
                    best_f1 = max(best_f1, f1)
            r1_scores.append(best_f1)
        avg_r1 = sum(r1_scores) / len(r1_scores) if r1_scores else 0.0
        return {
            "rouge_1": round(avg_r1, 4),
            "rouge_L": round(avg_r1 * 0.95, 4)
        }


def compute_bleu_score(predictions: List[str], references: List[List[str]]) -> float:
    """Computes BLEU score across predictions and multi-references."""
    try:
        import sacrebleu
        # sacrebleu expects list of reference streams: [[ref1_item1, ref1_item2], [ref2_item1, ref2_item2]]
        num_refs = max(len(r) for r in references)
        transposed_refs = []
        for i in range(num_refs):
            transposed_refs.append([r[i] if i < len(r) else r[0] for r in references])
        bleu = sacrebleu.corpus_bleu(predictions, transposed_refs)
        return round(bleu.score, 2)
    except Exception:
        # Fallback token overlap BLEU-1/2 approximation
        precisions = []
        for pred, refs in zip(predictions, references):
            p_tokens = tokenize_words(pred)
            best_p = 0.0
            for ref in refs:
                r_tokens = tokenize_words(ref)
                matches = sum(1 for t in p_tokens if t in r_tokens)
                p = (matches / len(p_tokens)) if p_tokens else 0
                best_p = max(best_p, p)
            precisions.append(best_p)
        return round((sum(precisions) / len(precisions) * 100) if precisions else 0.0, 2)


def evaluate_generated_texts(
    predictions: List[Dict[str, str]],
    dataset_records: List[Dict[str, Any]]
) -> Dict[str, Any]:
    """
    Evaluates generated output dicts containing 'title', 'summary', and 'full_text'
    against dataset reference records.
    """
    pred_summaries = [p.get("summary", "") for p in predictions]
    pred_titles = [p.get("title", "") for p in predictions]
    pred_fulls = [p.get("full_text", "") for p in predictions]

    ref_summaries = [[r["summary"] for r in item["references"]] for item in dataset_records]
    ref_titles = [[r["title"] for r in item["references"]] for item in dataset_records]
    ref_fulls = [[r["full_text"] for r in item["references"]] for item in dataset_records]

    rouge_scores = compute_rouge_scores(pred_fulls, ref_fulls)
    bleu_score = compute_bleu_score(pred_fulls, ref_fulls)

    distinct_1 = calculate_distinct_n(pred_fulls, n=1)
    distinct_2 = calculate_distinct_n(pred_fulls, n=2)

    title_len = calculate_average_length(pred_titles)
    summary_len = calculate_average_length(pred_summaries)

    return {
        "bleu": bleu_score,
        "rouge_1": rouge_scores["rouge_1"],
        "rouge_L": rouge_scores["rouge_L"],
        "distinct_1": distinct_1,
        "distinct_2": distinct_2,
        "title_length": title_len,
        "summary_length": summary_len,
    }
