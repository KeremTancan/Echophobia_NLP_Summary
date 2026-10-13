"""
Faithfulness and Numerical Hallucination Checker
Verifies factual consistency between post-match game telemetry and generated text.
Detects numerical hallucinations, wrong winner claims, and missed key facts.
"""

import re
from typing import List, Dict, Any


def check_single_faithfulness(prediction: Dict[str, str], telemetry: Dict[str, Any]) -> Dict[str, Any]:
    """
    Checks if prediction contradicts any factual value in the telemetry.
    """
    text = prediction.get("full_text", "")
    errors = []

    # 1. Winner Consistency
    result = telemetry.get("result", "")
    if result == "HUNTER_VICTORY":
        if "özgürlüğe" in text.lower() or "tam kadro kurtuluş" in text.lower() or "kusursuz kaçış" in text.lower():
            errors.append("Falsely claimed full runner escape in hunter victory")
    elif result == "RUNNER_VICTORY":
        if "hiçbiri kurtulamadı" in text.lower() or "tüm ekip avlandı" in text.lower() or "sıfır kaçan" in text.lower():
            errors.append("Falsely claimed complete slaughter in runner victory")

    # 2. Escaped Count Consistency
    escaped = telemetry.get("escaped_count", 0)
    # Check for expressions like 'X/3 kaçan' or 'X/3'
    ratio_match = re.search(r"(\d+)\s*/\s*3", text)
    if ratio_match:
        found_num = int(ratio_match.group(1))
        if found_num != escaped:
            errors.append(f"Escaped runner ratio hallucinated: found {found_num}/3, expected {escaped}/3")
    else:
        # Check for phrase "X kaçandan hiçbiri" (which means 0 escaped out of X)
        none_escaped_match = re.search(r"(\d+)\s*kaçandan\s+hiçbiri", text, re.IGNORECASE)
        if none_escaped_match:
            if escaped != 0:
                errors.append(f"Claimed 'hiçbiri kurtulamadı' but actual escaped count is {escaped}")
        else:
            # Check for direct claims: "X kaçanla" or "X kişi sağ/kurtuldu"
            escaped_matches = re.finditer(r"(\d+)\s*(?:kaçan(?:la)?|kurtulan(?:la)?|kişi(?:yle)?)", text, re.IGNORECASE)
            for em in escaped_matches:
                val = int(em.group(1))
                if val <= 3:
                    # Ignore if it's describing duration or batteries
                    prefix = text[max(0, em.start() - 10): em.start()]
                    if "dakika" not in prefix and "batarya" not in prefix:
                        if val != escaped:
                            errors.append(f"Escaped count contradiction: found {val}, expected {escaped}")

    # 3. Battery Count Consistency
    batteries = telemetry.get("batteries_placed", 0)
    battery_matches = re.findall(r"(\d+)\s*batarya", text)
    for bm in battery_matches:
        val = int(bm)
        if val != batteries:
            errors.append(f"Battery count hallucinated: found {val} batarya, expected {batteries}")

    is_faithful = len(errors) == 0
    return {
        "is_faithful": is_faithful,
        "errors": errors
    }


def evaluate_faithfulness_corpus(
    predictions: List[Dict[str, str]],
    dataset_records: List[Dict[str, Any]]
) -> Dict[str, Any]:
    """
    Evaluates faithfulness across an entire batch of predictions.
    Returns faithfulness percentage and hallucination count.
    """
    total = len(predictions)
    faithful_count = 0
    all_errors = []

    for pred, record in zip(predictions, dataset_records):
        res = check_single_faithfulness(pred, record.get("telemetry", {}))
        if res["is_faithful"]:
            faithful_count += 1
        else:
            all_errors.append({
                "match_id": record.get("match_id"),
                "errors": res["errors"],
                "text": pred.get("full_text")
            })

    faithfulness_rate = round((faithful_count / total * 100) if total > 0 else 0.0, 2)
    hallucination_rate = round(100.0 - faithfulness_rate, 2)

    return {
        "faithfulness_rate_percent": faithfulness_rate,
        "hallucination_rate_percent": hallucination_rate,
        "total_evaluated": total,
        "faithful_count": faithful_count,
        "error_examples": all_errors[:5]  # first 5 examples
    }
