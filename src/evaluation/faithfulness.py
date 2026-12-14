"""
Faithfulness, Numerical Hallucination, Information Omission, and Repetition Auditor.
Directly implements Report Sections 5.2 (Faithfulness / Omission) & 5.3 (Error Analysis)
and Course Project #18 criteria (Atlanan hücre / yanlış sayı sayısı).
"""

import re
from typing import List, Dict, Any
from text_utils import tr_lower, tokenize_words


def _has_ngram_repetition(text: str, n: int = 3) -> bool:
    tokens = tokenize_words(text)
    if len(tokens) < n * 2:
        return False
    seen = set()
    for i in range(len(tokens) - n + 1):
        ng = tuple(tokens[i : i + n])
        if ng in seen:
            return True
        seen.add(ng)
    return False


def check_single_faithfulness(prediction: Dict[str, str], telemetry: Dict[str, Any]) -> Dict[str, Any]:
    """
    Audits a single generated title+summary against ground-truth match telemetry.
    Returns structured error breakdown, omission flags, and length/repetition checks.
    """
    summary = prediction.get("summary", "")
    title = prediction.get("title", "")
    full_text = prediction.get("full_text", f"{title} {summary}")
    low_sum = tr_lower(summary)
    low_full = tr_lower(full_text)

    errors: List[Dict[str, str]] = []

    result = telemetry.get("result", "")
    duration_sec = int(telemetry.get("duration_seconds", 0))
    expected_min = max(1, round(duration_sec / 60))
    expected_esc = int(telemetry.get("escaped_count", 0))
    expected_bat = int(telemetry.get("batteries_placed", 0))
    expected_downs = int(telemetry.get("hunter_downs", 0))
    expected_revives = int(telemetry.get("runner_revives", 0))

    # --- 1. WINNER CONSISTENCY ---
    runner_win_cues = [
        "kurtuldu", "özgürlüğe", "galip geldi", "kaçışı başardı", "kaçmayı başardı",
        "çıkışa ulaştı", "kaçtı", "haritayı terk etti", "avcıyı geride bırak",
        "avcıyı tamamen alt etti", "avcıyı alt etti", "avcının elinden kurtuldu",
        "sağ çıktı", "kapıdan süzüldü", "zaferi kopardı", "zafere ulaştı", "zafere uzandı",
    ]
    hunter_win_cues = [
        "avcı kazandı", "avcının zaferi", "avcının oldu", "avcı hakimiyet",
        "avcı tam hakimiyet", "avcının kesin zaferi", "avcı zafere", "avcı galip",
        "tüm ekip avlandı", "hepsi avlandı", "kurbanları sildi", "kurbanları eledi",
        "kaçanları durdurdu", "kimseye çıkış izni vermedi", "kimse sağ çıkamadı",
        "hiçbiri sağ çıkamadı", "hiçbiri kurtulamadı", "sıfır kaçan", "0/3 kaçan",
        "0 kaçan", "kaçan sayısı 0", "ekip elendi", "elendi", "direniş çöktü",
        "saf dışı bıraktı", "saf dışı kaldı", "yenildi", "tükendi", "yetersiz kaldı",
        "kaçışı kanla durdurdu", "kaçışı durdurdu", "kaçışa izin vermedi", "avı tamamladı",
    ]

    # Note: "avcı zafere uzandı" contains "zafere uzandı" — disambiguate subject
    has_hunter_win = any(c in low_sum for c in hunter_win_cues)
    has_runner_win = any(
        c in low_sum
        for c in runner_win_cues
        if not (c in ("zafere uzandı", "zafere ulaştı") and "avcı" in low_sum and "kaçan" not in low_sum)
    )
    if "avcı" in low_sum and ("zafere uzandı" in low_sum or "zafere ulaştı" in low_sum):
        if not any(x in low_sum for x in ("kaçanlar", "ekip", "kurtulan")):
            has_runner_win = False
            has_hunter_win = True

    if result == "HUNTER_VICTORY":
        if has_runner_win and not has_hunter_win:
            errors.append({"type": "WINNER_HALLUCINATION", "detail": "Avcı zaferinde kaçan galibiyeti iddia edildi."})
        elif any(t in tr_lower(title) for t in ("flawless escape", "perfect run", "lone survivor", "total triumph", "survivors emerge")):
            errors.append({"type": "TITLE_WINNER_MISMATCH", "detail": f"Avcı zaferine kaçan zaferi başlığı üretildi: {title}"})
    elif result == "RUNNER_VICTORY":
        if has_hunter_win and not has_runner_win:
            errors.append({"type": "WINNER_HALLUCINATION", "detail": "Kaçan zaferinde Avcı zaferi / tam kıyım iddia edildi."})
        elif any(t in tr_lower(title) for t in ("swift massacre", "complete shutout", "brutal slaughter", "total lockdown", "no escape", "zero progress")):
            errors.append({"type": "TITLE_WINNER_MISMATCH", "detail": f"Kaçan zaferine Avcı zaferi başlığı üretildi: {title}"})

    # --- 2. DURATION (MINUTES) CONSISTENCY ---
    min_matches = re.findall(r"(\d+)\s*dakika", low_sum)
    duration_mentioned = len(min_matches) > 0
    for m_str in min_matches:
        val = int(m_str)
        if val != expected_min:
            errors.append({
                "type": "DURATION_HALLUCINATION",
                "detail": f"Süre hatası: metinde {val} dakika, tabloda {expected_min} dakika ({telemetry.get('duration_formatted')}).",
            })

    # --- 3. BATTERY COUNT CONSISTENCY ---
    bat_ratio_matches = re.findall(r"(\d+)\s*/\s*5\s*(?:batarya|tamamlan)?", low_sum)
    bat_word_matches = re.findall(r"(?<![/\d])(\d+)\.?\s*batarya", low_sum)
    bat_mentioned = bool(bat_ratio_matches or bat_word_matches or "ritüel" in low_sum or "batarya" in low_sum)

    seen_bat_vals = [int(x) for x in bat_ratio_matches] + [int(x) for x in bat_word_matches]
    for val in seen_bat_vals:
        if val != expected_bat:
            errors.append({
                "type": "BATTERY_HALLUCINATION",
                "detail": f"Batarya hatası: metinde {val} batarya, tabloda {expected_bat}/5.",
            })
    # Semantic contradiction: "ritüel hiç başlayamadı" when batteries >= 3
    if "ritüel hiç başlayamadı" in low_sum and expected_bat > 0:
        errors.append({
            "type": "BATTERY_SEMANTIC_CONTRADICTION",
            "detail": f"Tabloda {expected_bat}/5 batarya varken 'ritüel hiç başlayamadı' denildi.",
        })

    # --- 4. ESCAPED COUNT CONSISTENCY ---
    esc_ratio_matches = re.findall(r"(\d+)\s*/\s*3", low_sum)
    esc_mentioned = bool(
        esc_ratio_matches
        or any(k in low_sum for k in ("sıfır kaçan", "kimse sağ", "hiçbiri", "tüm ekip", "kurban", "kaçan", "kurtulan", "tek başına", "tam kadro", "fire vermeden"))
    )
    for r_str in esc_ratio_matches:
        val = int(r_str)
        if val != expected_esc:
            errors.append({
                "type": "ESCAPED_HALLUCINATION",
                "detail": f"Kaçan oranı hatası: metinde {val}/3, tabloda {expected_esc}/3.",
            })

    # Direct integer + kaçan/kurtulan/oyuncu/kişi checks (excluding '3 kaçandan hiçbiri', '1 arkadaşları geride', '0/3')
    if not esc_ratio_matches:
        if re.search(r"(?:sıfır\s+kaçan|kaçan\s+sayısı\s+0|hiçbiri\s+(?:sağ|kurtul)|kimse\s+sağ)", low_sum):
            if expected_esc != 0:
                errors.append({
                    "type": "ESCAPED_HALLUCINATION",
                    "detail": f"Metinde sıfır kaçan iddia edildi, tabloda {expected_esc}/3.",
                })
        else:
            for em in re.finditer(r"(\d+)\s*(?:kaçan(?:ın|la)?|kurtulan|oyuncu|kişi(?:yle)?)", low_sum):
                val = int(em.group(1))
                # Ignore "3 kaçandan hiçbiri" or "3 kaçanı da saf dışı"
                window_after = low_sum[em.end() : em.end() + 25]
                if val == 3 and any(w in window_after for w in ("hiçbiri", "saf dışı", "avlandı", "elendi", "tamamı saf")):
                    continue
                if val <= 3 and val != expected_esc:
                    errors.append({
                        "type": "ESCAPED_HALLUCINATION",
                        "detail": f"Kaçan sayısı hatası: metinde {val}, tabloda {expected_esc}/3.",
                    })

    # --- 5. DOWNS & REVIVES CONSISTENCY ---
    down_matches = re.findall(r"(\d+)\s*(?:düşürme|kez\s+yere|av\s+hamlesi|darbe)", low_sum)
    for d_str in down_matches:
        val = int(d_str)
        if val != expected_downs:
            errors.append({
                "type": "DOWNS_HALLUCINATION",
                "detail": f"Düşürme hatası: metinde {val}, tabloda {expected_downs}.",
            })

    revive_matches = re.findall(r"(\d+)\s*(?:kurtarma|canlandırma)", low_sum)
    for rv_str in revive_matches:
        val = int(rv_str)
        if val != expected_revives:
            errors.append({
                "type": "REVIVES_HALLUCINATION",
                "detail": f"Kurtarma hatası: metinde {val}, tabloda {expected_revives}.",
            })

    # --- 6. INFORMATION OMISSION (Report Section 5.2 & Project #18) ---
    winner_mentioned = has_hunter_win or has_runner_win
    omissions = []
    if not winner_mentioned:
        omissions.append("winner")
    if not duration_mentioned:
        omissions.append("duration")
    if not bat_mentioned:
        omissions.append("batteries")
    if not esc_mentioned:
        omissions.append("escaped")

    # --- 7. REPETITION & LENGTH CONSTRAINTS (Report Section 5.3) ---
    has_repetition = _has_ngram_repetition(summary, n=3)
    if has_repetition:
        errors.append({"type": "REPETITION_DEGENERATION", "detail": "Özet içinde 3-gram tekrarı tespit edildi."})

    summary_word_count = len(tokenize_words(summary))
    length_violation = summary_word_count > 20 or summary_word_count < 5

    is_faithful = len(errors) == 0
    return {
        "is_faithful": is_faithful,
        "errors": errors,
        "error_types": [e["type"] for e in errors],
        "omissions": omissions,
        "omission_count": len(omissions),
        "has_repetition": has_repetition,
        "summary_word_count": summary_word_count,
        "length_violation": length_violation,
    }


def evaluate_faithfulness_corpus(
    predictions: List[Dict[str, str]],
    dataset_records: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Aggregates faithfulness, hallucination types, omission stats, and concrete error cases."""
    total = len(predictions)
    faithful_count = 0
    total_omissions = 0
    repetition_count = 0
    length_violation_count = 0
    error_type_counts: Dict[str, int] = {}
    omission_field_counts: Dict[str, int] = {"winner": 0, "duration": 0, "batteries": 0, "escaped": 0}
    error_examples: List[Dict[str, Any]] = []

    for pred, record in zip(predictions, dataset_records):
        telem = record.get("telemetry", {})
        res = check_single_faithfulness(pred, telem)

        total_omissions += res["omission_count"]
        for field in res["omissions"]:
            omission_field_counts[field] = omission_field_counts.get(field, 0) + 1
        if res["has_repetition"]:
            repetition_count += 1
        if res["length_violation"]:
            length_violation_count += 1

        if res["is_faithful"]:
            faithful_count += 1
        else:
            for et in res["error_types"]:
                error_type_counts[et] = error_type_counts.get(et, 0) + 1
            error_examples.append({
                "match_id": record.get("match_id"),
                "scenario_type": record.get("scenario_type"),
                "linearized_input": record.get("linearized_input"),
                "generated_title": pred.get("title"),
                "generated_summary": pred.get("summary"),
                "errors": res["errors"],
                "omissions": res["omissions"],
            })

    faith_pct = round((faithful_count / total * 100.0) if total else 0.0, 2)
    halluc_pct = round(100.0 - faith_pct, 2)
    avg_omissions = round((total_omissions / total) if total else 0.0, 2)
    omission_rate_pct = round((total_omissions / (total * 4) * 100.0) if total else 0.0, 2)

    return {
        "faithfulness_rate_percent": faith_pct,
        "hallucination_rate_percent": halluc_pct,
        "total_evaluated": total,
        "faithful_count": faithful_count,
        "error_record_count": total - faithful_count,
        "error_type_counts": error_type_counts,
        "avg_omissions_per_match": avg_omissions,
        "omission_rate_percent": omission_rate_pct,
        "omission_field_counts": omission_field_counts,
        "repetition_count": repetition_count,
        "length_violation_count": length_violation_count,
        "error_examples": error_examples,
    }
