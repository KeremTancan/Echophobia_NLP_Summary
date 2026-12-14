"""
Unit & Regression Tests for Echophobia NLP Summary Core Components:
  1. Unicode NFC normalization & Turkish İ/I lowercasing (Course Week 2-3)
  2. Telemetry linearization & round-trip parsing
  3. Structured output parsing (BAŞLIK: ... | ÖZET: ...)
  4. Rule-based Baseline 100% faithfulness across all 200 scenarios + 12 OOD cases
  5. Faithfulness auditor positive & negative (injected hallucination) detection
"""

import sys
import json
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from text_utils import normalize_nfc, tr_lower, tokenize_seq2seq, parse_structured_output
from linearizer import linearize_telemetry, parse_linearized
from baseline.rule_based_generator import RuleBasedGenerator
from evaluation.faithfulness import check_single_faithfulness


def test_turkish_nfc_normalization():
    # Standard Python .lower() on 'İ' produces 'i\u0307'; our tr_lower must prevent that
    raw = "AVCI_ZAFERİ | KAÇAN_ZAFERİ"
    lowered = tr_lower(raw)
    assert "\u0307" not in lowered, f"Combining dot artifact leaked: {repr(lowered)}"
    assert "avcı_zaferi" in lowered and "kaçan_zaferi" in lowered
    tokens = tokenize_seq2seq("özetle: sonuç: AVCI_ZAFERİ | süre: 02:14 | kaçan: 0/3 | batarya: 1/5")
    assert "avcı_zaferi" in tokens
    assert "02:14" in tokens
    assert "0/3" in tokens
    assert "1/5" in tokens
    print("[PASS] test_turkish_nfc_normalization")


def test_linearizer_roundtrip():
    telem = {
        "result": "HUNTER_VICTORY",
        "duration_seconds": 134,
        "duration_formatted": "02:14",
        "escaped_count": 0,
        "total_runners": 3,
        "batteries_placed": 1,
        "total_batteries": 5,
        "hunter_downs": 3,
        "runner_revives": 1,
    }
    lin = linearize_telemetry(telem)
    parsed = parse_linearized(lin)
    assert parsed["sonuç"] == "AVCI_ZAFERİ"
    assert parsed["süre"] == "02:14"
    assert parsed["dakika"] == "2"
    assert parsed["kaçan"] == "0/3"
    assert parsed["batarya"] == "1/5"
    assert parsed["düşürme"] == "3"
    assert parsed["kurtarma"] == "1"
    print("[PASS] test_linearizer_roundtrip")


def test_structured_output_parser():
    raw = "BAŞLIK: swift massacre! | ÖZET: avcı 2 dakikada 1 bataryada kalan ekibi avladı."
    parsed = parse_structured_output(raw)
    assert parsed["title"] == "SWIFT MASSACRE!"
    assert parsed["summary"].startswith("Avcı")
    print("[PASS] test_structured_output_parser")


def test_baseline_zero_hallucinations():
    gen = RuleBasedGenerator()
    for fname in ("raw/telemetry_scenarios_200.json", "processed/ood_stress_test.json"):
        records = json.loads((PROJECT_ROOT / "data" / fname).read_text(encoding="utf-8"))
        for rec in records:
            out = gen.generate(rec["telemetry"])
            audit = check_single_faithfulness(out, rec["telemetry"])
            assert audit["is_faithful"], f"Baseline failed on {rec['match_id']}: {audit['errors']} -> {out}"
            assert not audit["length_violation"], f"Baseline exceeded 20-word limit on {rec['match_id']}: {audit['summary_word_count']}"
    print("[PASS] test_baseline_zero_hallucinations (212/212 scenarios)")


def test_faithfulness_auditor_catches_hallucinations():
    telem = {
        "result": "HUNTER_VICTORY",
        "duration_seconds": 134,
        "duration_formatted": "02:14",
        "escaped_count": 0,
        "total_runners": 3,
        "batteries_placed": 1,
        "total_batteries": 5,
        "hunter_downs": 3,
        "runner_revives": 1,
    }
    bad_pred = {
        "title": "FLAWLESS ESCAPE!",
        "summary": "Kaçanlar 8 dakikada 5 batarya tamamlayıp 3/3 kaçanla özgürlüğe kavuştu.",
        "full_text": "FLAWLESS ESCAPE! Kaçanlar 8 dakikada 5 batarya tamamlayıp 3/3 kaçanla özgürlüğe kavuştu.",
    }
    audit = check_single_faithfulness(bad_pred, telem)
    assert not audit["is_faithful"]
    err_types = set(audit["error_types"])
    assert "WINNER_HALLUCINATION" in err_types
    assert "DURATION_HALLUCINATION" in err_types
    assert "BATTERY_HALLUCINATION" in err_types
    assert "ESCAPED_HALLUCINATION" in err_types
    print("[PASS] test_faithfulness_auditor_catches_hallucinations")


def test_human_references_zero_false_positives():
    records = json.loads((PROJECT_ROOT / "data" / "raw" / "telemetry_scenarios_200.json").read_text(encoding="utf-8"))
    for rec in records:
        for ref in rec["references"]:
            audit = check_single_faithfulness(ref, rec["telemetry"])
            assert audit["is_faithful"], f"False positive on {rec['match_id']} ref {ref['ref_id']}: {audit['errors']}"
    print(f"[PASS] test_human_references_zero_false_positives ({len(records) * 2}/400 references)")


if __name__ == "__main__":
    test_turkish_nfc_normalization()
    test_linearizer_roundtrip()
    test_structured_output_parser()
    test_baseline_zero_hallucinations()
    test_human_references_zero_false_positives()
    test_faithfulness_auditor_catches_hallucinations()
    print("\nAll 6 unit/regression tests passed successfully!")
