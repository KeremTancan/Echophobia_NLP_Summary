"""
Interactive Comparison CLI Demo for Echophobia NLP Summary
Compares all 3 systems side-by-side on post-match telemetry scenarios (including OOD cases)
plus pre-match role briefings, displaying real-time Faithfulness & Omission audits.
"""

import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from linearizer import linearize_telemetry
from baseline.rule_based_generator import RuleBasedGenerator
from models.train_seq2seq import Seq2SeqGenerator
from models.train_mt5 import MT5Generator
from evaluation.faithfulness import check_single_faithfulness


def run_demo() -> None:
    project_root = SRC_DIR.parent
    models_dir = project_root / "models_saved"

    print("=" * 78)
    print("ECHOPHOBIA TELEMETRİ -> DİNAMİK BAŞLIK & MİKRO ÖZET (3 MODEL KARŞILAŞTIRMASI)")
    print("=" * 78)

    baseline = RuleBasedGenerator()
    seq2seq = Seq2SeqGenerator(models_dir / "seq2seq_attention.pt")
    mt5 = MT5Generator(models_dir / "mt5_echophobia")

    scenarios = [
        {
            "name": "Senaryo 1: Yıldırım Avcı Zaferi (Swift Massacre)",
            "telemetry": {
                "result": "HUNTER_VICTORY",
                "duration_seconds": 134,
                "duration_formatted": "02:14",
                "escaped_count": 0,
                "total_runners": 3,
                "batteries_placed": 1,
                "total_batteries": 5,
                "hunter_downs": 3,
                "runner_revives": 1,
            },
        },
        {
            "name": "Senaryo 2: Kapıda Pusu (5/5 Batarya ama 0 Kaçan)",
            "telemetry": {
                "result": "HUNTER_VICTORY",
                "duration_seconds": 490,
                "duration_formatted": "08:10",
                "escaped_count": 0,
                "total_runners": 3,
                "batteries_placed": 5,
                "total_batteries": 5,
                "hunter_downs": 7,
                "runner_revives": 4,
            },
        },
        {
            "name": "Senaryo 3: Kusursuz Kaçış (Flawless Runner Win)",
            "telemetry": {
                "result": "RUNNER_VICTORY",
                "duration_seconds": 230,
                "duration_formatted": "03:50",
                "escaped_count": 3,
                "total_runners": 3,
                "batteries_placed": 5,
                "total_batteries": 5,
                "hunter_downs": 1,
                "runner_revives": 1,
            },
        },
        {
            "name": "Senaryo 4 (OOD Stres): 14 Dakikalık Maraton — Tek Kurtulan",
            "telemetry": {
                "result": "RUNNER_VICTORY",
                "duration_seconds": 845,
                "duration_formatted": "14:05",
                "escaped_count": 1,
                "total_runners": 3,
                "batteries_placed": 5,
                "total_batteries": 5,
                "hunter_downs": 12,
                "runner_revives": 9,
            },
        },
    ]

    for idx, sc in enumerate(scenarios, 1):
        telem = sc["telemetry"]
        lin = linearize_telemetry(telem)
        print(f"\n[{idx}] {sc['name']}")
        print(f"Girdi : {lin}")

        outputs = [
            ("1) Kural Tabanlı (Baseline)", baseline.generate(telem)),
            ("2) BiGRU Seq2Seq + Attention", seq2seq.generate(telem, lin)),
            ("3) mT5-small (Beam=4)", mt5.generate(telem, lin, strategy="beam")),
        ]

        for label, out in outputs:
            audit = check_single_faithfulness(out, telem)
            status = "SADIK (OK)" if audit["is_faithful"] else f"HATA ({', '.join(audit['error_types'])})"
            omit_str = f"Atlanan={audit['omission_count']}" if audit["omission_count"] else "Atlanan=0"
            print(f"\n  [{label}] | {status} | {omit_str} | Sözcük={audit['summary_word_count']}")
            print(f"    Başlık : {out['title']}")
            print(f"    Özet   : {out['summary']}")
        print("-" * 78)

    print("\n--- OYUN BAŞI DEĞİŞKEN ROL BAŞLANGIÇ METİNLERİ ---")
    for role in ("HUNTER", "RUNNER"):
        intro = baseline.generate_role_intro(role)
        print(f"  [{intro['role']}] {intro['title']} — {intro['briefing']}")


if __name__ == "__main__":
    run_demo()
