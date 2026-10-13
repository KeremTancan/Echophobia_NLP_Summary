"""
Interactive Telemetry Summary Demo
Allows users to input custom match telemetries and compare Baseline vs. Learned NLP model outputs in real time.
"""

import sys
from pathlib import Path

# Fix Windows console UTF-8 output
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from baseline.rule_based_generator import RuleBasedGenerator
from models.learned_generator import LearnedDataToTextGenerator
from evaluation.faithfulness import check_single_faithfulness
import json


def load_and_train_models():
    project_root = Path(__file__).resolve().parent.parent
    train_file = project_root / "data" / "processed" / "train.json"

    with open(train_file, "r", encoding="utf-8") as f:
        train_data = json.load(f)

    baseline = RuleBasedGenerator()
    learned = LearnedDataToTextGenerator()
    learned.train(train_data)
    return baseline, learned


def run_interactive():
    print("=" * 65)
    print("🎮 ECHOPHOBIA TELEMETRİ ÖZET ÜRETİCİSİ - İNTERAKTİF TEST PANELİ 🎮")
    print("=" * 65)

    baseline, learned = load_and_train_models()

    sample_scenarios = [
        {
            "name": "Senaryo 1: Yıldırım Avcı Zaferi (Swift Massacre)",
            "telemetry": {
                "result": "HUNTER_VICTORY",
                "duration_seconds": 115,
                "duration_formatted": "01:55",
                "escaped_count": 0,
                "total_runners": 3,
                "batteries_placed": 0,
                "total_batteries": 5,
                "hunter_downs": 3,
                "runner_revives": 0,
            }
        },
        {
            "name": "Senaryo 2: Kapıda Pusu ve Bozgûn (Ritual Ambushed)",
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
            }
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
            }
        },
        {
            "name": "Senaryo 4: Son Saniyede Tek Kurtulan (Lone Survivor)",
            "telemetry": {
                "result": "RUNNER_VICTORY",
                "duration_seconds": 580,
                "duration_formatted": "09:40",
                "escaped_count": 1,
                "total_runners": 3,
                "batteries_placed": 5,
                "total_batteries": 5,
                "hunter_downs": 6,
                "runner_revives": 3,
            }
        }
    ]

    for idx, sc in enumerate(sample_scenarios, 1):
        telem = sc["telemetry"]
        print(f"\n[{idx}] {sc['name']}")
        print(f"📊 Telemetri: Kazanan: {telem['result']} | Süre: {telem['duration_formatted']} | Kaçan: {telem['escaped_count']}/3 | Batarya: {telem['batteries_placed']}/5 | Düşürme: {telem['hunter_downs']}")
        
        base_out = baseline.generate(telem)
        learn_out = learned.generate(telem, seed=idx * 7)

        print("\n  👉 [Baseline (Kural Tabanlı)]:")
        print(f"     Başlık : {base_out['title']}")
        print(f"     Özet   : {base_out['summary']}")

        print("\n  👉 [Öğrenilmiş NLP Modeli]:")
        print(f"     Başlık : {learn_out['title']}")
        print(f"     Özet   : {learn_out['summary']}")
        print("-" * 65)


if __name__ == "__main__":
    run_interactive()
