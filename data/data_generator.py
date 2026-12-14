"""
Echophobia NLP Summary - Stratified 8-Archetype Telemetry Scenario & Parallel Corpus Generator
Generates 200 balanced post-match telemetry scenarios (25 per archetype) paired with
2 human-written reference title+summary targets (400 parallel pairs total).

Stratified split (zero match_id leakage):
  - Train: 136 scenarios (17 per archetype)
  - Val:    32 scenarios ( 4 per archetype)
  - Test:   32 scenarios ( 4 per archetype)

Run with `--force` to regenerate JSON files in data/raw/ and data/processed/.
"""

import sys
import json
import random
import argparse
import unicodedata
from pathlib import Path
from typing import Dict, List, Any

SEED = 42


def nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


RESULT_TR = {
    "HUNTER_VICTORY": "AVCI_ZAFERİ",
    "RUNNER_VICTORY": "KAÇAN_ZAFERİ",
}

SCENARIO_CONFIGS = [
    {
        "type": "SWIFT_MASSACRE",
        "count": 25,
        "result": "HUNTER_VICTORY",
        "duration_range": (80, 175),
        "escaped_count": 0,
        "batteries_range": (1, 1),
        "hunter_downs_range": (3, 4),
        "runner_revives_range": (0, 1),
        "titles": [
            "SWIFT MASSACRE!", "MERCILESS BLITZ!", "EARLY EXTINCTION!",
            "BRUTAL SLAUGHTER!", "NO TIME TO RUN!", "INSTANT TERROR!",
        ],
        "templates_ref1": [
            "Yıldırım gibi biten avda Avcı {duration_min} dakikada {downs} düşürme yaparak {batteries} bataryada kalan kurbanları sildi.",
            "Avcı kaçışa fırsat tanımadı: {escaped}/3 kaçanla yalnız {batteries} bataryanın ardından {duration_min} dakikada tüm ekip avlandı.",
            "Korku kısa sürdü; Avcı {duration_min} dakikada {downs} düşürmeyle {batteries} bataryada kalan ekibi saf dışı bıraktı.",
        ],
        "templates_ref2": [
            "{duration_min} dakikalık ezici üstünlük: Sunağa yalnız {batteries} batarya ulaştı ve kaçan sayısı {escaped} kaldı.",
            "Kaçanlar toparlanamadı; {downs} düşürme ile {duration_min} dakika içinde Avcının kesin zaferi ilan edildi.",
            "Avcının erken hamlesiyle {batteries} bataryada kalan kurbanların hiçbiri ({escaped}/3) {duration_min} dakikayı geçemedi.",
        ],
    },
    {
        "type": "ZERO_BATTERY_LOCKDOWN",
        "count": 25,
        "result": "HUNTER_VICTORY",
        "duration_range": (65, 320),
        "escaped_count": 0,
        "batteries_range": (0, 0),
        "hunter_downs_range": (3, 6),
        "runner_revives_range": (0, 2),
        "titles": [
            "COMPLETE SHUTOUT!", "TOTAL LOCKDOWN!", "RITUAL DENIED!",
            "ZERO PROGRESS!", "SILENCED IN DARKNESS!", "NOWHERE TO HIDE!",
        ],
        "templates_ref1": [
            "Ritüel hiç başlayamadı: 0 batarya ve 0/3 kaçanla {duration_min} dakikalık tam hakimiyet Avcının oldu.",
            "Avcı haritayı kilitledi: {duration_min} dakikada 0 batarya, {downs} düşürme ve sıfır kaçanla kusursuz av.",
            "Tek bir batarya bile takılamadı; {duration_min} dakikalık tek taraflı avda {downs} düşürmeyle Avcı kazandı.",
        ],
        "templates_ref2": [
            "Tam bir hezimet: {revives} kurtarmaya rağmen 0 bataryada kalan ekip {duration_min} dakikada Avcıya yenildi.",
            "Kaçanlar sunağa yaklaşamadı; {duration_min} dakika sonunda 0/5 batarya ve 0/3 kaçanla maç bitti.",
            "Avcı geçit vermedi; {downs} düşürme sonrası 0 bataryada kalan tüm kurbanlar {duration_min} dakikada elendi.",
        ],
    },
    {
        "type": "EARLY_COLLAPSE",
        "count": 25,
        "result": "HUNTER_VICTORY",
        "duration_range": (180, 270),
        "escaped_count": 0,
        "batteries_range": (1, 2),
        "hunter_downs_range": (4, 6),
        "runner_revives_range": (1, 2),
        "titles": [
            "PREMATURE FALL!", "DARK AMBUSH!", "QUICK COLLAPSE!",
            "BROKEN DEFENSE!", "FAILED RITUAL!", "SHATTERED HOPE!",
        ],
        "templates_ref1": [
            "Ritüel {batteries} bataryada yarıda kaldı; Avcı {duration_min} dakikada {downs} düşürme ile kaçanları durdurdu.",
            "Savunma erken çöktü: {revives} kurtarma çabasına rağmen {batteries} bataryada kalan ekip {duration_min} dakikada elendi.",
            "{duration_min} dakikalık hızlı çatışmada {batteries} batarya kaçış için yetersiz kaldı ve 0/3 kaçanla Avcı kazandı.",
        ],
        "templates_ref2": [
            "Direniş erken kırıldı; {downs} düşürme gören kaçanlar {duration_min} dakikada {batteries} bataryayla elendi.",
            "Avcının baskısı sonuç verdi: {duration_min} dakikada yalnız {batteries}/5 batarya yerleştirildi ve kimse kurtulamadı.",
            "Kısa süren serüven: {batteries} batarya taşınmasına karşın Avcı {duration_min} dakikada 3 kaçanı da saf dışı bıraktı.",
        ],
    },
    {
        "type": "ATTRITION_HUNT",
        "count": 25,
        "result": "HUNTER_VICTORY",
        "duration_range": (420, 660),
        "escaped_count": 0,
        "batteries_range": (2, 4),
        "hunter_downs_range": (5, 9),
        "runner_revives_range": (3, 6),
        "titles": [
            "WAR OF ATTRITION!", "RELENTLESS HUNT!", "BLOODY RESISTANCE!",
            "EXHAUSTION CLAIMS ALL!", "BITTER DEFEAT!", "LONG NIGHTMARES!",
        ],
        "templates_ref1": [
            "{duration_min} dakikalık dişe diş mücadelede {batteries} batarya takıldı ancak {downs} düşürme sonrası direniş çöktü.",
            "Nefes kesen {duration_min} dakikalık kovalamacada kaçanlar {batteries} bataryaya ulaştı ama kimse sağ çıkamadı.",
            "Uzun süren yıpratma savaşı: {batteries}/5 batarya ve {revives} kurtarmaya rağmen {duration_min} dakikada sıfır kaçanla bitti.",
        ],
        "templates_ref2": [
            "{duration_min} dakika süren kanlı mücadelede {downs} kez yere serilen ekip {batteries} bataryada tükendi.",
            "Kaçanların {batteries} bataryalık inadı yetmedi; {duration_min} dakikada {downs} düşürme kaydeden Avcı zafere uzandı.",
            "Sabırlı av zafer getirdi: {revives} kurtarma yapılsa da Avcı {duration_min} dakikada {batteries} bataryadaki ekibi durdurdu.",
        ],
    },
    {
        "type": "RITUAL_COMPLETED_BUT_AMBUSHED",
        "count": 25,
        "result": "HUNTER_VICTORY",
        "duration_range": (360, 540),
        "escaped_count": 0,
        "batteries_range": (5, 5),
        "hunter_downs_range": (6, 10),
        "runner_revives_range": (3, 7),
        "titles": [
            "AMBUSH AT THE EXIT!", "RITUAL SHATTERED!", "HEARTBREAK AT THE GATE!",
            "SLAUGHTER AT THE ALTAR!", "SO CLOSE YET FALLEN!", "TRAGIC COLLAPSE!",
        ],
        "templates_ref1": [
            "Kapının eşiğinde yıkım: 5 bataryayı kuran ekip {duration_min} dakikalık finalde {downs} düşürmeyle sıfır kaçan verdi.",
            "Büyük ritüel 5/5 tamamlandı fakat {revives} kurtarmaya rağmen Avcı {duration_min} dakikada kaçışı kanla durdurdu.",
            "5 batarya tamamlandı ancak çıkış kapısında pusuya düşen 3 kaçandan hiçbiri {duration_min} dakikada sağ çıkamadı.",
        ],
        "templates_ref2": [
            "Kaçanlar 5 bataryayı taktı fakat son kapıda ezildi; {duration_min} dakikalık direnişte kaçan sayısı 0 oldu.",
            "Ritüeli bitirmek yetmedi; {duration_min} dakikalık finalde Avcı 5 bataryaya rağmen kimseye çıkış izni vermedi.",
            "Sunağa 5/5 batarya ulaştı ama {downs} düşürme yapan Avcı {duration_min} dakika sonunda zaferi söktü.",
        ],
    },
    {
        "type": "TEAM_TRIUMPH_FLAWLESS",
        "count": 25,
        "result": "RUNNER_VICTORY",
        "duration_range": (180, 310),
        "escaped_count": 3,
        "batteries_range": (5, 5),
        "hunter_downs_range": (0, 2),
        "runner_revives_range": (0, 2),
        "titles": [
            "FLAWLESS ESCAPE!", "MASTERFUL RITUAL!", "PERFECT RUN!",
            "HUNTER OUTPLAYED!", "TOTAL TRIUMPH!", "UNTOUCHED VICTORY!",
        ],
        "templates_ref1": [
            "Kusursuz ekip çalışması: 5 bataryayı {duration_min} dakikada tamamlayan 3 kaçan da tek fire vermeden kurtuldu.",
            "Avcıyı çaresiz bırakan tempo: {duration_min} dakikada 5 batarya tamamlandı ve 3 kaçanın tamamı özgürlüğe kavuştu.",
            "Hızlı ve organize kaçış; yalnız {downs} düşürme yaşayan ekip {duration_min} dakikada 5 bataryayla zafere ulaştı.",
        ],
        "templates_ref2": [
            "Tek kayıp bile vermeden {duration_min} dakikada 5 bataryayı teslim eden ekip Avcıyı tamamen alt etti.",
            "{duration_min} dakikada 5/5 batarya kuruldu ve 3/3 kaçanın tamamı güvenle haritayı terk etti.",
            "Ritüel hızla mühürlendi; {downs} darbeye karşın 3 kaçan {duration_min} dakikada eksiksiz kaçmayı başardı.",
        ],
    },
    {
        "type": "NARROW_ESCAPE_HIGH_CASUALTY",
        "count": 25,
        "result": "RUNNER_VICTORY",
        "duration_range": (360, 600),
        "escaped_count": 2,
        "batteries_range": (5, 5),
        "hunter_downs_range": (4, 7),
        "runner_revives_range": (2, 5),
        "titles": [
            "BITTERSWEET ESCAPE!", "SACRIFICE FOR SURVIVAL!", "BLOOD AT THE GATE!",
            "SURVIVORS EMERGE!", "NARROW VICTORY!", "COSTLY FREEDOM!",
        ],
        "templates_ref1": [
            "Bir takım arkadaşları geride kalsa da 2 kaçan {duration_min} dakikada 5 bataryayı tamamlayıp zaferi kopardı.",
            "Kıl payı kurtuluş: {duration_min} dakikalık zorlu savaşta {revives} kurtarma sonrası 2/3 kaçan özgürlüğe ulaştı.",
            "Ağır bedelle gelen galibiyet: {downs} düşürmeye direnen ekipten 2 kaçan {duration_min} dakikada kapıdan süzüldü.",
        ],
        "templates_ref2": [
            "5 batarya uğruna verilen savaş {duration_min} dakika sürdü ve 2 oyuncu Avcının elinden kurtuldu.",
            "Kanlı finalde 1 kayıp verilse de {revives} kurtarma işe yaradı; {duration_min} dakikada 2/3 kaçan sağ çıktı.",
            "Avcının {downs} hamlesine rağmen 5 batarya tamamlandı ve {duration_min} dakikada 2 kaçan kurtuldu.",
        ],
    },
    {
        "type": "LAST_RUNNER_HEROICS",
        "count": 25,
        "result": "RUNNER_VICTORY",
        "duration_range": (380, 640),
        "escaped_count": 1,
        "batteries_range": (5, 5),
        "hunter_downs_range": (5, 8),
        "runner_revives_range": (2, 5),
        "titles": [
            "LONE SURVIVOR!", "HEROIC CLUTCH!", "MIRACLE AT THE EXIT!",
            "THE SOLE ESCAPE!", "LAST BREATH VICTORY!", "ONE AGAINST DARKNESS!",
        ],
        "templates_ref1": [
            "Son nefeste gelen zafer: {revives} kurtarma sonrası yalnız kalan 1 kaçan {duration_min} dakikada çıkışa ulaştı.",
            "Karanlıktan tek sağ çıkan: {duration_min} dakikalık ölüm kalım savaşında 5 batarya ile 1/3 kaçan galip geldi.",
            "İki arkadaşı elense de son kaçan {duration_min} dakikada 5 bataryayı tamamlayıp tek başına kurtuldu.",
        ],
        "templates_ref2": [
            "Tek bir kurtulan (1/3); {duration_min} dakikalık nefes kesen finalde 5 bataryayı tamamlayıp Avcıyı geride bıraktı.",
            "Tek kişilik mucize: {downs} düşürmeye rağmen pes etmeyen 1 kaçan {duration_min} dakikada kapıdan çıktı.",
            "Büyük drama: {downs} av darbesinin ardından yalnız 1/3 kaçan {duration_min} dakikada 5 bataryayla kaçtı.",
        ],
    },
]


def format_duration(seconds: int) -> str:
    return f"{seconds // 60:02d}:{seconds % 60:02d}"


def generate_dataset(seed: int = SEED) -> Dict[str, List[Dict[str, Any]]]:
    rng = random.Random(seed)
    all_records: List[Dict[str, Any]] = []
    train_split: List[Dict[str, Any]] = []
    val_split: List[Dict[str, Any]] = []
    test_split: List[Dict[str, Any]] = []

    global_id = 1
    for cfg in SCENARIO_CONFIGS:
        group: List[Dict[str, Any]] = []
        for _ in range(cfg["count"]):
            duration = rng.randint(*cfg["duration_range"])
            batteries = rng.randint(*cfg["batteries_range"])
            downs = rng.randint(*cfg["hunter_downs_range"])
            revives = rng.randint(*cfg["runner_revives_range"])
            escaped = cfg["escaped_count"]
            dur_fmt = format_duration(duration)
            dur_min = max(1, round(duration / 60))

            ctx = {
                "duration_min": dur_min,
                "escaped": escaped,
                "batteries": batteries,
                "downs": downs,
                "revives": revives,
            }

            t1, t2 = rng.sample(cfg["titles"], 2)
            s1 = nfc(rng.choice(cfg["templates_ref1"]).format(**ctx))
            s2 = nfc(rng.choice(cfg["templates_ref2"]).format(**ctx))

            lin = nfc(
                f"özetle: sonuç: {RESULT_TR[cfg['result']]} | süre: {dur_fmt} | dakika: {dur_min} | "
                f"kaçan: {escaped}/3 | batarya: {batteries}/5 | düşürme: {downs} | kurtarma: {revives}"
            )

            rec = {
                "match_id": f"ECHO_{global_id:03d}",
                "scenario_type": cfg["type"],
                "telemetry": {
                    "result": cfg["result"],
                    "duration_seconds": duration,
                    "duration_formatted": dur_fmt,
                    "escaped_count": escaped,
                    "total_runners": 3,
                    "batteries_placed": batteries,
                    "total_batteries": 5,
                    "hunter_downs": downs,
                    "runner_revives": revives,
                },
                "linearized_input": lin,
                "references": [
                    {
                        "ref_id": 1,
                        "title": t1,
                        "summary": s1,
                        "full_text": f"{t1} {s1}",
                        "target_seq": nfc(f"BAŞLIK: {t1} | ÖZET: {s1}"),
                    },
                    {
                        "ref_id": 2,
                        "title": t2,
                        "summary": s2,
                        "full_text": f"{t2} {s2}",
                        "target_seq": nfc(f"BAŞLIK: {t2} | ÖZET: {s2}"),
                    },
                ],
            }
            group.append(rec)
            all_records.append(rec)
            global_id += 1

        rng.shuffle(group)
        train_split.extend(group[:17])
        val_split.extend(group[17:21])
        test_split.extend(group[21:])

    rng.shuffle(train_split)
    rng.shuffle(val_split)
    rng.shuffle(test_split)
    return {
        "raw": all_records,
        "train": train_split,
        "val": val_split,
        "test": test_split,
    }


def main():
    parser = argparse.ArgumentParser(description="Echophobia NLP Stratified Dataset Generator")
    parser.add_argument("--force", action="store_true", help="Overwrite existing JSON files")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent.parent
    raw_file = project_root / "data" / "raw" / "telemetry_scenarios_200.json"
    proc_dir = project_root / "data" / "processed"

    if raw_file.exists() and not args.force:
        print(f"Dataset already exists at {raw_file}. Pass --force to regenerate.")
        return

    splits = generate_dataset(SEED)
    raw_file.parent.mkdir(parents=True, exist_ok=True)
    proc_dir.mkdir(parents=True, exist_ok=True)

    raw_file.write_text(json.dumps(splits["raw"], ensure_ascii=False, indent=2), encoding="utf-8")
    for name in ("train", "val", "test"):
        out_p = proc_dir / f"{name}.json"
        out_p.write_text(json.dumps(splits[name], ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Saved {len(splits[name])} scenarios to {out_p}")


if __name__ == "__main__":
    main()
