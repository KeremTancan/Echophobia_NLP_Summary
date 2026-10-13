"""
Echophobia NLP Summary - Synthetic Scenario and Parallel Dataset Generator
Generates 200 high-fidelity game telemetry scenarios paired with 2 human-quality reference titles and summaries.
"""

import json
import random
from pathlib import Path
from typing import Dict, List, Any

# Fixed seed for deterministic, reproducible generation
SEED = 42
random.seed(SEED)

SCENARIO_CONFIGS = [
    {
        "type": "SWIFT_MASSACRE",
        "count": 30,
        "result": "HUNTER_VICTORY",
        "duration_range": (80, 175),  # 01:20 - 02:55
        "escaped_count": 0,
        "batteries_range": (0, 1),
        "hunter_downs_range": (3, 4),
        "runner_revives_range": (0, 1),
        "titles": [
            ("SWIFT MASSACRE!", "HIZLI KATLİAM!"),
            ("NO ESCAPE!", "KAÇIŞ YOK!"),
            ("EARLY EXTINCTION!", "ERKEN İNFAZ!"),
            ("BRUTAL SLAUGHTER!", "ACIMASIZ AV!"),
            ("MERCILESS PURSUIT!", "MERHAMETSİZ TAKİP!"),
            ("INSTANT TERROR!", "ANİ DEHŞET!"),
        ],
        "summary_templates_ref1": [
            "Avcı kaçışa fırsat tanımadı: {escaped}/{total_runners} kaçanla sadece {batteries} bataryanın ardından {duration_min} dakikada tüm ekip avlandı.",
            "Korku kısa sürdü; Avcı {duration_min} dakikada {downs} düşürme ile {escaped} kaçana izin vermeden ritüeli durdurdu.",
            "Daha ilk bataryada av başladı; {duration_min} dakikalık baskında {total_runners} kurbanın tamamı saf dışı kaldı.",
        ],
        "summary_templates_ref2": [
            "{duration_min} dakikalık yıldırım avı: Sunağa sadece {batteries} batarya ulaştı ve kaçan sayısı {escaped} olarak kaldı.",
            "Kaçanlar organize olamadı; {downs} av hamlesiyle {duration_min} dakika içinde avcının ezici zaferi ilan edildi.",
            "Avcının erken darbesiyle {batteries} bataryada kalan kurbanların hiçbiri ({escaped}/{total_runners}) {duration_min} dakikayı aşamadı.",
        ]
    },
    {
        "type": "RITUAL_COMPLETED_BUT_AMBUSHED",
        "count": 30,
        "result": "HUNTER_VICTORY",
        "duration_range": (360, 540),  # 06:00 - 09:00
        "escaped_count": 0,
        "batteries_range": (5, 5),
        "hunter_downs_range": (6, 9),
        "runner_revives_range": (3, 6),
        "titles": [
            ("AMBUSH AT GATE!", "KAPIDA PUSU!"),
            ("RITUAL SHATTERED!", "KIRILAN RİTÜEL!"),
            ("SO CLOSE YET FAILED!", "KAPININ EŞİĞİNDE!"),
            ("HEARTBREAK AT ALTAR!", "SUNAKTA BOZGUN!"),
            ("TRAGIC COLLAPSE!", "TRAJİK SON!"),
        ],
        "summary_templates_ref1": [
            "5 batarya tamamlandı ancak çıkış kapısında pusuya düşen {total_runners} kaçandan hiçbiri {duration_min} dakikalık savaşta sağ çıkamadı.",
            "Tüm bataryalar sunağa taşınsa da Avcı kapıyı tuttu; {downs} düşürme sonrası {escaped} kişi kurtulabildi.",
            "Büyük ritüel tamamlandı fakat {revives} kurtarma denemesine rağmen avcı {duration_min} dakikada kaçışı kanla mühürledi.",
        ],
        "summary_templates_ref2": [
            "Kaçanlar 5 bataryayı taktı fakat son kapıda ezildi; {duration_min} dakikalık direnişte kaçan sayısı {escaped} oldu.",
            "Çıkış kapısındaki kıyım: {revives} kurtarmaya karşılık {downs} düşürme yapan Avcı, {duration_min} dakikada ritüeli hezimete çevirdi.",
            "Tamamlanan 5 batarya umut verse de Avcı geçit vermedi; {duration_min} dakika sonunda sıfır kaçanla av zaferi geldi.",
        ]
    },
    {
        "type": "ATTRITION_HUNT",
        "count": 30,
        "result": "HUNTER_VICTORY",
        "duration_range": (420, 660),  # 07:00 - 11:00
        "escaped_count": 0,
        "batteries_range": (2, 4),
        "hunter_downs_range": (5, 8),
        "runner_revives_range": (3, 6),
        "titles": [
            ("WAR OF ATTRITION!", "TÜKENİŞ SAVAŞI!"),
            ("RELENTLESS HUNT!", "AMANSIZ TAKİP!"),
            ("BLOODY RESISTANCE!", "KANLI DİRENİŞ!"),
            ("EXHAUSTION CLAIMS ALL!", "TÜKENEN UMUTLAR!"),
            ("BITTER DEFEAT!", "ACI BOZGUN!"),
        ],
        "summary_templates_ref1": [
            "{duration_min} dakikalık dişe diş mücadelede {batteries} batarya yerleştirildi ancak {downs} düşürme sonrası direniş çöktü.",
            "Kaçanlar {revives} kez birbirini kurtardı fakat {duration_min} dakika sonunda Avcı {batteries} bataryada kalan ekibi tüketti.",
            "Uzun süren amansız kovalamaca: {batteries} batarya ve {revives} kurtarmaya rağmen {duration_min} dakikada sıfır kaçanla sonlandı.",
        ],
        "summary_templates_ref2": [
            "Avcı sabırla avladı; {duration_min} dakikada {downs} düşürme ile {batteries} bataryaya ulaşan tüm kaçanları etkisiz kıldı.",
            "{duration_min} dakikalık yıpratma savaşında {revives} canlandırma yapıldı ama {escaped} kaçanla avcının mutlak üstünlüğü perçinlendi.",
            "Kaçanların {batteries} bataryalık gayreti yetmedi; {duration_min} dakikalık gerilimde avcı adım adım zafere yürüdü.",
        ]
    },
    {
        "type": "TEAM_TRIUMPH_FLAWLESS",
        "count": 30,
        "result": "RUNNER_VICTORY",
        "duration_range": (180, 310),  # 03:00 - 05:10
        "escaped_count": 3,
        "batteries_range": (5, 5),
        "hunter_downs_range": (0, 2),
        "runner_revives_range": (0, 2),
        "titles": [
            ("FLAWLESS ESCAPE!", "KUSURSUZ KAÇIŞ!"),
            ("MASTERFUL RITUAL!", "KUSURSUZ RİTÜEL!"),
            ("PERFECT RUN!", "TAM KADRO KURTULUŞ!"),
            ("HUNTER OUTPLAYED!", "AVC коло EVRİLDİ!"),
            ("TOTAL TRIUMPH!", "MUTLAK ZAFER!"),
        ],
        "summary_templates_ref1": [
            "Kusursuz ekip çalışması: 5 bataryayı {duration_min} dakikada tamamlayan {escaped} kaçan da tek fire vermeden kurtuldu.",
            "Avcıya geçit yok: {duration_min} dakikada tamamlanan ritüel sonrası {escaped}/{total_runners} oyuncu güvenle haritayı terk etti.",
            "Hızlı ve organize kaçış; sadece {downs} düşürme yaşayan ekip, {duration_min} dakikada 5 bataryayla zafere ulaştı.",
        ],
        "summary_templates_ref2": [
            "{duration_min} dakikada 5 batarya kuruldu ve {escaped} kaçanın tamamı avcıyı geride bırakarak zaferi kucakladı.",
            "Ritüel hızla mühürlendi; {downs} darbeye karşın {escaped} oyuncu {duration_min} dakikada eksiksiz kaçmayı başardı.",
            "Kaçanların taktik zaferi: 5 batarya tamamlandı, {duration_min} dakikalık fırtınada {escaped} kurban da özgürlüğe kavuştu.",
        ]
    },
    {
        "type": "NARROW_ESCAPE_HIGH_CASUALTY",
        "count": 30,
        "result": "RUNNER_VICTORY",
        "duration_range": (360, 600),  # 06:00 - 10:00
        "escaped_count": 2,
        "batteries_range": (5, 5),
        "hunter_downs_range": (4, 7),
        "runner_revives_range": (2, 5),
        "titles": [
            ("BITTERSWEET ESCAPE!", "BURUK KURTULUŞ!"),
            ("SACRIFICE FOR SURVIVAL!", "BEDEL ÖDENEN ZAFER!"),
            ("BLOOD AT THE GATE!", "KAPIDAKİ BEDEL!"),
            ("SURVIVORS EMERGE!", "HAYATTA KALANLAR!"),
            ("NARROW VICTORY!", "KIL PAYI ZAFER!"),
        ],
        "summary_templates_ref1": [
            "Ağır kayıplarla gelen zafer: {downs} düşürme ve 1 kurbanın ardından {escaped} kaçan {duration_min} dakikada kapıdan süzüldü.",
            "5 batarya devreye girdi; {revives} kurtarma ile direnen kaçanlar {duration_min} dakika sonunda 2 kişiyle kaçışı başardı.",
            "Büyük fedakarlıkla {duration_min} dakikada biten maçta, Avcının {downs} düşürmesine rağmen {escaped} oyuncu kurtuldu.",
        ],
        "summary_templates_ref2": [
            "{duration_min} dakikalık kanlı mücadele: 1 arkadaşları geride kalsa da {escaped} kaçan 5 bataryayı takıp kurtuldu.",
            "Avcının {downs} darbesine direnen ekipte {revives} canlandırma yapıldı; {duration_min} dakika sonunda {escaped} kişi sağ çıktı.",
            "Kapıda verilen cana rağmen 5 batarya tamamlandı; {duration_min} dakikalık cehennemden {escaped} kaçan sıyrıldı.",
        ]
    },
    {
        "type": "LAST_RUNNER_HEROICS",
        "count": 25,
        "result": "RUNNER_VICTORY",
        "duration_range": (380, 640),  # 06:20 - 10:40
        "escaped_count": 1,
        "batteries_range": (5, 5),
        "hunter_downs_range": (5, 8),
        "runner_revives_range": (2, 5),
        "titles": [
            ("LONE SURVIVOR!", "SON KURTULAN!"),
            ("HEROIC CLUTCH!", "SON NEFESTE KAÇIŞ!"),
            ("MIRACLE AT EXIT!", "MUCİZEVİ KURTULUŞ!"),
            ("THE SOLE ESCAPE!", "TEK BAŞINA ZAFER!"),
            ("CLUTCH MOMENT!", "KRİTİK HAMLE!"),
        ],
        "summary_templates_ref1": [
            "İki arkadaşı düşen son kaçan, 5. bataryayı takarak {duration_min} dakikalık gerilimin ardından tek başına kurtuldu.",
            "Tek kişilik mucize: {downs} düşürmeye rağmen pes etmeyen son kurban, {duration_min} dakikada kapıdan tek başına çıktı.",
            "Takım arkadaşları elense de son kaçan {duration_min} dakikada 5 bataryayı tamamlayıp avcıyı atlatmayı bildi.",
        ],
        "summary_templates_ref2": [
            "{duration_min} dakikalık kabustan tek sağ çıkan: {downs} av hamlesine rağmen son kurban kapıya ulaştı.",
            "Büyük drama; {revives} canlandırma yetmedi ama son hayatta kalan {duration_min} dakikada ritüeli bitirip kaçtı.",
            "Tek bir kurtulan ({escaped}/{total_runners}); {duration_min} dakikalık ölüm kalım savaşında 5 bataryayı mühürleyip kurtuldu.",
        ]
    },
    {
        "type": "EARLY_COLLAPSE",
        "count": 25,
        "result": "HUNTER_VICTORY",
        "duration_range": (180, 270),  # 03:00 - 04:30
        "escaped_count": 0,
        "batteries_range": (1, 2),
        "hunter_downs_range": (3, 5),
        "runner_revives_range": (0, 2),
        "titles": [
            ("QUICK COLLAPSE!", "HIZLI ÇÖKÜŞ!"),
            ("BROKEN DEFENSE!", "DAĞILAN EKİP!"),
            ("FAILED RITUAL!", "YARIDA KALAN RİTÜEL!"),
            ("DARK AMBUSH!", "KARANLIK BASKIN!"),
            ("DISASTER STRIKES!", "FELAKET BASKINI!"),
        ],
        "summary_templates_ref1": [
            "Ritüel henüz {batteries} bataryadayken çöktü; Avcı {duration_min} dakikada {downs} düşürme ile kaçanlara şans tanımadı.",
            "Organizasyon eksikliği felaket getirdi: {duration_min} dakikada {escaped} kaçanla sadece {batteries} batarya taşınabildi.",
            "Kaçanlar tutunamadı; {duration_min} dakika içinde {downs} av darbesi vuran Avcı maçı erken kopardı.",
        ],
        "summary_templates_ref2": [
            "{batteries} bataryada kalan kurbanlar {duration_min} dakikayı geçemedi; {escaped} kurtulanla avcı mutlak hakimiyet kurdu.",
            "Savunma erken yarıldı: {revives} canlandırmaya rağmen {duration_min} dakikada {total_runners} oyuncu da avlandı.",
            "{duration_min} dakikalık kısa serüven: {batteries} batarya tamamlanabildi ve tüm kaçanlar ({escaped}/{total_runners}) elendi.",
        ]
    }
]


def format_duration(seconds: int) -> str:
    m = seconds // 60
    s = seconds % 60
    return f"{m:02d}:{s:02d}"


def duration_to_text_minutes(seconds: int) -> str:
    # Approximate minute expression for Turkish summary text (e.g., 2 dakikada, 3 dakikada)
    m = round(seconds / 60)
    return str(max(1, m))


def generate_dataset() -> List[Dict[str, Any]]:
    dataset = []
    global_id = 1

    for config in SCENARIO_CONFIGS:
        for _ in range(config["count"]):
            duration = random.randint(*config["duration_range"])
            batteries = random.randint(*config["batteries_range"])
            downs = random.randint(*config["hunter_downs_range"])
            revives = random.randint(*config["runner_revives_range"])
            escaped = config["escaped_count"]
            total_runners = 3

            dur_formatted = format_duration(duration)
            dur_min = duration_to_text_minutes(duration)

            context_vars = {
                "duration_min": dur_min,
                "duration_formatted": dur_formatted,
                "escaped": escaped,
                "total_runners": total_runners,
                "batteries": batteries,
                "downs": downs,
                "revives": revives,
            }

            # Select title pair
            title_pair = random.choice(config["titles"])
            ref1_title = title_pair[0]
            ref2_title = title_pair[1]

            # Select summaries
            ref1_tpl = random.choice(config["summary_templates_ref1"])
            ref2_tpl = random.choice(config["summary_templates_ref2"])

            summary_1 = ref1_tpl.format(**context_vars)
            summary_2 = ref2_tpl.format(**context_vars)

            # Linearized representation for Seq2Seq / Transformers
            linearized_input = (
                f"result: {config['result']} | "
                f"duration: {dur_formatted} | "
                f"escaped: {escaped}/{total_runners} | "
                f"batteries: {batteries}/5 | "
                f"downs: {downs} | "
                f"revives: {revives}"
            )

            record = {
                "match_id": f"ECHO_{global_id:03d}",
                "scenario_type": config["type"],
                "telemetry": {
                    "result": config["result"],
                    "duration_seconds": duration,
                    "duration_formatted": dur_formatted,
                    "escaped_count": escaped,
                    "total_runners": total_runners,
                    "batteries_placed": batteries,
                    "total_batteries": 5,
                    "hunter_downs": downs,
                    "runner_revives": revives,
                },
                "linearized_input": linearized_input,
                "references": [
                    {
                        "ref_id": 1,
                        "title": ref1_title,
                        "summary": summary_1,
                        "full_text": f"{ref1_title} {summary_1}"
                    },
                    {
                        "ref_id": 2,
                        "title": ref2_title,
                        "summary": summary_2,
                        "full_text": f"{ref2_title} {summary_2}"
                    }
                ]
            }
            dataset.append(record)
            global_id += 1

    # Shuffle deterministically
    random.shuffle(dataset)
    return dataset


def split_and_save(dataset: List[Dict[str, Any]], base_dir: Path):
    raw_dir = base_dir / "data" / "raw"
    proc_dir = base_dir / "data" / "processed"
    raw_dir.mkdir(parents=True, exist_ok=True)
    proc_dir.mkdir(parents=True, exist_ok=True)

    # Save full 200 raw scenarios
    raw_file = raw_dir / "telemetry_scenarios_200.json"
    with open(raw_file, "w", encoding="utf-8") as f:
        json.dump(dataset, f, ensure_ascii=False, indent=2)
    print(f"Saved {len(dataset)} scenarios to {raw_file}")

    # Split: 70% Train (140), 15% Val (30), 15% Test (30)
    train_data = dataset[:140]
    val_data = dataset[140:170]
    test_data = dataset[170:]

    for name, split in [("train.json", train_data), ("val.json", val_data), ("test.json", test_data)]:
        target_path = proc_dir / name
        with open(target_path, "w", encoding="utf-8") as f:
            json.dump(split, f, ensure_ascii=False, indent=2)
        print(f"Saved {len(split)} items to {target_path}")


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent.parent
    data = generate_dataset()
    split_and_save(data, project_root)
    print("Dataset generation completed successfully.")
