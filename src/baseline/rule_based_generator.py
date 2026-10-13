"""
Baseline Text Generation: Rule-Based and Template Generator
Implements deterministic heuristics and slot-filling templates based on telemetry thresholds.
Zero numerical hallucinations, but limited lexical diversity.
"""

from typing import Dict, Any


class RuleBasedGenerator:
    """
    Rule-based generator producing dynamic titles and micro summaries based on match telemetry thresholds.
    """

    def __init__(self):
        pass

    def generate(self, telemetry: Dict[str, Any]) -> Dict[str, str]:
        result = telemetry.get("result", "UNKNOWN")
        duration_sec = telemetry.get("duration_seconds", 0)
        duration_fmt = telemetry.get("duration_formatted", "00:00")
        duration_min = max(1, round(duration_sec / 60))
        escaped = telemetry.get("escaped_count", 0)
        total_runners = telemetry.get("total_runners", 3)
        batteries = telemetry.get("batteries_placed", 0)
        downs = telemetry.get("hunter_downs", 0)
        revives = telemetry.get("runner_revives", 0)

        # Rule Tree for Category Determination
        if result == "HUNTER_VICTORY":
            if duration_sec < 180 and batteries <= 1:
                title = "SWIFT MASSACRE!"
                summary = (
                    f"Avcı kaçışa fırsat tanımadı: {escaped}/{total_runners} kaçanla sadece "
                    f"{batteries} bataryanın ardından {duration_min} dakikada tüm ekip avlandı."
                )
            elif batteries == 5:
                title = "AMBUSH AT GATE!"
                summary = (
                    f"5 batarya tamamlandı ancak çıkış kapısında pusuya düşen {total_runners} kaçandan "
                    f"hiçbiri {duration_min} dakikalık savaşta sağ çıkamadı."
                )
            elif duration_sec >= 420:
                title = "WAR OF ATTRITION!"
                summary = (
                    f"{duration_min} dakikalık dişe diş mücadelede {batteries} batarya yerleştirildi "
                    f"ancak {downs} düşürme sonrası direniş çöktü."
                )
            else:
                title = "QUICK COLLAPSE!"
                summary = (
                    f"Ritüel henüz {batteries} bataryadayken çöktü; Avcı {duration_min} dakikada "
                    f"{downs} düşürme ile kaçanlara şans tanımadı."
                )
        else:  # RUNNER_VICTORY
            if escaped == 3 and downs <= 2 and duration_sec <= 330:
                title = "FLAWLESS ESCAPE!"
                summary = (
                    f"Kusursuz ekip çalışması: 5 bataryayı {duration_min} dakikada tamamlayan "
                    f"{escaped} kaçan da tek fire vermeden kurtuldu."
                )
            elif escaped == 1:
                title = "LONE SURVIVOR!"
                summary = (
                    f"İki arkadaşı düşen son kaçan, 5. bataryayı takarak {duration_min} dakikalık "
                    f"gerilimin ardından tek başına kurtuldu."
                )
            else:
                title = "BITTERSWEET ESCAPE!"
                summary = (
                    f"Ağır kayıplarla gelen zafer: {downs} düşürme ve kayıpların ardından {escaped} "
                    f"kaçan {duration_min} dakikada kapıdan süzüldü."
                )

        full_text = f"{title} {summary}"
        return {
            "title": title,
            "summary": summary,
            "full_text": full_text
        }


if __name__ == "__main__":
    generator = RuleBasedGenerator()
    sample_telemetry = {
        "result": "HUNTER_VICTORY",
        "duration_seconds": 134,
        "duration_formatted": "02:14",
        "escaped_count": 0,
        "total_runners": 3,
        "batteries_placed": 1,
        "total_batteries": 5,
        "hunter_downs": 3,
        "runner_revives": 0,
    }
    out = generator.generate(sample_telemetry)
    print("Baseline Output:")
    print("Title  :", out["title"])
    print("Summary:", out["summary"])
