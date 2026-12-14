"""
Baseline Text Generation: Rule-Based and Slot-Filling Generator
Implements deterministic threshold rules over all 8 match archetypes plus
dynamic pre-match role briefings (Hunter / Runner).

Characteristics (Course Week 1 & Report Section 4.1):
- Zero numerical hallucinations (100% faithfulness to telemetry slots).
- Strictly obeys the 10-second lobby length constraint (<20 words).
- Low lexical diversity (low Distinct-1 / Distinct-2): repeats identical surface
  templates once rule branches saturate.
"""

from typing import Dict, Any, Optional


class RuleBasedGenerator:
    """
    Deterministic rule-based baseline producing dynamic titles, micro-summaries,
    and pre-match role briefings from structured telemetry.
    """

    def generate(self, telemetry: Dict[str, Any]) -> Dict[str, str]:
        result = telemetry.get("result", "UNKNOWN")
        duration_sec = int(telemetry.get("duration_seconds", 0))
        duration_min = max(1, round(duration_sec / 60))
        escaped = int(telemetry.get("escaped_count", 0))
        total_runners = int(telemetry.get("total_runners", 3))
        batteries = int(telemetry.get("batteries_placed", 0))
        total_batteries = int(telemetry.get("total_batteries", 5))
        downs = int(telemetry.get("hunter_downs", 0))
        revives = int(telemetry.get("runner_revives", 0))

        # 8-branch deterministic decision tree matching all game archetypes
        if result == "HUNTER_VICTORY":
            if batteries == 0:
                title = "COMPLETE SHUTOUT!"
                summary = (
                    f"Ritüel hiç başlayamadı: {batteries}/{total_batteries} batarya ve "
                    f"{escaped}/{total_runners} kaçanla Avcı {duration_min} dakikada tam hakimiyet kurdu."
                )
            elif batteries == total_batteries:
                title = "AMBUSH AT THE GATE!"
                summary = (
                    f"{batteries}/{total_batteries} batarya tamamlandı ancak çıkış kapısında pusuya düşen "
                    f"{total_runners} kaçandan hiçbiri {duration_min} dakikada sağ çıkamadı."
                )
            elif duration_sec < 180 and batteries <= 1:
                title = "SWIFT MASSACRE!"
                summary = (
                    f"Avcı kaçışa fırsat tanımadı: {escaped}/{total_runners} kaçanla sadece "
                    f"{batteries} bataryanın ardından {duration_min} dakikada tüm ekip avlandı."
                )
            elif duration_sec >= 420:
                title = "WAR OF ATTRITION!"
                summary = (
                    f"{duration_min} dakikalık dişe diş mücadelede {batteries}/{total_batteries} batarya "
                    f"takıldı ancak {downs} düşürme sonrası direniş çöktü."
                )
            else:
                title = "QUICK COLLAPSE!"
                summary = (
                    f"Ritüel {batteries}/{total_batteries} bataryada yarıda kaldı; Avcı {duration_min} "
                    f"dakikada {downs} düşürme ile kaçanları durdurdu."
                )
        else:  # RUNNER_VICTORY
            if escaped == total_runners and downs <= 2 and duration_sec <= 330:
                title = "FLAWLESS ESCAPE!"
                summary = (
                    f"Kusursuz ekip çalışması: {batteries}/{total_batteries} bataryayı {duration_min} "
                    f"dakikada tamamlayan {escaped}/{total_runners} kaçan da tek fire vermeden kurtuldu."
                )
            elif escaped == 1:
                title = "LONE SURVIVOR!"
                summary = (
                    f"İki arkadaşı düşen son kaçan, {batteries}/{total_batteries} bataryayı tamamlayıp "
                    f"{duration_min} dakikalık gerilimin ardından tek başına ({escaped}/{total_runners}) kurtuldu."
                )
            elif escaped == total_runners:
                title = "FULL TEAM ESCAPE!"
                summary = (
                    f"Zorlu savaşta {downs} düşürmeye ve {revives} kurtarmaya rağmen "
                    f"{escaped}/{total_runners} kaçan {duration_min} dakikada {batteries} bataryayla kaçtı."
                )
            else:
                title = "BITTERSWEET ESCAPE!"
                summary = (
                    f"Ağır kayıplarla gelen zafer: {downs} düşürmeye rağmen {escaped}/{total_runners} "
                    f"kaçan {duration_min} dakikada {batteries} bataryayı tamamlayıp kurtuldu."
                )

        full_text = f"{title} {summary}"
        return {
            "title": title,
            "summary": summary,
            "full_text": full_text,
            "raw_text": f"BAŞLIK: {title} | ÖZET: {summary}",
        }

    def generate_role_intro(
        self,
        role: str,
        map_zone: str = "Terk Edilmiş Şantiye",
        battery_goal: int = 5,
        runner_count: int = 3,
    ) -> Dict[str, str]:
        """Generates a deterministic pre-match role briefing (Report Section 1.2)."""
        role_upper = role.upper()
        if role_upper == "HUNTER":
            title = "HUNT THE ECHOES!"
            briefing = (
                f"{map_zone} bölgesinde {runner_count} kaçan {battery_goal} batarya arıyor; "
                f"ses dalgalarını izle ve kaçışı engelle."
            )
        else:
            title = "STAY QUIET, ESCAPE!"
            briefing = (
                f"{map_zone} bölgesinde {runner_count} kişilik ekibinle {battery_goal} bataryayı "
                f"sunağa taşı ve Avcıya yakalanmadan kaç."
            )
        return {"role": role_upper, "title": title, "briefing": briefing}


if __name__ == "__main__":
    import sys
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    gen = RuleBasedGenerator()
    sample = {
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
    print("Match Summary:", gen.generate(sample))
    print("Hunter Intro :", gen.generate_role_intro("HUNTER"))
    print("Runner Intro :", gen.generate_role_intro("RUNNER"))
