"""
Telemetry Linearization Module
Converts structured post-match game telemetry dictionaries into standardized Turkish
linearized sequences matching the parallel training corpus.

Example output:
  "özetle: sonuç: AVCI_ZAFERİ | süre: 02:14 | dakika: 2 | kaçan: 0/3 | batarya: 1/5 | düşürme: 3 | kurtarma: 1"
"""

from typing import Dict, Any
from text_utils import normalize_nfc


RESULT_MAP_TR = {
    "HUNTER_VICTORY": "AVCI_ZAFERİ",
    "RUNNER_VICTORY": "KAÇAN_ZAFERİ",
}

RESULT_MAP_EN = {
    "AVCI_ZAFERİ": "HUNTER_VICTORY",
    "KAÇAN_ZAFERİ": "RUNNER_VICTORY",
}


def linearize_telemetry(telemetry: Dict[str, Any], include_minutes: bool = True, task_prefix: str = "özetle:") -> str:
    """
    Transforms structured telemetry dict into a standardized NFC-normalized linear string.
    """
    raw_result = telemetry.get("result", "UNKNOWN")
    result_tr = RESULT_MAP_TR.get(raw_result, raw_result)
    duration_fmt = telemetry.get("duration_formatted", "00:00")
    duration_sec = telemetry.get("duration_seconds", 0)
    minutes = max(1, round(duration_sec / 60)) if duration_sec else 1
    escaped = telemetry.get("escaped_count", 0)
    total_runners = telemetry.get("total_runners", 3)
    batteries = telemetry.get("batteries_placed", 0)
    total_batteries = telemetry.get("total_batteries", 5)
    downs = telemetry.get("hunter_downs", 0)
    revives = telemetry.get("runner_revives", 0)

    parts = [
        f"sonuç: {result_tr}",
        f"süre: {duration_fmt}",
    ]
    if include_minutes:
        parts.append(f"dakika: {minutes}")

    parts.extend([
        f"kaçan: {escaped}/{total_runners}",
        f"batarya: {batteries}/{total_batteries}",
        f"düşürme: {downs}",
        f"kurtarma: {revives}",
    ])

    body = " | ".join(parts)
    full = f"{task_prefix} {body}" if task_prefix else body
    return normalize_nfc(full)


def parse_linearized(linearized_str: str) -> Dict[str, str]:
    """Parses a linearized string back into a key-value dictionary."""
    clean = normalize_nfc(linearized_str)
    if clean.lower().startswith("özetle:"):
        clean = clean[len("özetle:"):].strip()
    data: Dict[str, str] = {}
    for token in clean.split("|"):
        if ":" in token:
            k, v = token.split(":", 1)
            data[k.strip()] = v.strip()
    return data
