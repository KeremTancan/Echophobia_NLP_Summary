"""
Telemetry Linearization Module
Converts structured post-match game telemetry dictionaries into standardized linear text formats
for sequence-to-sequence conditional text generation models.
"""

from typing import Dict, Any


def linearize_telemetry(telemetry: Dict[str, Any], include_minutes: bool = True) -> str:
    """
    Transforms telemetry fields into a compact tokenized string.
    Example output:
    "result: HUNTER_VICTORY | duration: 02:14 | minutes: 2 | escaped: 0/3 | batteries: 1/5 | downs: 3 | revives: 1"
    """
    result = telemetry.get("result", "UNKNOWN")
    duration_fmt = telemetry.get("duration_formatted", "00:00")
    escaped = telemetry.get("escaped_count", 0)
    total_runners = telemetry.get("total_runners", 3)
    batteries = telemetry.get("batteries_placed", 0)
    total_batteries = telemetry.get("total_batteries", 5)
    downs = telemetry.get("hunter_downs", 0)
    revives = telemetry.get("runner_revives", 0)

    parts = [
        f"result: {result}",
        f"duration: {duration_fmt}",
    ]

    if include_minutes:
        duration_sec = telemetry.get("duration_seconds", 0)
        minutes = max(1, round(duration_sec / 60))
        parts.append(f"minutes: {minutes}")

    parts.extend([
        f"escaped: {escaped}/{total_runners}",
        f"batteries: {batteries}/{total_batteries}",
        f"downs: {downs}",
        f"revives: {revives}"
    ])

    return " | ".join(parts)


def parse_linearized(linearized_str: str) -> Dict[str, str]:
    """
    Parses a linearized string back into a key-value dictionary.
    """
    data = {}
    tokens = linearized_str.split("|")
    for token in tokens:
        if ":" in token:
            k, v = token.split(":", 1)
            data[k.strip()] = v.strip()
    return data
