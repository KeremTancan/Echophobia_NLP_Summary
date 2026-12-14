"""
Turkish-aware Text Normalization, Tokenization, and Structured Output Parsing Utilities.
Implements Unicode NFC normalization (Course Week 2, Slide 34) and Turkish-aware case folding
(Course Week 3, Slide 8) to prevent combining-dot (U+0307) artifacts and OOV splits.
"""

import re
import unicodedata
from typing import Dict, List, Tuple


_TR_LOWER_MAP = str.maketrans({
    "İ": "i",
    "I": "ı",
    "Ğ": "ğ",
    "Ü": "ü",
    "Ş": "ş",
    "Ö": "ö",
    "Ç": "ç",
})


def normalize_nfc(text: str) -> str:
    """Applies Unicode NFC normalization and collapses redundant whitespace."""
    if not text:
        return ""
    text = unicodedata.normalize("NFC", text)
    # Remove stray combining dot above (U+0307) if introduced by naive .lower() on 'İ'
    text = text.replace("\u0307", "")
    return re.sub(r"\s+", " ", text).strip()


def tr_lower(text: str) -> str:
    """Turkish-aware lowercasing after Unicode NFC normalization."""
    text = normalize_nfc(text)
    return text.translate(_TR_LOWER_MAP).lower()


def tokenize_words(text: str) -> List[str]:
    """Extracts lowercase word/number tokens for metrics and lexical diversity."""
    text = tr_lower(text)
    return re.findall(r"\b\w+\b", text, re.UNICODE)


def tokenize_seq2seq(text: str) -> List[str]:
    """
    Tokenizes text for word-level Seq2Seq while preserving punctuation and ratio expressions
    (e.g., '0/3', '5/5', '02:14') as atomic tokens so numbers don't shatter into fragments.
    """
    text = normalize_nfc(text)
    # Keep timestamps (02:14), ratios (0/3), words, and single punctuation marks
    pattern = r"\d+:\d+|\d+/\d+|\w+|[^\w\s]"
    tokens = re.findall(pattern, text, re.UNICODE)
    # Lowercase Turkish tokens safely; preserve all-caps English title casing via uniform tr_lower
    return [t.translate(_TR_LOWER_MAP).lower() for t in tokens]


def detokenize_seq2seq(tokens: List[str]) -> str:
    """Reconstructs readable text from Seq2Seq token list."""
    if not tokens:
        return ""
    text = " ".join(tokens)
    # Clean spacing around punctuation
    text = re.sub(r"\s+([.,!?;:])", r"\1", text)
    text = re.sub(r"\(\s+", "(", text)
    text = re.sub(r"\s+\)", ")", text)
    text = re.sub(r"\s*\|\s*", " | ", text)
    return normalize_nfc(text)


def parse_structured_output(raw_text: str) -> Dict[str, str]:
    """
    Parses structured model output of the form:
      'BAŞLIK: SWIFT MASSACRE! | ÖZET: Avcı 2 dakikada...'
    into {'title': ..., 'summary': ..., 'full_text': ..., 'raw_text': ...}.
    Falls back gracefully if delimiters are missing or partially malformed.
    """
    cleaned = normalize_nfc(raw_text)
    title = ""
    summary = ""

    # Match BAŞLIK: ... | ÖZET: ... (case-insensitive)
    match = re.search(
        r"(?:başlık|baslik)\s*:\s*(.*?)\s*\|\s*(?:özet|ozet)\s*:\s*(.*)",
        cleaned,
        re.IGNORECASE,
    )
    if match:
        title = match.group(1).strip()
        summary = match.group(2).strip()
    elif "|" in cleaned:
        left, right = cleaned.split("|", 1)
        title = re.sub(r"^(?:başlık|baslik)\s*:\s*", "", left, flags=re.IGNORECASE).strip()
        summary = re.sub(r"^(?:özet|ozet)\s*:\s*", "", right, flags=re.IGNORECASE).strip()
    else:
        # Fallback: split on first '!' if present
        excl = cleaned.find("!")
        if 0 < excl < 45:
            title = cleaned[: excl + 1].strip()
            summary = cleaned[excl + 1 :].strip()
        else:
            title = "MATCH SUMMARY!"
            summary = cleaned

    # Uppercase English/Turkish display title cleanly
    if title:
        title = title.upper()
        if not title.endswith("!") and not title.endswith("."):
            title = title + "!"

    if summary:
        summary = summary[0].upper() + summary[1:] if len(summary) > 1 else summary.upper()

    full_text = f"{title} {summary}".strip()
    return {
        "title": title,
        "summary": summary,
        "full_text": full_text,
        "raw_text": cleaned,
    }
