"""Vietnamese text normalization and tokenization."""
from __future__ import annotations

import re
import unicodedata

WORD = re.compile(r"[0-9]+(?:[/.,][0-9]+)*(?:/[a-z0-9đ-]+)*|[^\W\d_]+", re.UNICODE)


def nfc(s: str) -> str:
    return unicodedata.normalize("NFC", s)


def strip_accents(s: str) -> str:
    s = s.replace("đ", "d").replace("Đ", "D")
    return "".join(c for c in unicodedata.normalize("NFD", s) if unicodedata.category(c) != "Mn")


def normalize_for_match(s: str) -> str:
    """Used to compare quotes against chunks: NFC, lowercase, collapse whitespace."""
    return re.sub(r"\s+", " ", nfc(s).lower()).strip()


def tokens(s: str, accents: bool = True) -> list[str]:
    s = nfc(s).lower()
    if not accents:
        s = strip_accents(s)
    uni = WORD.findall(s)
    return uni + [f"{a}_{b}" for a, b in zip(uni, uni[1:])]   # syllable bigrams ~ Vietnamese words
