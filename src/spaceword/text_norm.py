"""Vietnamese text normalization and syllable utilities.

Every string that reaches a tokenizer must go through `normalize` first: the same
Vietnamese letter can be stored precomposed (NFC, "ọ" = U+1ECD) or decomposed
(NFD, "o" + U+0323), and the two spellings tokenize differently.

Note: NFC does NOT unify the two tone-placement conventions ("hoà" vs "hòa",
"thuỷ" vs "thủy"). Both are valid NFC strings. We keep them as they are in the
source corpus (see DECISIONS.md) and only flag them with `tone_placement_style`.
"""

from __future__ import annotations

import re
import unicodedata

# Combining marks for the five written tones. Circumflex (U+0302), breve (U+0306)
# and horn (U+031B) are part of the vowel letter, not tone marks.
TONE_MARKS: dict[str, str] = {
    "\u0300": "huyen",  # grave        à
    "\u0301": "sac",  # acute        á
    "\u0303": "nga",  # tilde        ã
    "\u0309": "hoi",  # hook above   ả
    "\u0323": "nang",  # dot below    ạ
}
TONE_NONE = "ngang"

_WS = re.compile(r"\s+")

# Permissive phonotactic template of a toneless, lowercase Vietnamese syllable:
# optional onset, 1-3 vowel letters (nucleus plus glides), optional final consonant.
# It accepts a few non-existing syllables but rejects most foreign words
# (consonant clusters, f/j/w/z, finals like -rn, -s, -l), which is its purpose.
_ONSET = r"(?:ngh|ng|nh|ch|gh|gi|kh|ph|qu|th|tr|b|c|d|đ|g|h|k|l|m|n|p|r|s|t|v|x)?"
_VOWELS = r"[aăâeêioôơuưy]{1,3}"
_CODA = r"(?:ch|ng|nh|c|m|n|p|t)?"
_SYLLABLE = re.compile(rf"{_ONSET}{_VOWELS}{_CODA}")


def nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


def normalize(text: str) -> str:
    """NFC, then collapse every run of whitespace to one space and strip the ends."""
    return _WS.sub(" ", nfc(text)).strip()


def syllables(word: str) -> tuple[str, ...]:
    """Split a (normalized) Vietnamese word into its space-separated syllables."""
    return tuple(normalize(word).split(" ")) if word.strip() else ()


def strip_tone(syllable: str) -> str:
    """Remove the tone mark but keep vowel-quality marks: "giữa" -> "giưa"."""
    decomposed = unicodedata.normalize("NFD", syllable)
    return nfc("".join(ch for ch in decomposed if ch not in TONE_MARKS))


def tone_of(syllable: str) -> str:
    """Tone name of a syllable ("ngang" if no tone mark). Raises if it carries two."""
    marks = [TONE_MARKS[ch] for ch in unicodedata.normalize("NFD", syllable) if ch in TONE_MARKS]
    if len(marks) > 1:
        raise ValueError(f"more than one tone mark in {syllable!r}")
    return marks[0] if marks else TONE_NONE


def is_vietnamese_syllable(token: str) -> bool:
    """True if `token` looks like one native Vietnamese syllable (case-insensitive)."""
    token = nfc(token)
    if not token or " " in token:
        return False
    try:
        tone_of(token)
    except ValueError:
        return False
    return _SYLLABLE.fullmatch(strip_tone(token.lower())) is not None


def tone_placement_style(syllable: str) -> str | None:
    """'old' / 'new' for the ambiguous rhymes oa, oe, uy (no final consonant), else None.

    Old style ("kiểu cũ") puts the tone on the first vowel ("hòa", "thủy"); new style
    ("kiểu mới") on the main, second vowel ("hoà", "thuỷ"). Only open rhymes are
    ambiguous; "hoàn" has one spelling.
    """
    low = nfc(syllable.lower())
    base = strip_tone(low)
    m = re.search(r"(oa|oe|uy)$", base)
    if m is None or tone_of(low) == TONE_NONE:
        return None
    # Ignore "qu" + y/a/e: there "u" is part of the onset, so placement is fixed.
    if base[: m.start() + 1].endswith("qu"):
        return None
    first_vowel = unicodedata.normalize("NFD", low[m.start()])
    return "old" if any(ch in TONE_MARKS for ch in first_vowel) else "new"
