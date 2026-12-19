import unicodedata

import pytest

from spaceword.text_norm import (
    is_vietnamese_syllable,
    normalize,
    strip_tone,
    syllables,
    tone_of,
    tone_placement_style,
)


def test_normalize_unifies_nfd_and_nfc():
    nfd = unicodedata.normalize("NFD", "học  sinh\t")
    assert nfd != "học sinh"
    assert normalize(nfd) == "học sinh"
    assert normalize(nfd) == unicodedata.normalize("NFC", "học sinh")


def test_syllables():
    assert syllables("  học   sinh ") == ("học", "sinh")
    assert syllables("") == ()


@pytest.mark.parametrize(
    "syl, tone",
    [("ma", "ngang"), ("mà", "huyen"), ("má", "sac"), ("mã", "nga"), ("mả", "hoi"), ("mạ", "nang"), ("ưỡn", "nga"), ("Đặng", "nang")],
)
def test_tone_of(syl, tone):
    assert tone_of(syl) == tone
    assert tone_of(unicodedata.normalize("NFD", syl)) == tone


def test_strip_tone_keeps_vowel_quality():
    assert strip_tone("giữa") == "giưa"
    assert strip_tone("Đặng") == "Đăng"
    assert strip_tone("nghiêng") == "nghiêng"


@pytest.mark.parametrize("s", ["học", "sinh", "nghiêng", "quốc", "gì", "giữa", "A", "người", "khuya", "Trường"])
def test_valid_syllables(s):
    assert is_vietnamese_syllable(s)


@pytest.mark.parametrize("s", ["Internet", "café", "web", "2024", "học sinh", "", "-", "zalo", "str", "fan"])
def test_invalid_syllables(s):
    assert not is_vietnamese_syllable(s)


@pytest.mark.parametrize(
    "s, style",
    [("hòa", "old"), ("hoà", "new"), ("thủy", "old"), ("thuỷ", "new"), ("hoàn", None), ("quý", None), ("hoa", None), ("khỏe", "old"), ("khoẻ", "new")],
)
def test_tone_placement_style(s, style):
    assert tone_placement_style(s) == style
