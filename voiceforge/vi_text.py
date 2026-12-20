"""Vietnamese text front end: turn written text into something the TTS model can read.

The MMS Vietnamese vocabulary has no punctuation, no f/j/w/z and almost no digits. Unknown
characters are dropped silently, so everything must be spelled out before synthesis.
"""

import json
import re
import unicodedata
from functools import lru_cache
from pathlib import Path

VERSION = "vi-text-1"
LEXICON_PATH = Path(__file__).parent / "lexicon_vi.json"

DIGITS = ["không", "một", "hai", "ba", "bốn", "năm", "sáu", "bảy", "tám", "chín"]
LETTERS = {
    "a": "a", "b": "bê", "c": "xê", "d": "đê", "đ": "đê", "e": "e", "ê": "ê", "f": "ép", "g": "giê",
    "h": "hát", "i": "i", "j": "gi", "k": "ca", "l": "lờ", "m": "mờ", "n": "nờ", "o": "o", "ô": "ô",
    "ơ": "ơ", "p": "pê", "q": "quy", "r": "rờ", "s": "ét", "t": "tê", "u": "u", "ư": "ư", "v": "vê",
    "w": "vê kép", "x": "ích", "y": "i dài", "z": "dét",
}  # fmt: skip
UNITS = {
    "km/h": "ki lô mét trên giờ", "m/s": "mét trên giây", "km²": "ki lô mét vuông", "km2": "ki lô mét vuông",
    "m²": "mét vuông", "m2": "mét vuông", "m³": "mét khối", "m3": "mét khối", "km": "ki lô mét", "cm": "xen ti mét",
    "mm": "mi li mét", "m": "mét", "kg": "ki lô gam", "mg": "mi li gam", "g": "gam", "ml": "mi li lít", "l": "lít",
    "ha": "héc ta", "°c": "độ xê", "kwh": "ki lô oát giờ", "kw": "ki lô oát", "gb": "gi ga bai", "mb": "mê ga bai",
}  # fmt: skip
MONEY = {"đ": "đồng", "₫": "đồng", "vnđ": "đồng", "vnd": "đồng", "$": "đô la", "usd": "đô la", "€": "ơ rô"}
NUMBER = r"\d{1,3}(?:\.\d{3})+(?:,\d+)?|\d+(?:[.,]\d+)?"
WORD = r"a-zà-ỹđ"


def number_to_vi(value: int) -> str:
    """Read a non-negative integer aloud in Vietnamese: 12 becomes "mười hai"."""
    for size, name in ((10**9, "tỷ"), (10**6, "triệu"), (1000, "nghìn")):
        if value >= size:
            head, rest = divmod(value, size)
            words = f"{number_to_vi(head)} {name}"
            if not rest:
                return words
            if rest < 100 and size == 1000:
                words += " không trăm"
                if rest < 10:
                    words += " linh"
            return f"{words} {number_to_vi(rest)}"
    if value >= 100:
        head, rest = divmod(value, 100)
        words = f"{DIGITS[head]} trăm"
        if not rest:
            return words
        return f"{words} {'linh ' if rest < 10 else ''}{number_to_vi(rest)}"
    if value < 10:
        return DIGITS[value]
    tens, unit = divmod(value, 10)
    words = "mười" if tens == 1 else f"{DIGITS[tens]} mươi"
    if unit == 0:
        return words
    if unit == 5:
        return f"{words} lăm"
    return f"{words} {'mốt' if unit == 1 and tens > 1 else DIGITS[unit]}"


def spell_digits(digits: str) -> str:
    return " ".join(DIGITS[int(d)] for d in digits)


def read_number(text: str) -> str:
    """Read a written number using Vietnamese separators: 1.234,5 (but 3.5 is also accepted)."""
    if re.fullmatch(r"\d{1,3}(?:\.\d{3})+(?:,\d+)?", text):
        text = text.replace(".", "")
    whole, _, fraction = text.replace(".", ",").partition(",")
    if len(whole) > 12 or (len(whole) > 1 and whole[0] == "0"):  # phone numbers and codes
        words = spell_digits(whole)
    else:
        words = number_to_vi(int(whole))
    if not fraction:
        return words
    if len(fraction) <= 2 and fraction[0] != "0":
        return f"{words} phẩy {number_to_vi(int(fraction))}"
    return f"{words} phẩy {spell_digits(fraction)}"


def _date(match: re.Match) -> str:
    day, month, year = int(match["d"]), int(match["m"]), match["y"]
    if not (1 <= day <= 31 and 1 <= month <= 12):
        return match[0]
    prefix = "mùng " if day <= 10 and not re.search(r"mùng\s*$", match.string[: match.start()]) else ""
    month_word = "tư" if month == 4 else number_to_vi(month)
    words = f"{prefix}{number_to_vi(day)} tháng {month_word}"
    return f"{words} năm {number_to_vi(int(year))}" if year else words


def _time(match: re.Match) -> str:
    hour, minute = int(match["h"]), int(match["min"] or 0)
    if hour > 24 or minute > 59:
        return match[0]
    return f"{number_to_vi(hour)} giờ" + (f" {number_to_vi(minute)}" if minute else "")


@lru_cache(maxsize=1)
def _groups() -> dict[str, dict[str, str]]:
    return json.loads(LEXICON_PATH.read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def lexicon() -> dict[str, str]:
    """Case-insensitive entries. The "viet_hoa" group only applies to capitals (AI versus ai)."""
    return {
        unicodedata.normalize("NFC", key).lower(): value
        for name, group in _groups().items()
        if name != "viet_hoa"
        for key, value in group.items()
    }


@lru_cache(maxsize=1)
def _lexicon_pattern() -> re.Pattern:
    keys = sorted(lexicon(), key=len, reverse=True)
    return re.compile(rf"(?<![{WORD}\d])(?:{'|'.join(map(re.escape, keys))})(?![{WORD}\d])")


SYLLABLE = re.compile(
    r"(?:ngh|ng|nh|gh|gi|kh|ph|th|tr|ch|qu|[bcdđghklmnprstvx])?[aeiouy]{1,3}(?:ng|nh|ch|[cmnpt])?"
)


def _read_capitals(match: re.Match) -> str:
    """Spell out abbreviations (ATM), but keep capitalized words (VIỆT NAM) and names (NASA)."""
    word = match[0].lower()
    special = _groups()["viet_hoa"].get(match[0])
    if special:
        return special
    if word in lexicon() or f"{word}." in lexicon() or word in UNITS or word in MONEY:
        return match[0]
    if SYLLABLE.fullmatch(word) or (len(word) > 3 and re.search(r"[aeiouy]", word)):
        return match[0]
    return " ".join(LETTERS[c] for c in word)


def to_spoken(text: str) -> str:
    """Expand numbers, dates, times, money, units, abbreviations and loanwords."""
    text = unicodedata.normalize("NFC", text)
    # Unknown all-caps abbreviations are spelled out, except in text written entirely in capitals.
    if not text.isupper():
        text = re.sub(r"(?<![\w])[A-ZĐ]{2,6}(?![\w])", _read_capitals, text)
    text = text.lower()
    text = _lexicon_pattern().sub(lambda m: lexicon()[m[0]], text)
    # Scores are read without "đến"; ranges need it. Codes such as 12-34-56 are left alone.
    text = re.sub(r"(tỷ số|tỉ số)(\s+(?:là\s+)?\d+)\s?[-–]\s?(\d+)", r"\1\2 \3", text)
    text = re.sub(r"(?<![\d-])(\d+(?:[.,]\d+)*)\s?[-–]\s?(\d+(?:[.,]\d+)*)(?![\d-])", r"\1 đến \2", text)
    text = re.sub(r"(tháng)\s+4(?![\d/.,])", r"\1 tư", text)
    text = re.sub(
        r"(?<![\d/])(?:(?P<pre>ngày)\s+)?(?P<d>\d{1,2})/(?P<m>\d{1,2})(?:/(?P<y>\d{4}))(?![\d/])",
        lambda m: f"{m['pre'] or 'ngày'} {_date(m)}", text,
    )
    text = re.sub(
        r"(?P<pre>ngày|mùng|hôm|sáng|trưa|chiều|tối|đêm)\s+(?P<d>\d{1,2})/(?P<m>\d{1,2})(?P<y>)(?![\d/])",
        lambda m: f"{m['pre']} {_date(m)}", text,
    )
    text = re.sub(
        rf"(?<![\d:])(?P<h>\d{{1,2}})(?::(?P<min>\d{{2}})|\s?h\s?(?P<m2>\d{{2}})?|\s?giờ\s(?P<m3>\d{{2}}))(?![\d:{WORD}])",
        lambda m: _time(re.match(r"(?P<h>\d+):(?P<min>\d+)", f"{m['h']}:{m['min'] or m['m2'] or m['m3'] or 0}")), text,
    )
    money = "|".join(map(re.escape, sorted(MONEY, key=len, reverse=True)))
    units = "|".join(map(re.escape, sorted(UNITS, key=len, reverse=True)))
    text = re.sub(rf"([$€])\s?({NUMBER})", lambda m: f"{read_number(m[2])} {MONEY[m[1]]}", text)
    text = re.sub(
        rf"({NUMBER})(\s?(?:nghìn|triệu|tỷ))?\s?({money})(?![{WORD}\d])",
        lambda m: f"{read_number(m[1])}{' ' + m[2].strip() if m[2] else ''} {MONEY[m[3]]}", text,
    )
    text = re.sub(
        rf"({NUMBER})\s?({units})(?![{WORD}\d/])", lambda m: f"{read_number(m[1])} {UNITS[m[2]]}", text
    )
    text = re.sub(rf"({NUMBER})\s?%", lambda m: f"{read_number(m[1])} phần trăm", text)
    text = re.sub(r"(?<=\d)/(?=\d)", " trên ", text)
    text = re.sub(NUMBER, lambda m: f" {read_number(m[0])} ", text)
    text = text.replace("&", " và ").replace("+", " cộng ").replace("@", " a còng ")
    # Last resort for foreign words: approximate letters the model does not know.
    for letter, sound in (("f", "ph"), ("j", "gi"), ("z", "d"), ("w", "u")):
        text = text.replace(letter, sound)
    text = re.sub(r"\s+([,.;:?!])", r"\1", text)
    return " ".join(text.split())


def split_phrases(text: str, min_words: int = 3) -> list[tuple[str, float]]:
    """Split spoken text into (phrase, pause in seconds): the model cannot see punctuation."""
    pauses = {",": 0.15, ":": 0.25, ";": 0.25, ".": 0.4, "!": 0.4, "?": 0.4, "…": 0.4, "\n": 0.4}
    phrases: list[tuple[str, float]] = []
    pending = ""
    for part in re.findall(r"[^,:;.!?…\n]*[,:;.!?…\n]*", text):
        mark = part[-1:] if part[-1:] in pauses else ""
        words = re.sub(rf"[^{WORD}\s'–-]", " ", part.lower())
        pending = " ".join(f"{pending} {words}".split())
        if not pending:
            continue
        if mark in (",", "") and len(pending.split()) < min_words:
            continue  # very short clauses sound clipped when synthesized alone
        phrases.append((pending, pauses.get(mark, 0.0)))
        pending = ""
    if pending:
        phrases.append((pending, 0.0))
    if phrases:
        phrases[-1] = (phrases[-1][0], 0.0)
    return phrases
