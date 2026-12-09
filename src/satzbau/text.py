"""Text positions, quotes and sentence context.

Offsets are Unicode code points (Python `str` indices). Text is matched
literally - no normalisation: `Café` in NFC and in NFD are different text.

- `locate(text, quote)`: the quote's one occurrence (D11). An occurrence that
  starts or ends inside a character sequence - a combining mark, a zero-width
  joiner, a variation selector, an emoji modifier - is no occurrence: a quote
  never cuts a visible character apart.
- `context(text, start, end)`: the sentence(s) containing a span (D10). A
  sentence boundary is only taken where it is reliable; an uncertain one
  (`Dr. Meier`, `am 3. März`, `z. B. Fieber`) is not a boundary, so the
  context grows - towards the whole block, never towards less.
"""

import re
import unicodedata
from typing import List, Tuple

_JOINING = {0x200D, 0xFE0E, 0xFE0F, 0x20E3}
_ABBREVIATIONS = {
    "dr", "prof", "pd", "med", "dipl", "hr", "fr", "frl", "nr", "ca", "bzw", "ggf", "evtl", "usw", "vs",
    "z", "b", "u", "a", "d", "h", "o", "s", "v", "i", "e", "st", "str", "pat", "z.b", "u.a", "d.h", "o.g",
    "i.v", "i.m", "s.c", "p.o", "lt", "abt", "inkl", "max", "min", "mind", "tgl", "op", "zn", "vd", "v.a",
    "mr", "mrs", "ms", "no", "approx", "e.g", "i.e", "etc", "jan", "feb", "mär", "apr", "jun", "jul",
    "aug", "sep", "sept", "okt", "nov", "dez",
}
# a terminator, closing marks, whitespace, then what may start a sentence
_BOUNDARY = re.compile(r"[.!?]+[\"'»«”’)\]]*(?=\s+[\"'»«„“(]*[A-ZÄÖÜ])")
_WORD_BEFORE = re.compile(r"([\w.]+)$")


class QuoteError(ValueError):
    pass


class QuoteNotFound(QuoteError):
    pass


class QuoteAmbiguous(QuoteError):
    pass


def _joins(ch: str) -> bool:
    """Does `ch` attach to the character before it?"""
    cp = ord(ch)
    return (unicodedata.category(ch) in ("Mn", "Mc", "Me") or cp in _JOINING
            or 0x1F3FB <= cp <= 0x1F3FF or 0xE0020 <= cp <= 0xE007F)


def is_boundary(text: str, i: int) -> bool:
    """May a span start or end at code point `i` without cutting a character apart?"""
    if i <= 0 or i >= len(text):
        return 0 <= i <= len(text)
    return not _joins(text[i]) and text[i - 1] != "‍"


def occurrences(text: str, quote: str) -> List[int]:
    """Start offsets of every occurrence (overlapping ones too) on boundaries."""
    out, i = [], text.find(quote)
    while i >= 0:
        if is_boundary(text, i) and is_boundary(text, i + len(quote)):
            out.append(i)
        i = text.find(quote, i + 1)
    return out


def locate(text: str, quote: str) -> Tuple[int, int]:
    """(start, end) of the quote's single occurrence."""
    if not isinstance(quote, str) or not quote.strip():
        raise QuoteNotFound("an empty quote locates nothing")
    found = occurrences(text, quote)
    if not found:
        raise QuoteNotFound(f"quote not found: {quote!r}")
    if len(found) > 1:
        raise QuoteAmbiguous(f"quote occurs {len(found)} times: {quote!r}")
    return found[0], found[0] + len(quote)


def _reliable(text: str, match: re.Match) -> bool:
    terminator = text[match.start()]
    if terminator in "!?":
        return True
    word = _WORD_BEFORE.search(text, 0, match.start())
    if not word:
        return False
    token = word.group(1).lower().rstrip(".")
    if token.isdigit() or token in _ABBREVIATIONS or len(token) == 1:
        return False                           # ordinal (3. März), abbreviation, initial
    return True


def sentences(text: str) -> List[Tuple[int, int]]:
    """Sentence spans (start, end), terminator included, surrounding whitespace
    excluded. Line breaks always separate; uncertain boundaries do not."""
    cuts = sorted({m.end() for m in _BOUNDARY.finditer(text) if _reliable(text, m)}
                  | {i + 1 for i, ch in enumerate(text) if ch == "\n"})
    spans, start = [], 0
    for cut in cuts + [len(text)]:
        piece = text[start:cut]
        stripped = piece.strip()
        if stripped:
            s = start + (len(piece) - len(piece.lstrip()))
            spans.append((s, s + len(stripped)))
        start = cut
    return spans


def context(text: str, start: int, end: int) -> Tuple[int, int]:
    """The sentence(s) a span lies in - the whole text if none is found."""
    hit = [s for s in sentences(text) if s[0] < max(end, start + 1) and s[1] > start]
    if not hit:
        return 0, len(text)
    return hit[0][0], hit[-1][1]
