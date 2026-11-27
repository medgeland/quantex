"""Привязка цитат к тексту документа (anti-hallucination).

Каждое нарушение, которое вернула модель, содержит цитату. Агент ищет её
в исходном тексте и вычисляет номер строки сам. Если цитату найти нельзя,
нарушение помечается как непривязанное и не попадает в основной отчёт.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from difflib import SequenceMatcher

from .loader import Document

_PUNCT = re.compile(r"[\s*_`|«»\"'“”„()\[\]]+")


def _norm(s: str) -> str:
    s = s.lower().replace("ё", "е").replace("–", "-").replace("—", "-")
    return _PUNCT.sub(" ", s).strip()


@dataclass
class Match:
    found: bool
    line: int | None
    line_end: int | None
    exact: str  # фрагмент исходного текста
    score: float


class Grounder:
    def __init__(self, doc: Document):
        self.doc = doc
        # нормализованный текст + карта «позиция → номер строки»
        parts, self._pos2line = [], []
        for i, line in enumerate(doc.lines, 1):
            n = _norm(line)
            if not n:
                continue
            parts.append(n)
            self._pos2line.extend([i] * (len(n) + 1))
        self._text = " ".join(parts)

    def _line(self, pos: int) -> int:
        pos = max(0, min(pos, len(self._pos2line) - 1))
        return self._pos2line[pos] if self._pos2line else 1

    def locate(self, quote: str, min_score: float = 0.82) -> Match:
        q = _norm(quote or "")
        if len(q) < 3:
            return Match(False, None, None, "", 0.0)
        idx = self._text.find(q)
        if idx >= 0:
            a, b = self._line(idx), self._line(idx + len(q) - 1)
            return Match(True, a, b, quote.strip(), 1.0)
        # приблизительный поиск: модель могла слегка перефразировать или склеить строки
        best = (0.0, -1)
        L = len(q)
        anchors = {q[:12], q[-12:], q[L // 2 - 6 : L // 2 + 6]} if L >= 24 else {q[: max(3, L // 2)]}
        starts: set[int] = set()
        for a in anchors:
            if not a.strip():
                continue
            j = self._text.find(a)
            while j >= 0 and len(starts) < 200:
                for off in (q.find(a),):
                    starts.add(max(0, j - off))
                j = self._text.find(a, j + 1)
        for s in starts:
            window = self._text[s : s + L]
            r = SequenceMatcher(None, q, window, autojunk=False).ratio()
            if r > best[0]:
                best = (r, s)
        if best[0] >= min_score:
            a, b = self._line(best[1]), self._line(best[1] + L - 1)
            return Match(True, a, b, self._excerpt(a, b), best[0])
        return Match(False, None, None, "", best[0])

    def _excerpt(self, a: int, b: int) -> str:
        txt = " ".join(ln.strip() for ln in self.doc.lines[a - 1 : b])
        txt = re.sub(r"\*\*|`|^\s*[*\-]\s+|^\|\s*|\s*\|$", "", txt)
        return re.sub(r"\s*\|\s*", " | ", txt).strip()
