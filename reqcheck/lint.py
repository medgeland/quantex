"""Детерминированный линтер (правила без LLM).

Ловит то, что не требует «понимания»: размытые слова, заглушки, незаполненные
поля и чек-листы, пустые разделы. Работает как независимая «вторая линия»
проверки: его находки не зависят от модели и воспроизводимы на 100 %.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from .loader import Document

# Размытые / непроверяемые формулировки (рус.), см. IEEE 830 п. 4.3.2 и 29148 п. 5.2.7
VAGUE = {
    r"\bбыстр\w*": "«быстро» без числовой меры",
    r"\bудобн\w*": "«удобно» — субъективная оценка",
    r"\bинтуитивн\w*": "«интуитивно» — субъективная оценка",
    r"\bпростой|\bпросто\b": "«просто» — субъективная оценка",
    r"\bэффективн\w*": "«эффективно» без меры",
    r"\bоптимальн\w*": "«оптимально» без критерия",
    r"\bнадёжн\w*|\bнадежн\w*": "«надёжно» без метрики",
    r"\bпри необходимости\b": "«при необходимости» — условие не определено",
    r"\bпо возможности\b": "«по возможности» — необязательность",
    r"\bи т\.\s?д\.|\bи т\.\s?п\.|\bи др\.": "открытый перечень («и т.д.»)",
    r"\bсвоевременн\w*": "«своевременно» без срока",
    r"\bмгновенн\w*": "«мгновенно» без числовой меры",
    r"\bв момент\b": "«в момент» — нет допустимой задержки",
    r"\bнекотор\w*": "«некоторые» — неопределённое множество",
    r"\bрегулярн\w*": "«регулярно» без периода",
    r"\bдолжен поддерживать\b": "«поддерживать» без определения поведения",
    r"\bпри ошибке\b": "«при ошибке» — виды ошибок не перечислены",
    r"\bи далее\b": "«и далее» — открытый перечень",
    r"\bTBD\b|\bTBA\b|\bуточнить\b|\bуточняется\b": "заглушка TBD",
}

PLACEHOLDER_PATTERNS = [
    (re.compile(r"Да\s*/\s*Нет"), "неотмеченный пункт чек-листа «Да / Нет»"),
    (re.compile(r"заполня\w+\s+\w+", re.I), "раздел оставлен «на заполнение»"),
    (re.compile(r"не заполнен", re.I), "поле явно не заполнено"),
    (re.compile(r":\s*—\s*\.?\s*$|\|\s*—\s*\|"), "значение «—» (пусто)"),
]


@dataclass
class LintHit:
    rule: str
    line: int
    excerpt: str
    note: str


def run(doc: Document) -> list[LintHit]:
    hits: list[LintHit] = []
    in_code = False
    for i, line in enumerate(doc.lines, 1):
        if line.strip().startswith("```"):
            in_code = not in_code
            continue
        if in_code or not line.strip():
            continue
        for pat, note in VAGUE.items():
            m = re.search(pat, line, re.I)
            if m:
                hits.append(LintHit("Размытая формулировка", i, _cut(line, m.start()), note))
        for pat, note in PLACEHOLDER_PATTERNS:
            if pat.search(line):
                hits.append(LintHit("Незаполненное поле", i, _cut(line, 0), note))
                break

    # Пустые разделы: заголовок, за которым до следующего заголовка нет текста
    for s in doc.sections:
        body = [ln for ln in doc.lines[s.start_line : s.end_line] if ln.strip() and not ln.startswith("#")]
        children = [c for c in doc.sections if c.start_line > s.start_line and c.start_line <= s.end_line]
        if not body and not children:
            hits.append(LintHit("Пустой раздел", s.start_line, doc.lines[s.start_line - 1].strip(), "раздел без содержимого"))

    # Пустые строки таблиц (например, блок согласующих)
    for i, line in enumerate(doc.lines, 1):
        if re.fullmatch(r"\|(\s*\|)+\s*", line.strip()):
            hits.append(LintHit("Незаполненное поле", i, line.strip(), "пустая строка таблицы"))

    # Дедупликация: одна запись на (правило, строка, заметка)
    seen, out = set(), []
    for h in hits:
        k = (h.rule, h.line, h.note)
        if k not in seen:
            seen.add(k)
            out.append(h)
    return out


def _cut(line: str, pos: int, width: int = 110) -> str:
    s = line.strip()
    if len(s) <= width:
        return s
    start = max(0, pos - width // 2)
    return ("…" if start else "") + s[start : start + width] + "…"
