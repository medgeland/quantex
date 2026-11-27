"""Чтение документа требований: PDF, DOCX, Markdown, TXT, HTML.

Результат — нормализованный текст и список строк. Номера строк используются
в отчёте как «конкретное место» для каждого нарушения.
"""
from __future__ import annotations

import hashlib
import html
import re
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Section:
    title: str
    level: int
    start_line: int  # 1-based
    end_line: int = 0


@dataclass
class Document:
    path: Path
    title: str
    text: str
    lines: list[str]
    sha256: str
    fmt: str
    sections: list[Section] = field(default_factory=list)

    def numbered(self) -> str:
        """Текст с номерами строк — так модель может ссылаться на места."""
        width = len(str(len(self.lines)))
        return "\n".join(f"{i:>{width}}| {line}" for i, line in enumerate(self.lines, 1))

    def section_at(self, line_no: int) -> str:
        """Путь раздела (H1 › H2 › H3), в котором находится строка."""
        stack: list[Section] = []
        for s in self.sections:
            if s.start_line > line_no:
                break
            while stack and stack[-1].level >= s.level:
                stack.pop()
            stack.append(s)
        return " › ".join(s.title for s in stack[1:] or stack) if stack else ""


def _read_pdf(path: Path) -> str:
    try:
        from pypdf import PdfReader
    except ImportError as e:  # pragma: no cover
        raise SystemExit("Для PDF установите зависимости: pip install -r requirements.txt") from e
    reader = PdfReader(str(path))
    pages = []
    for i, page in enumerate(reader.pages, 1):
        txt = page.extract_text() or ""
        pages.append(f"<!-- страница {i} -->\n{txt}")
    text = "\n".join(pages)
    if len(text.strip()) < 50:
        raise SystemExit(f"PDF {path} не содержит извлекаемого текста (скан?). Нужен OCR.")
    return text


def _read_docx(path: Path) -> str:
    try:
        import docx  # python-docx
    except ImportError as e:  # pragma: no cover
        raise SystemExit("Для DOCX установите зависимости: pip install -r requirements.txt") from e
    d = docx.Document(str(path))
    out: list[str] = []
    body = d.element.body
    for child in body.iterchildren():
        tag = child.tag.split("}")[-1]
        if tag == "p":
            p = docx.text.paragraph.Paragraph(child, d)
            style = (p.style.name or "").lower() if p.style is not None else ""
            m = re.search(r"heading\s*(\d)|заголовок\s*(\d)", style)
            t = p.text.strip()
            if not t:
                out.append("")
            elif m:
                out.append("#" * int(m.group(1) or m.group(2)) + " " + t)
            elif "list" in style:
                out.append("* " + t)
            else:
                out.append(t)
        elif tag == "tbl":
            t = docx.table.Table(child, d)
            for r_i, row in enumerate(t.rows):
                cells = [c.text.strip().replace("\n", " ") for c in row.cells]
                out.append("| " + " | ".join(cells) + " |")
                if r_i == 0:
                    out.append("|" + " --- |" * len(cells))
            out.append("")
    return "\n".join(out)


def _read_html(path: Path) -> str:
    raw = path.read_text(encoding="utf-8", errors="replace")
    raw = re.sub(r"(?is)<(script|style).*?</\1>", "", raw)
    raw = re.sub(r"(?i)<h([1-6])[^>]*>", lambda m: "\n" + "#" * int(m.group(1)) + " ", raw)
    raw = re.sub(r"(?i)<br\s*/?>|</p>|</li>|</tr>|</h[1-6]>", "\n", raw)
    raw = re.sub(r"(?i)</t[dh]>", " | ", raw)
    raw = re.sub(r"<[^>]+>", "", raw)
    return html.unescape(raw)


def _detect_sections(lines: list[str], fmt: str) -> list[Section]:
    sections: list[Section] = []
    for i, line in enumerate(lines, 1):
        m = re.match(r"^(#{1,6})\s+(.*\S)", line)
        if m:
            sections.append(Section(m.group(2).strip("* "), len(m.group(1)), i))
            continue
        # PDF/TXT: эвристика — нумерованные заголовки «1.2 Название» или «Часть A.»
        if fmt in ("pdf", "txt"):
            m = re.match(r"^((?:\d+\.)+\d*|Часть\s+[A-ZА-Я]\.?|Раздел\s+\d+)\s+(\S.{2,80})$", line.strip())
            if m and not line.strip().endswith((".", ";", ",")):
                level = m.group(1).count(".") + 1 if m.group(1)[0].isdigit() else 2
                sections.append(Section(line.strip(), level, i))
    for idx, s in enumerate(sections):
        s.end_line = sections[idx + 1].start_line - 1 if idx + 1 < len(sections) else len(lines)
    return sections


def load(path: str | Path) -> Document:
    p = Path(path)
    if not p.exists():
        raise SystemExit(f"Файл не найден: {p}")
    ext = p.suffix.lower().lstrip(".")
    if ext == "pdf":
        text, fmt = _read_pdf(p), "pdf"
    elif ext == "docx":
        text, fmt = _read_docx(p), "docx"
    elif ext in ("html", "htm"):
        text, fmt = _read_html(p), "html"
    elif ext in ("md", "markdown"):
        text, fmt = p.read_text(encoding="utf-8", errors="replace"), "md"
    else:
        text, fmt = p.read_text(encoding="utf-8", errors="replace"), "txt"

    text = text.replace("\r\n", "\n").replace(" ", " ").replace(" ", " ")
    lines = [ln.rstrip() for ln in text.split("\n")]
    sections = _detect_sections(lines, fmt)
    title = next((s.title for s in sections if s.level == 1), None) or next(
        (ln.strip() for ln in lines if ln.strip()), p.stem
    )
    return Document(
        path=p,
        title=title,
        text="\n".join(lines),
        lines=lines,
        sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
        fmt=fmt,
        sections=sections,
    )
