"""Конвейер проверки:

  1. чтение документа        (loader)
  2. линтер правил           (lint)            — без LLM
  3. нарезка требований      (LLM: EXTRACT)
  4. проверка каждого        (LLM: CHECK_REQS, пакетами)
  5. проверка набора         (LLM: CHECK_SET)  + матрица покрытия
  6. привязка цитат          (grounding)       — отсев галлюцинаций
  7. maker–checker           (LLM: CHALLENGE)  — независимая перепроверка
  8. заключение              (LLM: OPINION)
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone, timedelta

from . import lint, prompts
from .criteria import INDIVIDUAL, SET, risk_score, severity_from_risk
from .grounding import Grounder
from .llm import LLM
from .loader import Document


@dataclass
class Quote:
    text: str
    line: int | None = None
    line_end: int | None = None
    found: bool = False


@dataclass
class Requirement:
    rid: str
    doc_id: str
    section: str
    line: int | None
    type: str
    summary: str
    quote: Quote
    atoms: list[str] = field(default_factory=list)
    criteria: dict[str, str] = field(default_factory=dict)


@dataclass
class Finding:
    fid: str
    scope: str  # "req" | "set"
    criterion: str
    title: str
    quotes: list[Quote]
    problem: str
    example: str
    recommendation: str
    impact: int
    likelihood: int
    related: list[str] = field(default_factory=list)
    risk: int = 0
    severity: str = "minor"
    confidence: float | None = None
    decision: str = "unchecked"
    checker_reason: str = ""
    merged: list[str] = field(default_factory=list)       # заголовки поглощённых дублей
    marks: list[list[str]] = field(default_factory=list)  # [rid, criterion] для матрицы критериев

    def where(self) -> str:
        lines = sorted({q.line for q in self.quotes if q.line})
        return ", ".join(f"стр. {n}" for n in lines) or "—"


@dataclass
class Result:
    doc: Document
    started: datetime
    finished: datetime | None
    requirements: list[Requirement]
    findings: list[Finding]          # подтверждённые
    rejected: list[Finding]          # отклонённые maker–checker
    ungrounded: list[Finding]        # цитата не найдена в документе
    set_criteria: dict[str, str]
    coverage: dict[str, list[str]]
    lint_hits: list[lint.LintHit]
    opinion: dict
    llm: LLM
    agent_version: str


def _p(msg: str) -> None:
    import sys
    print(msg, file=sys.stderr)


def _chunks(doc: Document, max_chars: int = 60000) -> list[str]:
    """Для больших документов — нарезка по разделам с сохранением номеров строк."""
    numbered = doc.numbered().split("\n")
    if len(doc.text) <= max_chars:
        return ["\n".join(numbered)]
    out, cur, size = [], [], 0
    heads = {s.start_line for s in doc.sections if s.level <= 3}
    for i, ln in enumerate(numbered, 1):
        if i in heads and size > max_chars * 0.6:
            out.append("\n".join(cur))
            cur, size = [], 0
        cur.append(ln)
        size += len(ln)
    if cur:
        out.append("\n".join(cur))
    return out


def _int(v, default=3) -> int:
    try:
        return max(1, min(5, int(v)))
    except (TypeError, ValueError):
        return default


class Pipeline:
    def __init__(self, llm: LLM, batch_size: int = 6, challenge: bool = True, agent_version: str = ""):
        self.llm = llm
        self.batch_size = batch_size
        self.challenge = challenge
        self.agent_version = agent_version

    # ------------------------------------------------------------------ run
    def run(self, doc: Document) -> Result:
        started = datetime.now(timezone(timedelta(hours=5)))
        g = Grounder(doc)
        numbered = doc.numbered()

        _p(f"[1/7] Документ: {doc.path} ({doc.fmt}, {len(doc.lines)} строк, {len(doc.sections)} разделов)")
        hits = lint.run(doc)
        _p(f"[2/7] Линтер правил: {len(hits)} срабатываний")

        _p("[3/7] Нарезка требований")
        reqs = self._extract(doc, g)
        _p(f"      выделено требований: {len(reqs)}")

        _p("[4/7] Проверка каждого требования")
        raw_findings: list[Finding] = []
        req_map = {r.rid: r for r in reqs}
        for i in range(0, len(reqs), self.batch_size):
            batch = reqs[i : i + self.batch_size]
            listing = "\n".join(
                f"- {r.rid} | {r.doc_id} | стр. {r.line or '?'} | {r.summary}\n  цитата: «{r.quote.text}»"
                + (f"\n  составные утверждения: {'; '.join(r.atoms)}" if len(r.atoms) > 1 else "")
                for r in batch
            )
            data = self.llm.json(
                prompts.ROLE,
                prompts.CHECK_REQS.format(criteria=prompts.fmt_criteria(), reqs=listing, doc=numbered),
                tag=f"проверка {batch[0].rid}–{batch[-1].rid}",
            )
            for res in (data.get("results") or []) if isinstance(data, dict) else []:
                rid = str(res.get("rid", "")).strip()
                if rid not in req_map:
                    continue
                req_map[rid].criteria = {k: str(v).lower() for k, v in (res.get("criteria") or {}).items() if k in INDIVIDUAL}
                for f in res.get("findings") or []:
                    raw_findings.append(self._mk_finding(f, "req", [rid], [f.get("quote", "")]))

        _p("[5/7] Проверка набора требований")
        listing = "\n".join(f"{r.rid} | {r.doc_id} | стр. {r.line or '?'} | {r.summary}" for r in reqs)
        data = self.llm.json(
            prompts.ROLE,
            prompts.CHECK_SET.format(criteria=prompts.fmt_criteria(), reqs=listing, doc=numbered),
            tag="проверка набора",
        )
        data = data if isinstance(data, dict) else {}
        set_criteria = {k: str(v).lower() for k, v in (data.get("criteria") or {}).items() if k in SET}
        coverage = {k: list(v or []) for k, v in (data.get("coverage") or {}).items() if k in req_map}
        for f in data.get("findings") or []:
            raw_findings.append(self._mk_finding(f, "set", [x for x in f.get("related", []) if x in req_map], f.get("quotes") or []))

        # ---- привязка цитат
        grounded, ungrounded = [], []
        for f in raw_findings:
            for q in f.quotes:
                m = g.locate(q.text)
                q.found, q.line, q.line_end = m.found, m.line, m.line_end
                if m.found:
                    q.text = m.exact if len(m.exact) < 400 else q.text
            f.quotes = [q for q in f.quotes if q.found] or f.quotes
            (grounded if any(q.found for q in f.quotes) else ungrounded).append(f)
        grounded = self._dedupe(grounded)
        for n, f in enumerate(sorted(grounded, key=lambda x: (x.scope != "set", -x.risk)), 1):
            f.fid = f"F-{n:03d}"
        grounded.sort(key=lambda x: int(x.fid[2:]))
        _p(f"[6/7] Привязка цитат: {len(grounded)} находок привязано, {len(ungrounded)} отсеяно")

        # ---- maker–checker
        rejected: list[Finding] = []
        if self.challenge and grounded:
            _p("[6/7] Независимая перепроверка (maker–checker)")
            grounded, rejected = self._challenge(grounded, numbered)
            _p(f"      подтверждено {len(grounded)}, отклонено {len(rejected)}")

        # ---- объединение дублей
        for f in grounded:
            if f.scope == "req":
                f.marks = [[rid, f.criterion] for rid in f.related]
        if len(grounded) > 1:
            n0 = len(grounded)
            grounded = self._consolidate(grounded)
            _p(f"      объединение дублей: {n0} → {len(grounded)}")

        # ---- статусы критериев из подтверждённых находок
        for r in reqs:
            for k in INDIVIDUAL:
                had = r.criteria.get(k, "ok")
                r.criteria[k] = "na" if had == "na" else "ok"
        for f in grounded:
            for rid, crit in f.marks:
                if rid in req_map and crit in INDIVIDUAL:
                    req_map[rid].criteria[crit] = "violation"
        for k in SET:
            set_criteria[k] = "violation" if any(f.scope == "set" and f.criterion == k for f in grounded) else "ok"

        _p("[7/7] Заключение")
        opinion = self._opinion(doc, reqs, grounded)

        return Result(doc, started, datetime.now(timezone(timedelta(hours=5))), reqs, grounded, rejected,
                      ungrounded, set_criteria, coverage, hits, opinion, self.llm, self.agent_version)

    # -------------------------------------------------------------- helpers
    def _extract(self, doc: Document, g: Grounder) -> list[Requirement]:
        items: list[dict] = []
        chunks = _chunks(doc)
        for i, ch in enumerate(chunks, 1):
            data = self.llm.json(prompts.ROLE, prompts.EXTRACT.format(doc=ch),
                                 tag=f"нарезка {i}/{len(chunks)}" if len(chunks) > 1 else "нарезка")
            items += (data.get("requirements") if isinstance(data, dict) else data) or []
        reqs: list[Requirement] = []
        for it in items:
            q = Quote(str(it.get("quote", "")).strip())
            m = g.locate(q.text)
            q.found, q.line, q.line_end = m.found, m.line, m.line_end
            if m.found:
                q.text = m.exact if len(m.exact) <= 300 else q.text
            line = q.line or (int(it["line"]) if str(it.get("line", "")).isdigit() else None)
            reqs.append(Requirement(
                rid="", doc_id=str(it.get("doc_id") or "—").strip(),
                section=doc.section_at(line) if line else str(it.get("section", "")),
                line=line, type=str(it.get("type", "functional")),
                summary=str(it.get("summary", "")).strip(), quote=q,
                atoms=[str(a) for a in it.get("atoms") or []],
            ))
        reqs.sort(key=lambda r: (r.line or 10**9))
        for n, r in enumerate(reqs, 1):
            r.rid = f"R-{n:02d}"
        return reqs

    def _mk_finding(self, f: dict, scope: str, related: list[str], quotes: list) -> Finding:
        crit = str(f.get("criterion", "")).strip().lower()
        if scope == "req" and crit not in INDIVIDUAL:
            crit = "complete" if crit not in SET else crit
        if scope == "set" and crit not in SET:
            crit = "consistent" if crit not in INDIVIDUAL else crit
        imp, lik = _int(f.get("impact")), _int(f.get("likelihood"))
        risk = risk_score(imp, lik)
        return Finding(
            fid="", scope=scope, criterion=crit, title=str(f.get("title", "")).strip(),
            quotes=[Quote(str(q)) for q in quotes if str(q).strip()],
            problem=str(f.get("problem", "")).strip(), example=str(f.get("example", "")).strip(),
            recommendation=str(f.get("recommendation", "")).strip(),
            impact=imp, likelihood=lik, related=related, risk=risk, severity=severity_from_risk(risk),
        )

    @staticmethod
    def _dedupe(fs: list[Finding]) -> list[Finding]:
        """Сливает дубли: тот же критерий, те же строки, похожий заголовок."""
        from difflib import SequenceMatcher
        out: list[Finding] = []
        for f in sorted(fs, key=lambda x: -x.risk):
            lines = {q.line for q in f.quotes if q.line}
            dup = None
            for o in out:
                olines = {q.line for q in o.quotes if q.line}
                same_place = bool(lines & olines)
                sim = SequenceMatcher(None, f.title.lower(), o.title.lower()).ratio()
                if same_place and (sim > 0.6 or (f.criterion == o.criterion and sim > 0.45)):
                    dup = o
                    break
            if dup:
                dup.related = sorted(set(dup.related) | set(f.related))
            else:
                out.append(f)
        return out

    def _challenge(self, fs: list[Finding], numbered: str) -> tuple[list[Finding], list[Finding]]:
        by_id = {f.fid: f for f in fs}
        for i in range(0, len(fs), 40):
            part = fs[i : i + 40]
            reg = "\n".join(
                f"{f.fid} | {('набор' if f.scope == 'set' else ','.join(f.related))} | {f.criterion} | риск {f.impact}×{f.likelihood} | {f.title}\n"
                f"   цитаты: " + " || ".join(f"[стр. {q.line}] «{q.text}»" for q in f.quotes) + f"\n   суть: {f.problem}"
                for f in part
            )
            data = self.llm.json(prompts.ROLE, prompts.CHALLENGE.format(findings=reg, doc=numbered),
                                 tag=f"maker–checker {part[0].fid}–{part[-1].fid}")
            for v in (data.get("verdicts") or []) if isinstance(data, dict) else []:
                f = by_id.get(str(v.get("fid", "")).strip())
                if not f:
                    continue
                f.decision = str(v.get("decision", "confirm")).lower()
                try:
                    f.confidence = float(v.get("confidence"))
                except (TypeError, ValueError):
                    f.confidence = None
                f.checker_reason = str(v.get("reason", "")).strip()
                if f.decision == "adjust":
                    crit = str(v.get("criterion") or "").lower()
                    if crit in (INDIVIDUAL if f.scope == "req" else SET):
                        f.criterion = crit
                    if v.get("impact"):
                        f.impact = _int(v.get("impact"), f.impact)
                    if v.get("likelihood"):
                        f.likelihood = _int(v.get("likelihood"), f.likelihood)
                    f.risk = risk_score(f.impact, f.likelihood)
                    f.severity = severity_from_risk(f.risk)
        kept = [f for f in fs if f.decision != "reject" and (f.confidence is None or f.confidence >= 0.5)]
        rejected = [f for f in fs if f not in kept]
        # перенумерация подтверждённых
        kept.sort(key=lambda x: (x.scope != "set", -x.risk))
        for n, f in enumerate(kept, 1):
            f.fid = f"F-{n:03d}"
        return kept, rejected

    def _consolidate(self, fs: list[Finding]) -> list[Finding]:
        by_id = {f.fid: f for f in fs}
        reg = "\n".join(
            f"{f.fid} | {'набор' if f.scope == 'set' else ','.join(f.related)} | {f.criterion} | {f.where()} | {f.title} | {f.problem[:220]}"
            for f in fs
        )
        try:
            data = self.llm.json(prompts.ROLE, prompts.CONSOLIDATE.format(findings=reg), tag="объединение дублей")
        except Exception as e:
            _p(f"  ! объединение дублей пропущено: {e}")
            return fs
        gone: set[str] = set()
        for g in (data.get("groups") or []) if isinstance(data, dict) else []:
            keep = by_id.get(str(g.get("keep", "")).strip())
            if not keep or keep.fid in gone:
                continue
            for d in g.get("duplicates") or []:
                dup = by_id.get(str(d).strip())
                if not dup or dup is keep or dup.fid in gone:
                    continue
                gone.add(dup.fid)
                keep.merged.append(dup.title)
                keep.marks += dup.marks
                keep.related = sorted(set(keep.related) | set(dup.related))
                have = {q.line for q in keep.quotes}
                for q in dup.quotes:
                    if q.line not in have and len(keep.quotes) < 5:
                        keep.quotes.append(q)
                        have.add(q.line)
                if dup.risk > keep.risk:
                    keep.impact, keep.likelihood, keep.risk, keep.severity = dup.impact, dup.likelihood, dup.risk, dup.severity
                if dup.scope == "set" and keep.scope == "req" and dup.criterion in SET:
                    keep.scope, keep.criterion = "set", dup.criterion
            if g.get("title") and keep.merged:
                keep.title = str(g["title"]).strip()
        kept = [f for f in fs if f.fid not in gone]
        for f in kept:
            f.quotes.sort(key=lambda q: q.line or 0)
        kept.sort(key=lambda x: (x.scope != "set", -x.risk))
        for n, f in enumerate(kept, 1):
            f.fid = f"F-{n:03d}"
        return kept

    def _opinion(self, doc: Document, reqs: list[Requirement], fs: list[Finding]) -> dict:
        reg = "\n".join(f"{f.fid} | {f.risk} ({f.severity}) | {f.criterion} | {f.title} | {f.where()}" for f in fs)
        try:
            data = self.llm.json(prompts.ROLE, prompts.OPINION.format(title=doc.title, n_reqs=len(reqs), findings=reg or "(нет)"),
                                 tag="заключение")
            if isinstance(data, dict) and data.get("opinion"):
                return data
        except Exception as e:  # заключение не должно ронять прогон
            _p(f"  ! заключение: {e}; формирую по правилам")
        crit = [f for f in fs if f.severity == "critical"]
        return {
            "opinion": "adverse" if crit else ("qualified" if fs else "positive"),
            "ready_for_development": not crit, "ready_for_testing": not crit,
            "rationale": f"Критичных находок: {len(crit)}, всего: {len(fs)}.",
            "top_fixes": [{"order": i, "fids": [f.fid], "action": f.recommendation, "why_first": f.title}
                          for i, f in enumerate(sorted(fs, key=lambda x: -x.risk)[:7], 1)],
            "strengths": [],
        }


def to_json(res: Result) -> str:
    def conv(o):
        if isinstance(o, datetime):
            return o.isoformat()
        raise TypeError
    payload = {
        "passport": {
            "document": res.doc.title, "path": str(res.doc.path), "sha256": res.doc.sha256,
            "started": res.started, "finished": res.finished, "provider": res.llm.provider,
            "model": res.llm.primary, "models_used": res.llm.stats.models_used, "agent_version": res.agent_version,
            "llm_calls": res.llm.stats.calls, "cached": res.llm.stats.cached,
        },
        "requirements": [asdict(r) for r in res.requirements],
        "findings": [asdict(f) for f in res.findings],
        "rejected_by_checker": [asdict(f) for f in res.rejected],
        "ungrounded": [asdict(f) for f in res.ungrounded],
        "set_criteria": res.set_criteria, "coverage": res.coverage,
        "lint": [asdict(h) for h in res.lint_hits], "opinion": res.opinion,
    }
    return json.dumps(payload, ensure_ascii=False, indent=2, default=conv)
