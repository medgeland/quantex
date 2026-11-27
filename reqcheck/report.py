"""Отчёт о проверке в Markdown (рус.)."""
from __future__ import annotations

from collections import Counter

from .criteria import INDIVIDUAL, SET, SEVERITY
from .pipeline import Finding, Result

ICON = {"ok": "✅", "violation": "❌", "na": "—"}
SEV_ICON = {"critical": "🔴", "major": "🟠", "minor": "🟡"}
OPINION = {
    "positive": "ПОЛОЖИТЕЛЬНОЕ — существенных дефектов не выявлено",
    "qualified": "С ОГОВОРКАМИ — начинать после исправления перечисленных дефектов",
    "adverse": "ОТРИЦАТЕЛЬНОЕ — документ не готов к разработке и тестированию",
}
SHORT = {"necessary": "Необх.", "appropriate": "Умест.", "unambiguous": "Однозн.", "complete": "Полн.", "singular": "Един.",
         "feasible": "Осущ.", "verifiable": "Пров.", "correct": "Корр.", "conforming": "Соотв."}
TYPES = {"functional": "ФТ", "nonfunctional": "НФТ", "data": "Данные", "integration": "Интеграция",
         "ui": "UI", "api": "API", "acceptance": "Приёмка", "business": "Бизнес", "architecture": "Архитектура"}


def _n(x: int) -> str:
    return f"{x:,}".replace(",", " ")


def _esc(s: str) -> str:
    return (s or "").replace("|", "\\|").replace("\n", " ").strip()


def _crit_name(f: Finding) -> str:
    src = INDIVIDUAL if f.scope == "req" else SET
    return src.get(f.criterion, (f.criterion, ""))[0]


def _crit_ref(f: Finding) -> str:
    src = INDIVIDUAL if f.scope == "req" else SET
    return src.get(f.criterion, ("", ""))[1]


def _finding_block(f: Finding) -> list[str]:
    conf = f" · уверенность {f.confidence:.0%}" if f.confidence is not None else ""
    out = [
        f"**{SEV_ICON[f.severity]} {f.fid} · {_esc(f.title)}**  ",
        f"Критерий: *{_crit_name(f)}* ({_crit_ref(f)}) · риск {f.impact}×{f.likelihood} = **{f.risk}** "
        f"({SEVERITY[f.severity]}){conf}",
        "",
    ]
    for q in f.quotes:
        loc = f"стр. {q.line}" + (f"–{q.line_end}" if q.line_end and q.line_end != q.line else "") if q.line else "место не найдено"
        out.append(f"> [{loc}] «{q.text}»")
    out += ["", f"- **Проблема:** {f.problem}"]
    if f.example:
        out.append(f"- **Где проявится:** {f.example}")
    if f.recommendation:
        out.append(f"- **Рекомендация:** {f.recommendation}")
    if f.scope == "set" and f.related:
        out.append(f"- **Затронутые требования:** {', '.join(f.related)}")
    if f.merged:
        out.append(f"- **Объединено с дублями ({len(f.merged)}):** " + "; ".join(_esc(t) for t in f.merged))
    out.append("")
    return out


def render(res: Result) -> str:
    d, st = res.doc, res.llm.stats
    fs = res.findings
    by_req: dict[str, list[Finding]] = {}
    for f in fs:
        if f.scope == "req":
            for rid in f.related[:1]:
                by_req.setdefault(rid, []).append(f)
    sev = Counter(f.severity for f in fs)
    op = res.opinion or {}
    L: list[str] = []
    a = L.append

    a(f"# Отчёт о проверке требований: «{d.title}»\n")
    verdict = OPINION.get(op.get("opinion", ""), op.get("opinion", ""))
    a(f"> **Заключение: {verdict}.**  ")
    a(f"> Требований: **{len(res.requirements)}** · нарушений: **{len(fs)}** "
      f"(🔴 {sev['critical']} критичных · 🟠 {sev['major']} существенных · 🟡 {sev['minor']} незначительных) · "
      f"готов к разработке: **{'да' if op.get('ready_for_development') else 'нет'}** · "
      f"к тестированию: **{'да' if op.get('ready_for_testing') else 'нет'}**\n")

    # ------------------------------------------------------------ 1. паспорт
    a("## 1. Паспорт прогона\n")
    a("| Поле | Значение |\n| :--- | :--- |")
    rows = [
        ("Документ", d.title),
        ("Файл", f"`{d.path.name}` ({d.fmt.upper()}, {len(d.lines)} строк)"),
        ("SHA-256 входного файла", f"`{d.sha256[:16]}…`"),
        ("Дата и время прогона", res.started.strftime("%d.%m.%Y %H:%M (UTC+5)")),
        ("Длительность", f"{(res.finished - res.started).total_seconds():.0f} с" if res.finished else "—"),
        ("Модель", f"{res.llm.provider} / `{res.llm.primary}` (temperature {res.llm.temperature})"
                   + (" · фактически ответили: " + ", ".join(f"`{m}` ×{n}" for m, n in st.models_used.items())
                      if set(st.models_used) - {res.llm.primary} else "")),
        *([("Источник ответов", f"{st.cached} из {st.calls + st.cached} ответов модели взяты из кэша `.cache/` — "
            "сохранённых ответов предыдущего полного прогона того же документа той же версией промптов")] if st.cached else []),
        ("Версия агента", f"reqcheck `{res.agent_version}`"),
        ("Вызовов LLM", f"{st.calls} (+ {st.cached} из кэша), токенов: вход {_n(st.input_tokens)}, выход {_n(st.output_tokens)}"),
        ("Стандарты", "ISO/IEC/IEEE 29148:2018 п. 5.2.5, 5.2.6; IEEE Std 830-1998 п. 4.3"),
    ]
    for k, v in rows:
        a(f"| {k} | {_esc(v)} |")
    a("")
    a("**Методика.** Агент (1) прогоняет детерминированный линтер правил, (2) нарезает документ на "
      "требования, (3) проверяет каждое требование по 9 критериям ISO 29148 п. 5.2.5, (4) проверяет набор по "
      "критериям п. 5.2.6 и IEEE 830 п. 4.3.5–4.3.8 и строит матрицу покрытия критериями приёмки, "
      "(5) привязывает каждую цитату к строке документа и отбрасывает непривязанные, (6) отдаёт реестр "
      "независимому проверяющему (maker–checker) для отсева ложных срабатываний и объединяет дубли одного дефекта, (7) формирует заключение. "
      "Риск нарушения = влияние × вероятность (1–5 × 1–5): 🔴 ≥ 15, 🟠 8–14, 🟡 ≤ 7. "
      "«стр. N» — номер строки в исходном файле.\n")

    # ------------------------------------------------------------ 2. нарезка
    a("## 2. Как агент нарезал требования\n")
    a(f"Выделено **{len(res.requirements)}** требований. Где в документе не было номера, агент указал место "
      "(раздел/таблицу/параметр) и сохранил цитату.\n")
    a("| ID в отчёте | ID в документе | Тип | Стр. | Краткая формулировка | Цитата |\n| :--- | :--- | :--- | ---: | :--- | :--- |")
    for r in res.requirements:
        q = r.quote.text if len(r.quote.text) <= 120 else r.quote.text[:117] + "…"
        a(f"| {r.rid} | {_esc(r.doc_id)} | {TYPES.get(r.type, r.type)} | {r.line or '—'} | {_esc(r.summary)} | «{_esc(q)}» |")
    a("")

    # ------------------------------------------------------------ 3. каждое
    a("## 3. Проверка каждого требования\n")
    keys = list(INDIVIDUAL)
    xref_all: dict[str, list[str]] = {}
    for f in fs:
        if f.scope == "set":
            for rid in {m[0] for m in f.marks} | set(f.related):
                xref_all.setdefault(rid, []).append(f.fid)
    a("### 3.1. Матрица критериев\n")
    a("| ID | " + " | ".join(SHORT[k] for k in keys) + " | Нарушений |")
    a("| :--- |" + " :---: |" * len(keys) + " ---: |")
    for r in res.requirements:
        a(f"| {r.rid} | " + " | ".join(ICON.get(r.criteria.get(k, "ok"), "✅") for k in keys) + f" | {len(by_req.get(r.rid, [])) + len(set(xref_all.get(r.rid, [])))} |")
    a("\n*Столбцы: " + "; ".join(f"{SHORT[k]} — {INDIVIDUAL[k][0]}" for k in keys) + ". ✅ — нарушений нет, ❌ — есть нарушение, — неприменимо.*\n")

    a("### 3.2. Нарушения по требованиям\n")
    clean = []
    xref: dict[str, list[str]] = {}
    for f in fs:
        if f.scope == "set":
            for rid in {m[0] for m in f.marks} | set(f.related):
                xref.setdefault(rid, []).append(f.fid)
    for r in res.requirements:
        items = by_req.get(r.rid, [])
        refs = sorted(set(xref.get(r.rid, [])))
        if not items:
            (clean.append(r.rid) if not refs else None)
            if refs:
                a(f"#### {r.rid} · {_esc(r.doc_id)} — {_esc(r.summary)}\n")
                a(f"*{_esc(r.section)}, стр. {r.line or '—'}:* «{_esc(r.quote.text)}»\n")
                a(f"Нарушения этого требования описаны на уровне набора: {', '.join(refs)} (раздел 4).\n")
            continue
        a(f"#### {r.rid} · {_esc(r.doc_id)} — {_esc(r.summary)}\n")
        a(f"*{_esc(r.section)}, стр. {r.line or '—'}:* «{_esc(r.quote.text)}»\n")
        if refs:
            a(f"См. также нарушения уровня набора: {', '.join(refs)} (раздел 4).\n")
        for f in sorted(items, key=lambda x: -x.risk):
            L.extend(_finding_block(f))
    if clean:
        a(f"**Требования без подтверждённых нарушений:** {', '.join(clean)}.\n")

    # ------------------------------------------------------------ 4. набор
    a("## 4. Проверка всего набора требований\n")
    a("| Критерий | Источник | Статус | Нарушений |\n| :--- | :--- | :---: | ---: |")
    set_fs = [f for f in fs if f.scope == "set"]
    for k, (name, ref, _) in SET.items():
        n = sum(1 for f in set_fs if f.criterion == k)
        a(f"| {name} | {ref} | {ICON.get(res.set_criteria.get(k, 'ok'), '✅')} | {n} |")
    a("")
    for k, (name, ref, _) in SET.items():
        items = sorted([f for f in set_fs if f.criterion == k], key=lambda x: -x.risk)
        if not items:
            continue
        a(f"### 4.{list(SET).index(k) + 1}. {name}\n")
        for f in items:
            L.extend(_finding_block(f))

    # покрытие
    if res.coverage:
        acc = {r.rid for r in res.requirements if r.type == "acceptance"}
        target = [r for r in res.requirements if r.rid not in acc and r.type in ("functional", "nonfunctional", "data", "integration", "api", "ui")]
        covered = [r for r in target if res.coverage.get(r.rid)]
        a("### Матрица покрытия критериями приёмки\n")
        pct = (len(covered) / len(target) * 100) if target else 0
        a(f"Покрыто критериями приёмки: **{len(covered)} из {len(target)}** требований ({pct:.0f} %).\n")
        a("| Требование | ID в документе | Проверяется критерием |\n| :--- | :--- | :--- |")
        for r in target:
            c = res.coverage.get(r.rid) or []
            a(f"| {r.rid} | {_esc(r.doc_id)} | {', '.join(c) if c else '❌ не покрыто'} |")
        a("")

    # ------------------------------------------------------------ 5. сводка
    a("## 5. Сводка\n")
    a("| Показатель | Значение |\n| :--- | ---: |")
    a(f"| Требований выделено | {len(res.requirements)} |")
    a(f"| Требований с нарушениями | {len(set(by_req) | set(xref_all))} |")
    a(f"| Нарушений всего (подтверждённых) | {len(fs)} |")
    a(f"| — по отдельным требованиям / по набору | {len(fs) - len(set_fs)} / {len(set_fs)} |")
    for s in ("critical", "major", "minor"):
        a(f"| — {SEV_ICON[s]} {SEVERITY[s].lower()} | {sev[s]} |")
    a(f"| Отклонено проверяющим (maker–checker) | {len(res.rejected)} |")
    a(f"| Отсеяно: цитата не найдена в документе | {len(res.ungrounded)} |")
    a(f"| Срабатываний линтера правил | {len(res.lint_hits)} |")
    a("")

    by_crit = Counter(_crit_name(f) for f in fs)
    a("**Нарушения по критериям:** " + ", ".join(f"{k} — {v}" for k, v in by_crit.most_common()) + ".\n")

    # тепловая карта риска
    a("**Тепловая карта риска** (строки — влияние, столбцы — вероятность, в ячейке — число нарушений):\n")
    grid = Counter((f.impact, f.likelihood) for f in fs)
    a("| Влияние \\ Вероятность | 1 | 2 | 3 | 4 | 5 |\n| :---: | :---: | :---: | :---: | :---: | :---: |")
    for imp in range(5, 0, -1):
        cells = []
        for lik in range(1, 6):
            n = grid.get((imp, lik), 0)
            icon = SEV_ICON["critical"] if imp * lik >= 15 else SEV_ICON["major"] if imp * lik >= 8 else SEV_ICON["minor"]
            cells.append(f"{icon} {n}" if n else "·")
        a(f"| **{imp}** | " + " | ".join(cells) + " |")
    a("")

    crit = [f for f in fs if f.severity == "critical"]
    a("### Критичные дефекты\n")
    if crit:
        a("| ID | Критерий | Дефект | Место | Требования |\n| :--- | :--- | :--- | :--- | :--- |")
        for f in crit:
            a(f"| {f.fid} | {_crit_name(f)} | {_esc(f.title)} | {f.where()} | {', '.join(f.related) or 'набор'} |")
    else:
        a("Критичных дефектов не выявлено.")
    a("")
    for label, crits in (("Непроверяемые формулировки", {"verifiable"}),
                         ("Противоречивые формулировки", {"consistent", "correct"}),
                         ("Неполные формулировки", {"complete"})):
        items = [f for f in fs if f.criterion in crits and f.severity in ("critical", "major")]
        if items:
            a(f"- **{label}:** " + "; ".join(f"{f.fid} ({f.where()}) — {_esc(f.title)}" for f in items) + ".")
    a("")

    # ------------------------------------------------------------ 6. итог
    a("## 6. Итог\n")
    a(f"**Заключение: {verdict}.**\n")
    a(f"- Можно ли начинать разработку: **{'да' if op.get('ready_for_development') else 'нет'}**")
    a(f"- Можно ли начинать тестирование: **{'да' if op.get('ready_for_testing') else 'нет'}**\n")
    if op.get("rationale"):
        a(op["rationale"] + "\n")
    if op.get("top_fixes"):
        a("**Что исправить в первую очередь:**\n")
        for t in sorted(op["top_fixes"], key=lambda x: x.get("order", 99)):
            fids = ", ".join(t.get("fids") or [])
            a(f"{t.get('order', '•')}. {t.get('action', '')}" + (f" *({fids})*" if fids else "")
              + (f" — {t['why_first']}" if t.get("why_first") else ""))
        a("")
    if op.get("strengths"):
        a("**Сильные стороны документа:** " + "; ".join(op["strengths"]) + "\n")

    # ------------------------------------------------------------ приложения
    a("## Приложение А. Срабатывания линтера правил (без LLM)\n")
    if res.lint_hits:
        a("Детерминированные правила — воспроизводимы на 100 % и не зависят от модели.\n")
        a("| Стр. | Правило | Фрагмент | Пояснение |\n| ---: | :--- | :--- | :--- |")
        for h in res.lint_hits:
            a(f"| {h.line} | {h.rule} | «{_esc(h.excerpt)}» | {h.note} |")
    else:
        a("Срабатываний нет.")
    a("")
    if res.rejected:
        a("## Приложение Б. Находки, отклонённые проверяющим (maker–checker)\n")
        a("Показаны для прозрачности; в сводку и итог не входят.\n")
        a("| Находка | Место | Причина отклонения |\n| :--- | :--- | :--- |")
        for f in res.rejected:
            a(f"| {_esc(f.title)} | {f.where()} | {_esc(f.checker_reason) or 'низкая уверенность'} |")
        a("")
    if res.ungrounded:
        a("## Приложение В. Находки без подтверждённой цитаты\n")
        a("Цитата модели не найдена в документе — находки исключены как возможные галлюцинации.\n")
        for f in res.ungrounded:
            a(f"- {_esc(f.title)} — «{_esc(' / '.join(q.text for q in f.quotes))[:160]}»")
        a("")
    a("---\n*Отчёт сформирован автоматически агентом reqcheck. Полные данные прогона — в JSON рядом с отчётом.*\n")
    return "\n".join(L)
