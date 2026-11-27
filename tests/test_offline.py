"""Офлайн-тесты: загрузка, привязка цитат, линтер и полный конвейер на фиктивной модели."""
from pathlib import Path

from reqcheck import lint
from reqcheck.grounding import Grounder
from reqcheck.llm import LLMStats, parse_json
from reqcheck.loader import load
from reqcheck.pipeline import Pipeline
from reqcheck.report import render

DOC = Path(__file__).resolve().parent.parent / "docs" / "requirements.md"


def test_loader_sections():
    d = load(DOC)
    assert d.title.startswith("Уведомление о расходах")
    assert any("Функциональные требования" in s.title for s in d.sections)
    ln = next(i for i, l in enumerate(d.lines, 1) if "**Ф-3.**" in l)
    assert "Функциональные требования" in d.section_at(ln)


def test_grounding_exact_and_fuzzy():
    d = load(DOC)
    g = Grounder(d)
    m = g.locate("На карту приходится максимум один такой push за календарный месяц")
    assert m.found and "Ф-3" in d.lines[m.line - 1]
    m2 = g.locate("на карту приходится максимум 1 такой push за календарный месяц")  # перефраз
    assert m2.found and m2.line == m.line
    assert not g.locate("Система должна поддерживать биометрию и Face ID").found


def test_lint_finds_placeholders():
    hits = lint.run(load(DOC))
    rules = {h.rule for h in hits}
    assert "Незаполненное поле" in rules
    assert any("в момент" in h.note for h in hits)


def test_parse_json_tolerant():
    assert parse_json('```json\n{"a": [1, 2,]}\n```') == {"a": [1, 2]}
    assert parse_json('Вот ответ: {"x": 1}') == {"x": 1}


class FakeLLM:
    provider, model, primary, temperature = "fake", "fake-1", "fake-1", 0.0

    def __init__(self):
        self.stats = LLMStats()

    def json(self, system, user, tag=""):
        self.stats.calls += 1
        if tag.startswith("нарезка"):
            return {"requirements": [
                {"doc_id": "Ф-2", "type": "functional", "summary": "Месяц по дате покупки в Алматы",
                 "quote": "Месяц определяется по дате совершения покупки в Алматы", "atoms": ["месяц", "возвраты"]},
                {"doc_id": "Ф-3", "type": "functional", "summary": "Один push в месяц",
                 "quote": "На карту приходится максимум один такой push за календарный месяц"},
                {"doc_id": "Критерий 2", "type": "acceptance", "summary": "Покупка 31.01, проведена 01.02",
                 "quote": "Покупка 31 января в 23:58 на 4 000 ₸"},
            ]}
        if tag.startswith("проверка R"):
            return {"results": [{"rid": "R-01", "criteria": {"correct": "violation"}, "findings": [
                {"criterion": "correct", "title": "Месяц покупки противоречит критерию 2",
                 "quote": "Февральский счётчик вырос на 4 000 ₸", "problem": "п", "recommendation": "р",
                 "impact": 5, "likelihood": 4},
                {"criterion": "complete", "title": "Выдуманная цитата", "quote": "Система поддерживает Apple Pay и NFC",
                 "problem": "п", "impact": 2, "likelihood": 2}]}]}
        if tag == "проверка набора":
            return {"criteria": {"consistent": "violation"}, "coverage": {"R-01": ["R-03"], "R-02": []},
                    "findings": [{"criterion": "consistent", "title": "Ф-4 против Ф-3",
                                  "quotes": ["следующее достижение вызывает push независимо от истории предыдущей настройки",
                                             "максимум один такой push за календарный месяц"],
                                  "related": ["R-02"], "problem": "п", "impact": 4, "likelihood": 4}]}
        if tag.startswith("maker"):
            return {"verdicts": [{"fid": "F-001", "decision": "confirm", "confidence": 0.95},
                                 {"fid": "F-002", "decision": "confirm", "confidence": 0.9}]}
        return {"opinion": "adverse", "ready_for_development": False, "ready_for_testing": False,
                "rationale": "есть противоречия", "top_fixes": [{"order": 1, "fids": ["F-001"], "action": "исправить"}]}


def test_pipeline_end_to_end(tmp_path):
    res = Pipeline(FakeLLM(), agent_version="test").run(load(DOC))
    assert len(res.requirements) == 3 and res.requirements[0].rid == "R-01"
    assert len(res.findings) == 2          # выдуманная цитата отсеяна
    assert len(res.ungrounded) == 1
    assert all(q.line for f in res.findings for q in f.quotes)
    md = render(res)
    for part in ("Паспорт прогона", "Как агент нарезал требования", "Проверка каждого требования",
                 "Проверка всего набора", "Сводка", "Итог", "ОТРИЦАТЕЛЬНОЕ"):
        assert part in md
