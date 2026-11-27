"""Запуск: python -m reqcheck <файл требований> <файл отчёта> [опции]"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from . import __version__


def agent_version() -> str:
    root = Path(__file__).resolve().parent.parent
    try:
        v = subprocess.run(["git", "describe", "--tags", "--always"], cwd=root,
                           capture_output=True, text=True, timeout=5).stdout.strip()
        # «-dirty» только если изменён код агента (не отчёты и не документы)
        dirty = subprocess.run(["git", "status", "--porcelain", "--", "reqcheck", "requirements.txt"], cwd=root,
                               capture_output=True, text=True, timeout=5).stdout.strip()
        if v and dirty:
            v += "-dirty"
        if v:
            return f"{__version__} ({v})"
    except Exception:
        pass
    return __version__


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="reqcheck", description="ИИ-агент статической проверки требований (ISO 29148 / IEEE 830)")
    ap.add_argument("input", help="документ требований: .pdf, .docx, .md, .txt, .html")
    ap.add_argument("output", help="файл отчёта (.md); рядом пишется .json с полными данными")
    ap.add_argument("--provider", choices=["gemini", "openai", "anthropic", "ollama"], help="провайдер LLM (по умолчанию — по найденному ключу)")
    ap.add_argument("--model", help="модель (по умолчанию из .env или gemini-3.5-flash)")
    ap.add_argument("--batch-size", type=int, default=6, help="требований на один запрос проверки (по умолчанию 6)")
    ap.add_argument("--no-checker", action="store_true", help="отключить перепроверку maker–checker (экономия запросов)")
    ap.add_argument("--no-cache", action="store_true", help="не использовать кэш ответов модели")
    ap.add_argument("--temperature", type=float, default=0.1)
    args = ap.parse_args(argv)

    try:
        from dotenv import load_dotenv
        load_dotenv(Path.cwd() / ".env")
        load_dotenv(Path(__file__).resolve().parent.parent / ".env")
    except ImportError:
        pass

    from .llm import LLM
    from .loader import load
    from .pipeline import Pipeline, to_json
    from .report import render

    doc = load(args.input)
    llm = LLM(provider=args.provider, model=args.model, temperature=args.temperature,
              cache_dir=None if args.no_cache else ".cache")
    print(f"reqcheck {agent_version()} · модель {llm.provider}/{llm.model}", file=sys.stderr)

    res = Pipeline(llm, batch_size=args.batch_size, challenge=not args.no_checker,
                   agent_version=agent_version()).run(doc)

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render(res), encoding="utf-8")
    out.with_suffix(".json").write_text(to_json(res), encoding="utf-8")
    sev = {s: sum(1 for f in res.findings if f.severity == s) for s in ("critical", "major", "minor")}
    print(f"\nГотово: {len(res.requirements)} требований, {len(res.findings)} нарушений "
          f"(критичных {sev['critical']}, существенных {sev['major']}, незначительных {sev['minor']}).", file=sys.stderr)
    print(f"Отчёт: {out}\nДанные: {out.with_suffix('.json')}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
