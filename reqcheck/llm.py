"""Клиент LLM: Gemini (по умолчанию), OpenAI-совместимые API (OpenAI, OpenRouter,
Groq, Ollama, vLLM) и Anthropic. Только HTTP через httpx — без тяжёлых SDK.

Особенности:
* ответ всегда JSON (режим JSON у провайдера + устойчивый разбор);
* повтор при 429/5xx с учётом retryDelay от Gemini;
* дисковый кэш ответов (.cache/) — повторный прогон того же документа бесплатен.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import httpx

DEFAULT_MODELS = {
    "gemini": "gemini-3.5-flash",
    "openai": "gpt-4o-mini",
    "anthropic": "claude-sonnet-4-5",
    "ollama": "qwen2.5:14b",
}


FALLBACKS = {"gemini": "gemini-3.7-flash,gemini-3.8-flash,gemini-flash-latest"}


class LLMError(RuntimeError):
    pass


@dataclass
class LLMStats:
    calls: int = 0
    cached: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    seconds: float = 0.0
    log: list[str] = field(default_factory=list)
    models_used: dict[str, int] = field(default_factory=dict)


def detect_provider() -> str:
    explicit = os.getenv("LLM_PROVIDER", "").strip().lower()
    if explicit:
        return explicit
    for prov, key in (("gemini", "GEMINI_API_KEY"), ("anthropic", "ANTHROPIC_API_KEY"),
                      ("openai", "OPENAI_API_KEY"), ("ollama", "OLLAMA_BASE_URL")):
        val = os.getenv(key, "")
        if val and not val.startswith("your_"):
            return prov
    raise SystemExit(
        "Не найден ключ LLM. Скопируйте .env.example в .env и укажите GEMINI_API_KEY "
        "(бесплатно: https://aistudio.google.com/apikey)."
    )


class LLM:
    def __init__(self, provider: str | None = None, model: str | None = None,
                 temperature: float = 0.1, cache_dir: str | None = ".cache",
                 min_interval: float | None = None, verbose: bool = False):
        self.provider = (provider or detect_provider()).lower()
        if self.provider not in DEFAULT_MODELS:
            raise SystemExit(f"Неизвестный провайдер: {self.provider}")
        env_model = os.getenv(f"{self.provider.upper()}_MODEL")
        self.model = model or env_model or DEFAULT_MODELS[self.provider]
        self.primary = self.model
        # запасные модели на случай перегрузки (503) или исчерпания квоты (429)
        fb = os.getenv(f"{self.provider.upper()}_FALLBACK_MODELS", FALLBACKS.get(self.provider, ""))
        self.fallbacks = [m.strip() for m in fb.split(",") if m.strip() and m.strip() != self.model]
        self.temperature = temperature
        self.cache = Path(cache_dir) if cache_dir else None
        # бесплатный Gemini: ~10 запросов/мин — держим паузу между вызовами
        default_gap = 6.5 if self.provider == "gemini" else 0.0
        self.min_interval = float(os.getenv("LLM_MIN_INTERVAL", min_interval if min_interval is not None else default_gap))
        self.verbose = verbose
        self.stats = LLMStats()
        self._last_call = 0.0
        self._http = httpx.Client(timeout=httpx.Timeout(300.0, connect=20.0))

    # ------------------------------------------------------------------ public
    def json(self, system: str, user: str, tag: str = "") -> dict | list:
        key = hashlib.sha256(json.dumps([self.provider, self.primary, self.temperature, system, user]).encode()).hexdigest()
        if self.cache:
            f = self.cache / f"{key}.json"
            if f.exists():
                self.stats.cached += 1
                self._say(f"  · {tag}: из кэша")
                blob = json.loads(f.read_text(encoding="utf-8"))
                if isinstance(blob, dict) and "_model" in blob and "data" in blob:
                    m = f"{blob['_model']} (кэш)"
                    self.stats.models_used[m] = self.stats.models_used.get(m, 0) + 1
                    return blob["data"]
                self.stats.models_used["кэш прошлого прогона"] = self.stats.models_used.get("кэш прошлого прогона", 0) + 1
                return blob

        last_err: Exception | None = None
        fails_on_model = 0
        for attempt in range(1, 9):
            try:
                raw = self._call(system, user, tag)
                data = parse_json(raw)
                if self.cache:
                    self.cache.mkdir(parents=True, exist_ok=True)
                    (self.cache / f"{key}.json").write_text(json.dumps({"_model": self.model, "data": data}, ensure_ascii=False), encoding="utf-8")
                return data
            except _Retry as e:
                last_err = e
                fails_on_model += 1
                if e.switch and not self.fallbacks:
                    raise LLMError(f"{tag}: {e.reason} у {self.model}, запасных моделей нет (задайте {self.provider.upper()}_MODEL)")
                if (e.switch or fails_on_model >= 2) and self.fallbacks:
                    old, self.model = self.model, self.fallbacks.pop(0)
                    fails_on_model = 0
                    self._say(f"  ! {tag}: {e.reason} у {old}; переключаюсь на запасную модель {self.model}")
                    time.sleep(3)
                    continue
                self._say(f"  ! {tag}: {e.reason}; повтор через {e.wait:.0f} с (попытка {attempt}/8)")
                time.sleep(e.wait)
            except json.JSONDecodeError as e:
                last_err = e
                self._say(f"  ! {tag}: модель вернула невалидный JSON, повтор (попытка {attempt}/8)")
                user = user + "\n\nВНИМАНИЕ: верни строго валидный JSON без пояснений и без markdown."
        raise LLMError(f"{tag}: не удалось получить ответ модели: {last_err}")

    # ----------------------------------------------------------------- private
    def _say(self, msg: str) -> None:
        self.stats.log.append(msg)
        print(msg, file=sys.stderr)

    def _throttle(self) -> None:
        gap = time.time() - self._last_call
        if gap < self.min_interval:
            time.sleep(self.min_interval - gap)
        self._last_call = time.time()

    def _call(self, system: str, user: str, tag: str) -> str:
        self._throttle()
        t0 = time.time()
        self._say(f"  → {tag}: запрос к {self.provider}/{self.model}")
        fn = {"gemini": self._gemini, "openai": self._openai, "ollama": self._openai,
              "anthropic": self._anthropic}[self.provider]
        text = fn(system, user)
        dt = time.time() - t0
        self.stats.calls += 1
        self.stats.seconds += dt
        self.stats.models_used[self.model] = self.stats.models_used.get(self.model, 0) + 1
        self._say(f"  ← {tag}: {dt:.1f} с")
        return text

    def _post(self, url: str, headers: dict, payload: dict) -> dict:
        try:
            r = self._http.post(url, headers=headers, json=payload)
        except httpx.TransportError as e:
            raise _Retry(f"сетевая ошибка {type(e).__name__}", 10)
        if r.status_code == 429 or r.status_code >= 500:
            wait = 30.0
            m = re.search(r'"retryDelay":\s*"(\d+)', r.text)
            if m:
                wait = float(m.group(1)) + 2
            elif r.headers.get("retry-after", "").isdigit():
                wait = float(r.headers["retry-after"]) + 1
            if r.status_code == 429 and "PerDay" in r.text:
                raise _Retry("исчерпана дневная квота", 0, switch=True)
            raise _Retry(f"HTTP {r.status_code}", min(wait, 90), switch=r.status_code == 404)
        if r.status_code == 404 and self.fallbacks:
            raise _Retry("модель недоступна (404)", 0, switch=True)
        if r.status_code >= 400:
            raise LLMError(f"HTTP {r.status_code}: {r.text[:500]}")
        return r.json()

    def _gemini(self, system: str, user: str) -> str:
        key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        if not key:
            raise SystemExit("GEMINI_API_KEY не задан")
        base = os.getenv("GEMINI_BASE_URL", "https://generativelanguage.googleapis.com/v1beta")
        url = f"{base}/models/{self.model}:generateContent"
        payload = {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": user}]}],
            "generationConfig": {
                "temperature": self.temperature,
                "responseMimeType": "application/json",
                "maxOutputTokens": 65536,
            },
        }
        data = self._post(url, {"x-goog-api-key": key}, payload)
        usage = data.get("usageMetadata", {})
        self.stats.input_tokens += usage.get("promptTokenCount", 0)
        self.stats.output_tokens += usage.get("candidatesTokenCount", 0)
        try:
            cand = data["candidates"][0]
            parts = cand["content"]["parts"]
        except (KeyError, IndexError):
            reason = data.get("promptFeedback") or data.get("candidates", [{}])[0].get("finishReason")
            raise _Retry(f"пустой ответ ({reason})", 5)
        return "".join(p.get("text", "") for p in parts if not p.get("thought"))

    def _openai(self, system: str, user: str) -> str:
        if self.provider == "ollama":
            base = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/") + "/v1"
            key = "ollama"
        else:
            base = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
            key = os.getenv("OPENAI_API_KEY", "")
        payload = {
            "model": self.model,
            "temperature": self.temperature,
            "response_format": {"type": "json_object"},
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        }
        data = self._post(f"{base}/chat/completions", {"Authorization": f"Bearer {key}"}, payload)
        usage = data.get("usage", {})
        self.stats.input_tokens += usage.get("prompt_tokens", 0)
        self.stats.output_tokens += usage.get("completion_tokens", 0)
        return data["choices"][0]["message"]["content"]

    def _anthropic(self, system: str, user: str) -> str:
        key = os.getenv("ANTHROPIC_API_KEY", "")
        payload = {
            "model": self.model,
            "max_tokens": 16000,
            "temperature": self.temperature,
            "system": system,
            "messages": [{"role": "user", "content": user}],
        }
        headers = {"x-api-key": key, "anthropic-version": "2023-06-01"}
        data = self._post("https://api.anthropic.com/v1/messages", headers, payload)
        usage = data.get("usage", {})
        self.stats.input_tokens += usage.get("input_tokens", 0)
        self.stats.output_tokens += usage.get("output_tokens", 0)
        return "".join(b.get("text", "") for b in data.get("content", []) if b.get("type") == "text")


class _Retry(Exception):
    def __init__(self, reason: str, wait: float, switch: bool = False):
        super().__init__(reason)
        self.reason, self.wait, self.switch = reason, wait, switch


def parse_json(raw: str):
    """Устойчивый разбор JSON: снимает ```json-обёртку, берёт первый объект/массив."""
    s = raw.strip()
    s = re.sub(r"^```(?:json)?\s*|\s*```$", "", s)
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        pass
    starts = [i for i in (s.find("{"), s.find("[")) if i >= 0]
    if not starts:
        raise json.JSONDecodeError("JSON не найден", s, 0)
    start = min(starts)
    end = max(s.rfind("}"), s.rfind("]"))
    candidate = s[start : end + 1]
    candidate = re.sub(r",\s*([}\]])", r"\1", candidate)  # висячие запятые
    return json.loads(candidate)
