"""Thread-safe OpenAI / Google Gemini chat client with a disk cache and the project's budget guard.

- Every call is priced by the budget guard and logged in llm_calls.jsonl in the run folder.
- Models starting with ``gemini-`` or ``gemma-`` (case-insensitive) are automatically routed to
  Google AI Studio's OpenAI-compatible chat completions endpoint using ``GEMINI_API_KEY``, with
  clean ``reasoning_effort`` filtering, ``429`` backoff honoring ``Retry-After`` / ``retryDelay``,
  and ``$0`` free-tier accounting when not listed in ``config/prices.yaml`` (or ``free_tier=True``).
- Safe to call from many threads at once: the HTTP request runs in parallel, everything that
  writes a file (cache, call log, spend log) is serialised by one lock.
- Cache: cache/llm_cache.json (older format, read only) + cache/llm_cache.jsonl
  (append-only, one line per new answer). Keys are sha256 of (model, effort, messages), so the
  same prompt is never paid for twice, across runs and processes.
- A call that still fails after retries returns "" (not cached) and is counted in `errors`;
  a run never crashes because of one bad call. Once the budget cap is hit, every later call
  returns "" immediately (`exhausted`).
"""
from __future__ import annotations

import datetime
import hashlib
import json
import os
import re
import threading
import time
import urllib.error
import urllib.request
from typing import Dict, List, Optional

_HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(_HERE)
CACHE_DIR = os.environ.get("RXNET_CACHE_DIR") or os.path.join(REPO_ROOT, "cache")
CACHE_JSON = os.path.join(CACHE_DIR, "llm_cache.json")
CACHE_JSONL = os.path.join(CACHE_DIR, "llm_cache.jsonl")

OPENAI_BASE_URL = "https://api.openai.com/v1"
GEMINI_OPENAI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai"
_GEMINI_REASONING_EFFORTS = frozenset({"minimal", "low", "medium", "high"})

_LOCK = threading.RLock()
_SHARED_CACHE: Optional[Dict[str, str]] = None


def is_gemini_model(model: str) -> bool:
    """Return True when ``model`` targets Google AI Studio (``gemini-*`` or ``gemma-*``)."""
    m = (model or "").strip().lower()
    if m.startswith("models/"):
        m = m[len("models/"):]
    return m.startswith("gemini-") or m.startswith("gemma-")


def _gemini_reasoning_effort(model: str, effort: Optional[str]) -> Optional[str]:
    """Filter/map ``reasoning_effort`` for Google AI Studio's OpenAI-compatible endpoint.

    Gemma and legacy non-thinking Gemini models omit ``reasoning_effort``. Thinking Gemini
    models (2.5 / 3.x / 4 / latest aliases) accept minimal/low/medium/high (plus ``none``
    on ``gemini-2.5-flash*`` and ``xhigh`` on ``gemini-4-hydrogen``).
    """
    if not effort:
        return None
    e = str(effort).strip().lower()
    if not e:
        return None
    m = (model or "").strip().lower()
    if m.startswith("models/"):
        m = m[len("models/"):]
    if m.startswith("gemma-") or m.startswith("gemini-1.") or m.startswith("gemini-2.0"):
        return None
    if e in _GEMINI_REASONING_EFFORTS:
        return e
    if e == "none" and m.startswith("gemini-2.5-flash"):
        return "none"
    if e == "xhigh" and m == "gemini-4-hydrogen":
        return "xhigh"
    return None


def _retry_delay_s(http_error: urllib.error.HTTPError, detail: str, attempt: int, provider: str) -> float:
    """Compute retry sleep seconds, honoring ``Retry-After`` / Gemini ``retryDelay`` on HTTP 429."""
    code = getattr(http_error, "code", 0)
    if code == 429:
        headers = getattr(http_error, "headers", None)
        ra = headers.get("Retry-After") if headers else None
        if ra is not None:
            try:
                val = float(str(ra).strip())
                if val >= 0:
                    return min(val, 120.0)
            except ValueError:
                pass
        if detail:
            m = re.search(r'"retryDelay"\s*:\s*"(\d+(?:\.\d+)?)s"', detail)
            if m:
                try:
                    val = float(m.group(1))
                    if val >= 0:
                        return min(val, 120.0)
                except ValueError:
                    pass
        if provider == "gemini":
            return float(min(120, 15 * (2 ** attempt)))
        return float(20 * (attempt + 1))
    return float(4 * (attempt + 1))


def _is_daily_quota_error(code: int, detail: str) -> bool:
    if code != 429 or not detail:
        return False
    low = detail.lower()
    return ("perday" in low) or ("requests per day" in low) or ("daily" in low and "quota" in low)


def _load_cache(cache_dir: Optional[str] = None) -> Dict[str, str]:
    global _SHARED_CACHE
    cdir = cache_dir or os.environ.get("RXNET_CACHE_DIR") or CACHE_DIR
    use_shared = (not os.environ.get("RXNET_CACHE_DIR")) and (
        os.path.normcase(os.path.abspath(cdir)) == os.path.normcase(os.path.abspath(CACHE_DIR))
    )
    with _LOCK:
        if _SHARED_CACHE is not None and use_shared:
            return _SHARED_CACHE
        c_json = os.path.join(cdir, "llm_cache.json")
        c_jsonl = os.path.join(cdir, "llm_cache.jsonl")
        cache: Dict[str, str] = {}
        if os.path.exists(c_json):
            try:
                cache.update(json.load(open(c_json, encoding="utf-8")))
            except Exception:
                pass
        if os.path.exists(c_jsonl):
            with open(c_jsonl, encoding="utf-8") as f:
                for line in f:
                    try:
                        rec = json.loads(line)
                        cache[rec["k"]] = rec["v"]
                    except Exception:
                        continue  # a half-written last line after a crash
        if use_shared:
            _SHARED_CACHE = cache
        return cache


def cache_key(model: str, effort: str, messages: List[Dict]) -> str:
    blob = json.dumps({"m": model, "e": effort, "msg": messages}, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()


def _load_env_key(env_var: str) -> Optional[str]:
    key = os.environ.get(env_var)
    if key:
        return key
    for p in (os.path.join(REPO_ROOT, ".env"),):
        if os.path.exists(p):
            try:
                from dotenv import dotenv_values
                key = dotenv_values(p).get(env_var)
            except Exception:
                key = None
                for line in open(p, encoding="utf-8", errors="replace"):
                    stripped = line.strip()
                    if stripped.startswith(env_var):
                        parts = stripped.split("=", 1)
                        if len(parts) == 2 and parts[0].strip() == env_var:
                            key = parts[1].strip().strip('"').strip("'")
            if key:
                return key
    return None


def load_api_key(env_var: str = "OPENAI_API_KEY") -> Optional[str]:
    return _load_env_key(env_var)


def load_gemini_api_key() -> Optional[str]:
    return _load_env_key("GEMINI_API_KEY")


# ----------------------------------------------------------------------------- recorded price per cached answer
# Every paid answer's price is written next to the cache (call_costs.jsonl, key -> usd). Only the equal-spend
# mode (RXNET_NOTIONAL_BUDGET=1) reads it: a replayed answer is then charged its recorded price against
# the run's cap without being paid again. Callers hold _LOCK.
_CALL_COSTS: Dict[str, Dict[str, float]] = {}


def _costs_for(cache_dir: str) -> Dict[str, float]:
    d = _CALL_COSTS.get(cache_dir)
    if d is None:
        d = {}
        p = os.path.join(cache_dir, "call_costs.jsonl")
        if os.path.exists(p):
            with open(p, encoding="utf-8") as f:
                for line in f:
                    try:
                        rec = json.loads(line)
                        d[rec["k"]] = float(rec["usd"])
                    except Exception:
                        continue
        _CALL_COSTS[cache_dir] = d
    return d


def _record_call_cost(cache_dir: str, k: str, usd: float) -> None:
    _costs_for(cache_dir)[k] = float(usd)
    with open(os.path.join(cache_dir, "call_costs.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps({"k": k, "usd": round(float(usd), 8)}) + "\n")


def _call_cost_of(cache_dir: str, k: str, guard) -> float:
    """Recorded price of a cached answer; unknown (bought before prices were recorded) -> the run's mean paid
    price so far, else a conservative 0.002 USD."""
    usd = _costs_for(cache_dir).get(k)
    if usd is not None:
        return usd
    if getattr(guard, "calls", 0):
        return guard.run_usd / guard.calls
    return 0.002


# ----------------------------------------------------------------------------- cost ledger catch-all
# Every paid call against the real API is counted per process. At exit, one row goes to
# runs_final/COST_LEDGER.csv unless the entry point writes its own row (it sets RXNET_LEDGER_MANAGED=1:
# the CLI and debate scripts). Never under pytest, never for fake servers.
_PROCESS_USAGE = {"calls": 0, "input_tokens": 0, "output_tokens": 0, "usd": 0.0, "models": set(), "out_dirs": set()}
_ATEXIT_REGISTERED = False


def _count_process_usage(llm, pt: int, ct: int, usd: float, model_returned: Optional[str]) -> None:
    global _ATEXIT_REGISTERED
    if llm.base_url not in (OPENAI_BASE_URL, GEMINI_OPENAI_BASE_URL):
        return
    _PROCESS_USAGE["calls"] += 1
    _PROCESS_USAGE["input_tokens"] += int(pt)
    _PROCESS_USAGE["output_tokens"] += int(ct)
    _PROCESS_USAGE["usd"] += float(usd or 0.0)
    _PROCESS_USAGE["models"].add(model_returned or llm.model)
    _PROCESS_USAGE["out_dirs"].add(os.path.dirname(llm.calls_log))
    if not _ATEXIT_REGISTERED:
        import atexit
        atexit.register(_ledger_at_exit)
        _ATEXIT_REGISTERED = True


def _ledger_at_exit() -> None:
    import sys
    if os.environ.get("RXNET_LEDGER_MANAGED") or "pytest" in sys.modules or not _PROCESS_USAGE["calls"]:
        return
    try:
        from rxnet import ledger as cost_ledger
        dirs = sorted(_PROCESS_USAGE["out_dirs"])
        rel = [os.path.relpath(d, cost_ledger.ROOT).replace("\\", "/") for d in dirs]
        cost_ledger.add({"date": cost_ledger.now(), "run_folder": "; ".join(rel)[:300],
                          "set": "script", "repeat": "", "model": ",".join(sorted(_PROCESS_USAGE["models"])),
                          "calls": _PROCESS_USAGE["calls"], "input_tokens": _PROCESS_USAGE["input_tokens"],
                          "output_tokens": _PROCESS_USAGE["output_tokens"], "usd": round(_PROCESS_USAGE["usd"], 6),
                          "note": "process-exit row: " + os.path.basename(sys.argv[0] if sys.argv else "?")})
    except Exception:
        pass


class LLM:
    """llm(messages, task_id, target='') -> text."""

    def __init__(self, model: str, effort: str, out_dir: str, max_usd: Optional[float], replay: bool,
                 global_budget: Optional[float] = None, run_id: Optional[str] = None,
                 base_url: Optional[str] = None, timeout: int = 240,
                 free_tier: Optional[bool] = None, min_interval_s: Optional[float] = None,
                 cache_dir: Optional[str] = None):
        self.model, self.effort, self.replay = model, effort, replay
        self.provider = "gemini" if is_gemini_model(model) else "openai"
        self._explicit_free_tier = free_tier
        self.free_tier = bool(free_tier) if free_tier is not None else False
        self.sample = 0
        self.fatal = None  # set when the API refuses the key: every later call returns "" at once
        # RXNET_BASE_URL only exists for offline tests against a fake server
        default_base = GEMINI_OPENAI_BASE_URL if self.provider == "gemini" else OPENAI_BASE_URL
        base_url = base_url or os.environ.get("RXNET_BASE_URL") or default_base
        self.base_url, self.timeout = base_url.rstrip("/"), timeout
        if min_interval_s is None and self.provider == "gemini":
            env_iv = os.environ.get("GEMINI_MIN_INTERVAL_S")
            try:
                min_interval_s = float(env_iv) if env_iv else 0.0
            except ValueError:
                min_interval_s = 0.0
        self.min_interval_s = max(0.0, float(min_interval_s or 0.0))
        self._pace_lock = threading.Lock()
        self._last_post_ts = 0.0
        cdir = cache_dir or os.environ.get("RXNET_CACHE_DIR") or CACHE_DIR
        self.cache_dir = cdir
        os.makedirs(self.cache_dir, exist_ok=True)
        os.makedirs(out_dir, exist_ok=True)
        self.cache = _load_cache(self.cache_dir)
        self.calls = self.hits = self.errors = 0
        self.last_error: Optional[str] = None
        self.exhausted = False
        self.current = {"name": ""}  # kept for callers that set it
        self.calls_log = os.path.join(out_dir, "llm_calls.jsonl")
        self.guard = None
        self.key = None
        if not replay:
            from rxnet.budget import BudgetGuard
            if self.provider == "gemini":
                self.key = load_gemini_api_key()
                if not self.key:
                    raise RuntimeError(
                        "GEMINI_API_KEY not found: add GEMINI_API_KEY=... to the .env file next to rxnet.bat"
                    )
            else:
                self.key = load_api_key()
                if not self.key:
                    raise RuntimeError("OPENAI_API_KEY not found: add OPENAI_API_KEY=sk-... to the .env file next to rxnet.bat")
            self.guard = BudgetGuard(run_id=run_id or os.path.basename(os.path.normpath(out_dir)),
                                     prices_path=os.path.join(REPO_ROOT, "config", "prices.yaml"),
                                     spend_path=os.path.join(REPO_ROOT, "runs", "spend.jsonl"),
                                     budget_usd=global_budget, max_usd=max_usd, disable_projection=True)
            models_prices = self.guard.prices.setdefault("models", {})
            if free_tier is True or (free_tier is None and self.provider == "gemini" and self.model not in models_prices):
                self.free_tier = True
                models_prices[self.model] = {"input": 0.0, "cached_input": 0.0, "output": 0.0}

    # -- helpers
    def _log(self, rec: Dict) -> None:
        rec["ts"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
        with _LOCK:
            with open(self.calls_log, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def _build_payload(self, messages: List[Dict]) -> Dict:
        payload: Dict = {"model": self.model, "messages": messages}
        if self.provider == "gemini":
            eff = _gemini_reasoning_effort(self.model, self.effort)
            if eff:
                payload["reasoning_effort"] = eff
        else:
            if self.effort:
                payload["reasoning_effort"] = self.effort
        return payload

    def _post(self, messages: List[Dict]) -> Dict:
        if self.min_interval_s > 0.0:
            with self._pace_lock:
                now = time.monotonic()
                if self._last_post_ts > 0.0:
                    wait = self.min_interval_s - (now - self._last_post_ts)
                    if wait > 0:
                        time.sleep(wait)
                self._last_post_ts = time.monotonic()
        payload = self._build_payload(messages)
        url = self.base_url if self.base_url.endswith("/chat/completions") else self.base_url + "/chat/completions"
        req = urllib.request.Request(url, data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json",
                                              "Authorization": f"Bearer {self.key}"})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            return json.loads(r.read().decode())

    # -- main entry
    def __call__(self, messages: List[Dict], task_id: str, target: str = "", sample: Optional[int] = None) -> str:
        # sample > 0 asks for an independent answer to the same messages (cached separately); sample 0 keeps the
        # original cache keys, so every earlier answer stays valid as sample 0. `sample` per call (LLM call 1 =
        # sample 0, call 2 = sample 1) is thread-safe; the instance attribute stays the default.
        smp = getattr(self, "sample", 0) if sample is None else int(sample)
        k = cache_key(self.model, self.effort, messages if not smp
                      else messages + [{"role": "sample", "content": str(smp)}])
        with _LOCK:
            if k in self.cache:
                if os.environ.get("RXNET_NOTIONAL_BUDGET") == "1" and self.guard is not None:
                    # equal-spend comparisons: a cached answer is charged (notionally, never paid) the price it was
                    # bought for, so every arm stops at the same notional budget as the run it replays.
                    if self.guard.max_usd is not None and self.guard.effective_usd() >= self.guard.max_usd:
                        self.exhausted = True
                        self.last_error = "budget: notional cap reached"
                        return ""
                    self.guard.add_notional(_call_cost_of(self.cache_dir, k, self.guard))
                self.hits += 1
                return self.cache[k]
        if self.replay or self.exhausted:
            return ""
        target = target or self.current.get("name", "")
        if self.guard is not None:
            from rxnet.budget import BudgetExceeded
            try:
                with _LOCK:
                    self.guard.check_before_target(1)
            except BudgetExceeded as e:
                self.exhausted = True
                self.last_error = f"budget: {e}"
                print(f"  [budget cap reached: {e}]", flush=True)
                return ""
        t0, body, err = time.time(), None, None
        for attempt in range(6):
            try:
                body = self._post(messages)
                break
            except urllib.error.HTTPError as e:
                raw_detail = ""
                try:
                    raw_detail = e.read(4096).decode("utf-8", errors="replace")
                except Exception:
                    pass
                detail = raw_detail[:300]
                err = f"HTTP {e.code}: {detail}"
                self._log({"target": target, "task_id": task_id, "attempt": attempt, "error": err})
                if e.code in (401, 403):  # key expired / revoked / no access: stop the whole run, loudly
                    with _LOCK:
                        if not self.fatal:
                            self.fatal = err
                            if self.provider == "gemini":
                                print("\n  [STOP: the Gemini API refused the key (HTTP %d). Check GEMINI_API_KEY in "
                                      ".env, then run again. Nothing is scored without the model.]\n" % e.code,
                                      flush=True)
                            else:
                                print("\n  [STOP: the OpenAI API refused the key (HTTP %d). Make a new key and put it in "
                                      "the .env file next to rxnet.bat as OPENAI_API_KEY=... , then run again. Nothing is scored without "
                                      "the model.]\n" % e.code, flush=True)
                        self.exhausted = True
                    break
                if e.code in (400, 404):  # will not get better by retrying
                    break
                if _is_daily_quota_error(e.code, raw_detail):
                    break
                time.sleep(_retry_delay_s(e, raw_detail, attempt, self.provider))
            except Exception as e:  # timeouts, connection resets
                err = repr(e)
                self._log({"target": target, "task_id": task_id, "attempt": attempt, "error": err})
                time.sleep(4 * (attempt + 1))
        if body is None:
            with _LOCK:
                self.errors += 1
                self.last_error = err
            print(f"  [LLM call failed for {target or task_id}: {err}]", flush=True)
            return ""
        try:
            text = body["choices"][0]["message"]["content"] or ""
        except Exception:
            text = ""
        u = body.get("usage", {}) or {}
        pt = u.get("prompt_tokens", 0) or 0
        ct = u.get("completion_tokens", 0) or 0
        cached = ((u.get("prompt_tokens_details") or {}).get("cached_tokens", 0)) or 0
        reasoning = ((u.get("completion_tokens_details") or {}).get("reasoning_tokens", 0)) or 0
        with _LOCK:
            usd = 0.0
            if self.guard is not None:
                from rxnet.budget import UnknownPrice
                try:
                    usd = self.guard.record_call(model=self.model, input_tokens=max(0, pt - cached),
                                                 cached_tokens=cached, output_tokens=max(0, ct - reasoning),
                                                 reasoning_tokens=reasoning, target=target)
                except UnknownPrice:
                    if self.free_tier or (self._explicit_free_tier is None and self.provider == "gemini"):
                        usd = 0.0
                    else:
                        raise
            self.calls += 1
            _count_process_usage(self, pt, ct, usd, body.get("model"))
            if text:
                self.cache[k] = text
                with open(os.path.join(self.cache_dir, "llm_cache.jsonl"), "a", encoding="utf-8") as f:
                    f.write(json.dumps({"k": k, "v": text}, ensure_ascii=False) + "\n")
                _record_call_cost(self.cache_dir, k, usd)
        self._log({"target": target, "task_id": task_id, "model_requested": self.model,
                   "model_returned": body.get("model"), "effort": self.effort, "messages": messages,
                   "response": text, "usage": u, "usd": usd, "latency_s": round(time.time() - t0, 2)})
        return text

    @property
    def usd(self) -> float:
        return round(self.guard.run_usd, 6) if self.guard else 0.0
