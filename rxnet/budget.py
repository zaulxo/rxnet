"""Budget guard for LLM runs. Deterministic accounting from logged token counts.

- Prices come from config/prices.yaml (USD per 1M tokens: input, cached_input, output).
- Every call is appended to runs/spend.jsonl (append-only, shared across all runs); the running
  total is the sum of that file.
- Before each target, `check_before_target` projects the cost of the remaining targets from the mean
  cost per target so far in THIS run and raises BudgetExceeded if the global budget or the per-run cap
  would be exceeded. Callers catch it, save partial results and stop cleanly.

Conventions: `input_tokens` = uncached prompt tokens; `cached_tokens` billed at cached_input;
`reasoning_tokens` billed at the output price (they are output tokens for all providers used here).
Models with no price entry are refused (never silently priced at zero).
"""

from __future__ import annotations

import json
import os
from datetime import UTC, datetime
from typing import Any, Dict, Optional

import yaml

from rxnet.config import ROOT as _RXNET_ROOT
DEFAULT_PRICES = os.path.join(_RXNET_ROOT, "config", "prices.yaml")
DEFAULT_SPEND = "runs/spend.jsonl"


class BudgetExceeded(RuntimeError):
    pass


class UnknownPrice(RuntimeError):
    pass


def load_prices(path: str = DEFAULT_PRICES) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def call_cost(prices: Dict[str, Any], model: str, input_tokens: int, cached_tokens: int,
              output_tokens: int, reasoning_tokens: int = 0) -> float:
    p = (prices.get("models") or {}).get(model)
    if not p:
        raise UnknownPrice(f"no price configured for model {model!r} in prices.yaml")
    return (
        input_tokens * p["input"]
        + cached_tokens * p["cached_input"]
        + (output_tokens + reasoning_tokens) * p["output"]
    ) / 1_000_000.0


def spend_files(spend_path: str = DEFAULT_SPEND) -> list:
    """Every per-run spend file next to spend_path, plus spend_path itself if it exists.

    Parallel runs must not append to one file (on Windows two appends can interleave inside a line),
    so each run writes runs/spend__<run_id>.jsonl and the global total is the sum over all of them.
    """
    d = os.path.dirname(os.path.abspath(spend_path))
    base = os.path.basename(spend_path)
    stem, ext = os.path.splitext(base)
    out = [spend_path] if os.path.exists(spend_path) else []
    if os.path.isdir(d):
        out += [os.path.join(d, f) for f in sorted(os.listdir(d))
                if f.startswith(stem + "__") and f.endswith(ext)]
    return out


def total_spent(spend_path: str = DEFAULT_SPEND) -> float:
    """Sum of every recorded call. Malformed lines (e.g. a truncated write from an older
    concurrent run) are skipped and counted; they are reported by `bad_spend_lines`."""
    tot = 0.0
    for p in spend_files(spend_path):
        with open(p, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    tot += json.loads(line)["usd"]
                except (ValueError, KeyError):
                    continue
    return tot


def bad_spend_lines(spend_path: str = DEFAULT_SPEND) -> list:
    bad = []
    for p in spend_files(spend_path):
        with open(p, "r", encoding="utf-8") as f:
            for i, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    json.loads(line)["usd"]
                except (ValueError, KeyError):
                    bad.append((p, i, line[:120]))
    return bad


class BudgetGuard:
    def __init__(self, run_id: str, prices_path: str = DEFAULT_PRICES, spend_path: str = DEFAULT_SPEND,
                 budget_usd: Optional[float] = None, max_usd: Optional[float] = None,
                 disable_projection: bool = False):
        self.run_id = run_id
        self.prices = load_prices(prices_path)
        # this run appends ONLY to its own file; the global total is the sum over all of them
        self.spend_root = spend_path
        stem, ext = os.path.splitext(spend_path)
        self.spend_path = f"{stem}__{run_id}{ext}"
        self.budget_usd = float(budget_usd if budget_usd is not None else self.prices["budget_usd"])
        self.max_usd = float(max_usd) if max_usd is not None else None
        self.disable_projection = disable_projection
        self.calls = 0
        self.tokens = {"input": 0, "cached": 0, "output": 0, "reasoning": 0}
        self.run_usd = 0.0
        # equal-spend comparisons (RXNET_NOTIONAL_BUDGET=1): recorded price of answers replayed from the cache.
        # Never paid, never in the ledger; counted against the per-run cap only in that mode.
        self.notional_usd = 0.0
        self.count_notional = os.environ.get("RXNET_NOTIONAL_BUDGET") == "1"
        self.targets_done = 0
        os.makedirs(os.path.dirname(os.path.abspath(spend_path)), exist_ok=True)

    def record_call(self, model: str, input_tokens: int = 0, cached_tokens: int = 0,
                    output_tokens: int = 0, reasoning_tokens: int = 0, target: str = "") -> float:
        usd = call_cost(self.prices, model, input_tokens, cached_tokens, output_tokens, reasoning_tokens)
        self.calls += 1
        self.tokens["input"] += input_tokens
        self.tokens["cached"] += cached_tokens
        self.tokens["output"] += output_tokens
        self.tokens["reasoning"] += reasoning_tokens
        self.run_usd += usd
        entry = {
            "ts": datetime.now(UTC).isoformat(), "run_id": self.run_id, "model": model, "target": target,
            "input_tokens": input_tokens, "cached_tokens": cached_tokens,
            "output_tokens": output_tokens, "reasoning_tokens": reasoning_tokens, "usd": usd,
        }
        entry["running_total_usd"] = total_spent(self.spend_root) + usd
        with open(self.spend_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")
        return usd

    def add_notional(self, usd: float) -> None:
        self.notional_usd += float(usd)

    def effective_usd(self) -> float:
        """What the per-run cap is checked against: paid, plus replayed answers in equal-spend mode."""
        return self.run_usd + (self.notional_usd if self.count_notional else 0.0)

    def target_finished(self) -> None:
        self.targets_done += 1

    def projected_remaining(self, targets_remaining: int) -> float:
        if self.targets_done == 0:
            return 0.0
        return (self.run_usd / self.targets_done) * targets_remaining

    def check_before_target(self, targets_remaining: int) -> None:
        """targets_remaining counts the target about to start."""
        proj = 0.0 if self.disable_projection else self.projected_remaining(targets_remaining)
        spent = total_spent(self.spend_root)
        if spent + proj > self.budget_usd:
            raise BudgetExceeded(
                f"global budget: spent {spent:.4f} + projected {proj:.4f} > {self.budget_usd:.2f} USD")
        if self.max_usd is not None and self.effective_usd() + proj > self.max_usd:
            raise BudgetExceeded(
                f"per-run cap: run {self.effective_usd():.4f} + projected {proj:.4f} > {self.max_usd:.2f} USD")

    def report(self, n_targets: Optional[int] = None) -> Dict[str, Any]:
        n = n_targets if n_targets is not None else self.targets_done
        return {
            "run_id": self.run_id, "calls": self.calls, "tokens": dict(self.tokens),
            "usd": round(self.run_usd, 6), "targets": n,
            "usd_per_target": round(self.run_usd / n, 6) if n else None,
        }
