"""Append-only cost ledger for LLM-calling runs (COST_LEDGER.csv).

Writes one row per run at completion for CLI commands (`explore`, `network`) and post-hoc debate
validation. A network run and its referee screen share one row.

`cumulative_usd` tracks the cumulative total across logged rows.
"""
from __future__ import annotations

import csv
import datetime
import glob
import json
import os
from typing import Dict, Iterable, List, Optional

from rxnet.config import ROOT
RUNS_FINAL = os.path.join(ROOT, "runs_final")
LEDGER_COLUMNS = ["date", "run_folder", "set", "repeat", "model", "calls", "input_tokens", "output_tokens",
                  "usd", "cumulative_usd", "note"]
ESTIMATE_PREFIX = "ESTIMATE"


def now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).replace(microsecond=0).isoformat()


def ledger_path(out_root: str = RUNS_FINAL) -> str:
    return os.path.join(out_root, "COST_LEDGER.csv")


def rows(out_root: str = RUNS_FINAL) -> List[Dict[str, str]]:
    p = ledger_path(out_root)
    if not os.path.exists(p):
        return []
    with open(p, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def is_estimate(r: Dict[str, str]) -> bool:
    return str(r.get("note") or "").startswith(ESTIMATE_PREFIX)


def project_total(out_root: str = RUNS_FINAL) -> float:
    """Every row, estimates included."""
    return round(sum(float(r["usd"] or 0) for r in rows(out_root)), 6)


def measured_total(out_root: str = RUNS_FINAL) -> float:
    """Measured spend only (rows whose note starts with ESTIMATE are left out)."""
    return round(sum(float(r["usd"] or 0) for r in rows(out_root) if not is_estimate(r)), 6)


def run_total(out_root: str, run_folder: str) -> float:
    return round(sum(float(r["usd"] or 0) for r in rows(out_root) if r["run_folder"] == run_folder), 6)


def add(row: Dict, out_root: str = RUNS_FINAL) -> float:
    """Append one row; returns the new project total (written as cumulative_usd)."""
    os.makedirs(out_root, exist_ok=True)
    p = ledger_path(out_root)
    new = not os.path.exists(p)
    total = project_total(out_root) + float(row.get("usd") or 0.0)
    row = dict(row, cumulative_usd=round(total, 6))
    with open(p, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=LEDGER_COLUMNS)
        if new:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in LEDGER_COLUMNS})
    return total


# ----------------------------------------------------------------------------- usage of a run folder

def _read_jsonl(path: str) -> Iterable[Dict]:
    if not os.path.exists(path):
        return []
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return out


def usage_of(call_logs: Iterable[str]) -> Dict:
    tot = {"calls": 0, "failed_attempts": 0, "input_tokens": 0, "output_tokens": 0, "usd": 0.0,
           "models_requested": set(), "models_returned": set()}
    for log_path in call_logs:
        for r in _read_jsonl(log_path):
            if "error" in r:
                tot["failed_attempts"] += 1
                continue
            u = r.get("usage") or {}
            tot["calls"] += 1
            tot["input_tokens"] += int(u.get("prompt_tokens") or 0)
            tot["output_tokens"] += int(u.get("completion_tokens") or 0)
            tot["usd"] += float(r.get("usd") or 0.0)
            tot["models_requested"].add(r.get("model_requested"))
            tot["models_returned"].add(r.get("model_returned"))
    tot["usd"] = round(tot["usd"], 6)
    tot["models_requested"] = sorted(x for x in tot["models_requested"] if x)
    tot["models_returned"] = sorted(x for x in tot["models_returned"] if x)
    return tot


def usage_of_dir(run_dir: str) -> Dict:
    """Usage of every llm_calls.jsonl below a run folder (engine, screen, post-hoc debate)."""
    return usage_of(sorted(glob.glob(os.path.join(run_dir, "**", "llm_calls.jsonl"), recursive=True)))


def record_run(run_dir: str, set_name: str, note: str = "", model: Optional[str] = None,
               out_root: str = RUNS_FINAL, repeat="") -> Optional[float]:
    """End-of-run hook for the CLI and scripts: one ledger row with the run folder's usage.
    Replay / cache-only runs with no paid call write no row. Never raises (a ledger problem must not lose a
    finished run); returns the new project total or None."""
    try:
        u = usage_of_dir(run_dir)
        if u["calls"] == 0 and u["usd"] == 0:
            return None
        rf = os.path.relpath(run_dir, ROOT).replace("\\", "/") if os.path.abspath(run_dir).startswith(ROOT) else run_dir
        return add({"date": now(), "run_folder": rf, "set": set_name, "repeat": repeat,
                    "model": ",".join(u["models_returned"]) or (model or ""), "calls": u["calls"],
                    "input_tokens": u["input_tokens"], "output_tokens": u["output_tokens"], "usd": u["usd"],
                    "note": note or "complete"}, out_root)
    except Exception:
        return None


