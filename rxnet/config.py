"""Central configuration loader for rxnet and the bought feedstock list.

Every default of the CLI, the proposer engine, the network builder, and the debate engine comes
from `rxnet.yaml` (or the file named by the environment variable RXNET_CONFIG). Callers may override
single values for one run; `effective()` merges the overrides and `write_effective()` stores the result
in the run folder, so every run records exactly what it ran with.

The bought list is `stocks/bought.csv` (name, smiles, role = feedstock | co-reagent). A stock option
(`narrow`, `wide`, `ch4_co2`, `renewable`, a CSV path) selects the feedstock rows; the co-reagent rows of
bought.csv are always added. `narrow` is bought.csv itself.
"""
from __future__ import annotations

import copy
import csv
import hashlib
import json
import os
from typing import Any, Dict, List, Optional, Tuple

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
try:
    from dotenv import load_dotenv
    load_dotenv(os.path.join(ROOT, ".env"), override=False)
except Exception:
    pass
DEFAULT_PATH = os.path.join(ROOT, "rxnet.yaml")
EFFECTIVE_NAME = "rxnet_effective.yaml"

_CACHE: Dict[str, Dict] = {}


def config_path() -> str:
    return os.environ.get("RXNET_CONFIG") or DEFAULT_PATH


def load(path: Optional[str] = None) -> Dict[str, Any]:
    """The configuration as a nested dict (a fresh deep copy; callers may change it)."""
    import yaml
    p = path or config_path()
    key = os.path.abspath(p)
    if key not in _CACHE:
        with open(p, encoding="utf-8") as f:
            _CACHE[key] = yaml.safe_load(f) or {}
    return copy.deepcopy(_CACHE[key])


def reset_cache() -> None:
    _CACHE.clear()


def get(dotted: str, cfg: Optional[Dict] = None):
    """get("search.max_depth") -> value; KeyError if the key is missing (no silent fallback)."""
    node: Any = cfg if cfg is not None else load()
    for part in dotted.split("."):
        if not isinstance(node, dict) or part not in node:
            raise KeyError(f"{dotted!r} is not set in {config_path()}")
        node = node[part]
    return copy.deepcopy(node)


def abspath(rel: str) -> str:
    return rel if os.path.isabs(rel) else os.path.join(ROOT, rel)


def _onoff(v) -> str:
    if isinstance(v, bool):
        return "on" if v else "off"
    return str(v)


def _opt_int(d: Dict, key: str, default: Optional[int] = None) -> Optional[int]:
    if key not in d:
        return default
    v = d[key]
    return None if v is None else int(v)


# ----------------------------------------------------------------------------- views for the callers

def _resolve_budget_usd(c: Dict, kind: str = "network") -> Optional[float]:
    """The run's budget cap: the per-kind override if one is set, else the general cap."""
    lim = c.get("limits") or {}
    key = "max_usd_depth1" if kind == "depth1" else "max_usd_network"
    val = lim.get(key)
    if val is None:
        val = lim.get("ultimate_budget_usd")
    return float(val) if val is not None else None


def completerxn_scope(cfg: Optional[Dict] = None) -> str:
    """unbalanced (CompleteRXN only for lines that do not balance as written or by rescaling) | all."""
    c = cfg if cfg is not None else load()
    v = str(c.get("completerxn_scope", "unbalanced")).strip().lower()
    if v not in ("unbalanced", "all"):
        raise ValueError(f"completerxn_scope must be unbalanced or all, not {v!r}")
    return v


def engine_defaults(kind: str = "network", cfg: Optional[Dict] = None) -> Dict[str, Any]:
    """Keyword defaults for rxnet.proposers.engine.EngineConfig."""
    c = cfg if cfg is not None else load()
    p = c["proposer"]
    dn = c.get("doranet") or {}
    ibm = c.get("ibmrxn") or {}
    rc = c.get("retrochimera") or {}
    rt5 = c.get("reactiont5") or {}
    az = c.get("aizynth") or {}
    return {
        "model": p["model"],
        "effort": p["effort"],
        "system_prompt": abspath(p["system_prompt"]),
        "k": int(p["k"]),
        "calls_per_molecule": int(p["calls_per_molecule"]),
        "hints": bool(p["hints"]),
        "doranet": _onoff(dn.get("mode", "on")),
        "doranet_k": _opt_int(dn, "k", 10),
        "doranet_max_per_class": _opt_int(dn, "max_per_class", 2),
        "aizynth": str(az.get("mode", "off")),
        "az_k": _opt_int(az, "az_k", 15),
        "ibmrxn": _onoff(ibm.get("mode", "on")),
        "ibmrxn_k": _opt_int(ibm, "k", 5),
        "retrochimera": _onoff(rc.get("mode", "on")),
        "retrochimera_k": _opt_int(rc, "k", 5),
        "reactiont5": _onoff(rt5.get("mode", "on")),
        "reactiont5_k": _opt_int(rt5, "k", 5),
        "repair": bool(p["repair"]),
        "repair_scope": str(p.get("repair_scope", "llm")),   # llm = GPT lines only | all = every proposer
        "fix_rounds": max(1, int(p.get("fix_rounds", 1))),       # rounds of the fix loop
        "repair_rounds": max(1, int(p.get("repair_rounds", 1))), # rounds of the repair loop
        "workers": int(p["workers"]),
        "max_usd": _resolve_budget_usd(c, kind),
        "stock": str(c["stock"]["feedstock"]),
        "completerxn": _onoff(c["completerxn"]),
        "completerxn_scope": completerxn_scope(c),
        "clean_hints": bool(p["clean_hints"]),
    }


SEARCH_KEYS = ("search_priority", "join_threshold", "min_lead", "parallel", "max_depth", "max_expansions",
               "debate_stage", "debate_tier1_accept", "debate_tier1_reject",
               "proposer_debate_threshold", "proposer_debate_max_rounds", "post_join_routes",
               "fix_threshold", "route_score")

_SEARCH_FALLBACKS = {
    "debate_tier1_accept": 0.82,
    "debate_tier1_reject": 0.35,
    "proposer_debate_threshold": 0.65,
    "post_join_routes": False,
    "fix_threshold": 0.35,      # score_and_fix: debate p <= this (or verdict infeasible) -> one GPT fix attempt
    "route_score": "weakest",   # weakest = a route scores its weakest step | product = product of step scores
}


def search_defaults(cfg: Optional[Dict] = None) -> Dict[str, Any]:
    """Keyword defaults for rxnet.search.network.build_network."""
    c = cfg if cfg is not None else load()
    s = c["search"]
    return {k: (s[k] if k in s else _SEARCH_FALLBACKS[k]) for k in SEARCH_KEYS}


def tool2_defaults(cfg: Optional[Dict] = None) -> Dict[str, Any]:
    c = cfg if cfg is not None else load()
    t = dict(c.get("post_debate") or c.get("tool2") or {})
    t["mode"] = _onoff(t["mode"])
    return t


def cli_defaults(cfg: Optional[Dict] = None) -> Dict[str, Any]:
    """The flat settings dict of rxnet/cli.py (same keys as the old DEFAULTS), built from the file."""
    c = cfg if cfg is not None else load()
    e = engine_defaults("network", c)
    s = search_defaults(c)
    t = tool2_defaults(c)
    return {
        "model": e["model"], "prompt": c["proposer"]["system_prompt"], "hints": "on" if e["hints"] else "off",
        "repair": "on" if e["repair"] else "off",
        "doranet": e["doranet"], "doranet_k": e["doranet_k"], "doranet_max_per_class": e["doranet_max_per_class"],
        "aizynth": e["aizynth"],
        "ibmrxn": e["ibmrxn"], "ibmrxn_k": e["ibmrxn_k"],
        "retrochimera": e["retrochimera"], "retrochimera_k": e["retrochimera_k"],
        "reactiont5": e["reactiont5"], "reactiont5_k": e["reactiont5_k"],
        "stock": e["stock"], "k": e["k"],
        "depth": s["max_depth"], "parallel": s["parallel"], "max_expansions": s["max_expansions"],
        "join_threshold": s["join_threshold"], "min_lead": s["min_lead"], "search_priority": s["search_priority"],
        "max_usd": e["max_usd"], "max_usd_depth1": _resolve_budget_usd(c, "depth1"),
        "replay": False, "litcheck": bool((c.get("literature") or {}).get("check", False)),
        "debate_stage": s["debate_stage"],
        "debate_tier1_accept": s["debate_tier1_accept"],
        "debate_tier1_reject": s["debate_tier1_reject"],
        "proposer_debate_threshold": s["proposer_debate_threshold"],
        "proposer_debate_max_rounds": s["proposer_debate_max_rounds"],
        "post_join_routes": bool(s["post_join_routes"]),
        "fix_threshold": float(s["fix_threshold"]), "route_score": str(s["route_score"]),
        "validate": t["mode"], "validate_seed": int(t["seeds"][0]), "seeds": list(t["seeds"]),
        "judge_scope": t["judge_scope"], "debater_effort": t["debater_effort"],
        "shared_tool2_cache": bool(t["share_tool2_cache_across_runs"]),
        "debater_model": t.get("debater_model"),
    }


# ----------------------------------------------------------------------------- effective config of a run

def _deep_set(d: Dict, dotted: str, v) -> None:
    parts = dotted.split(".")
    for p in parts[:-1]:
        d = d.setdefault(p, {})
    d[parts[-1]] = v


_NULLABLE_OVERRIDE_KEYS = frozenset({
    "search.max_depth",
    "search.max_expansions",
    "post_debate.debater_model",
    "tool2.debater_model",
    "doranet.k",
    "doranet.max_per_class",
    "aizynth.az_k",
    "ibmrxn.k",
    "retrochimera.k",
    "reactiont5.k",
})


def effective(overrides: Optional[Dict[str, Any]] = None, cfg: Optional[Dict] = None) -> Dict[str, Any]:
    """The configuration with dotted-key overrides applied, e.g. {"search.max_depth": 3}."""
    c = copy.deepcopy(cfg) if cfg is not None else load()
    for k, v in (overrides or {}).items():
        if v is not None or k in _NULLABLE_OVERRIDE_KEYS:
            _deep_set(c, k, v)
    return c


def config_hash(cfg: Dict) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()[:16]


def write_effective(out_dir: str, cfg: Dict, extra: Optional[Dict] = None) -> str:
    """Write the effective configuration (+ the bought list actually used) into the run folder."""
    import yaml
    os.makedirs(out_dir, exist_ok=True)
    doc = copy.deepcopy(cfg)
    doc["_source"] = os.path.relpath(config_path(), ROOT) if config_path().startswith(ROOT) else config_path()
    doc["_bought_list_used"] = [{"name": n, "smiles": s, "role": r}
                                for n, s, r in bought_rows(str(cfg["stock"]["feedstock"]), cfg)]
    if extra:
        doc["_run"] = extra
    p = os.path.join(out_dir, EFFECTIVE_NAME)
    with open(p, "w", encoding="utf-8") as f:
        yaml.safe_dump(doc, f, sort_keys=False, allow_unicode=True)
    return p


# ----------------------------------------------------------------------------- the bought list

NAMED_STOCKS = {
    "wide": "stocks/feedstock_wide.csv",
    "ch4_co2": "stocks/feedstock_ch4_co2.csv",
    "renewable": "stocks/feedstock_renewable.csv",
}


def bought_list_path(cfg: Optional[Dict] = None) -> str:
    c = cfg if cfg is not None else load()
    return abspath(c["stock"]["bought_list"])


def _read_rows(path: str) -> List[Dict[str, str]]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def feedstock_csv(spec: str, cfg: Optional[Dict] = None) -> str:
    """Path of the feedstock CSV that a stock option names (narrow -> bought.csv)."""
    if spec == "narrow":
        return bought_list_path(cfg)
    if spec in NAMED_STOCKS:
        return abspath(NAMED_STOCKS[spec])
    return abspath(spec)


def bought_rows(spec: Optional[str] = None, cfg: Optional[Dict] = None) -> List[Tuple[str, str, str]]:
    """[(name, smiles, role)] of the bought set for a stock option: feedstock rows + the co-reagent rows of
    bought.csv, deduplicated by canonical SMILES (first occurrence wins)."""
    from rxnet.chem import canon
    c = cfg if cfg is not None else load()
    spec = spec or str(c["stock"]["feedstock"])
    base = _read_rows(bought_list_path(c))
    co = [(r["name"], r["smiles"], "co-reagent") for r in base if r.get("role") == "co-reagent"]
    if spec == "narrow":
        feed = [(r["name"], r["smiles"], r.get("role") or "feedstock") for r in base if r.get("role") != "co-reagent"]
    else:
        feed = [(r.get("name") or r["smiles"], r["smiles"], "feedstock") for r in _read_rows(feedstock_csv(spec, c))]
    out, seen = [], set()
    for n, s, role in feed + co:
        k = canon(s)
        if k and k not in seen:
            seen.add(k)
            out.append((n, s, role))
    return out


def bought_smiles(spec: Optional[str] = None, cfg: Optional[Dict] = None) -> Dict[str, Tuple[str, str]]:
    """canonical SMILES -> (name, role)."""
    from rxnet.chem import canon
    return {canon(s): (n, r) for n, s, r in bought_rows(spec, cfg)}


def bought_markdown(spec: Optional[str] = None, cfg: Optional[Dict] = None) -> List[str]:
    """Lines for a report: the bought list used by the run."""
    rows = bought_rows(spec, cfg)
    c = cfg if cfg is not None else load()
    spec = spec or str(c["stock"]["feedstock"])
    feed = [f"{n} (`{s}`)" for n, s, r in rows if r != "co-reagent"]
    co = [f"{n} (`{s}`)" for n, s, r in rows if r == "co-reagent"]
    return [f"Bought list ({len(rows)} molecules; stock `{spec}` + co-reagents of "
            f"`{os.path.relpath(bought_list_path(c), ROOT)}`):", "",
            f"- feedstocks ({len(feed)}): " + ", ".join(feed),
            f"- co-reagents ({len(co)}): " + ", ".join(co)]


_ENGINE_TO_YAML = {"model": "proposer.model", "effort": "proposer.effort", "system_prompt": "proposer.system_prompt",
                   "k": "proposer.k", "calls_per_molecule": "proposer.calls_per_molecule", "hints": "proposer.hints", "clean_hints": "proposer.clean_hints",
                   "repair": "proposer.repair", "repair_scope": "proposer.repair_scope", "workers": "proposer.workers",
                   "fix_rounds": "proposer.fix_rounds", "repair_rounds": "proposer.repair_rounds",
                   "doranet": "doranet.mode", "doranet_k": "doranet.k", "doranet_max_per_class": "doranet.max_per_class",
                   "aizynth": "aizynth.mode", "az_k": "aizynth.az_k",
                   "ibmrxn": "ibmrxn.mode", "ibmrxn_k": "ibmrxn.k",
                   "retrochimera": "retrochimera.mode", "retrochimera_k": "retrochimera.k",
                   "reactiont5": "reactiont5.mode", "reactiont5_k": "reactiont5.k",
                   "stock": "stock.feedstock", "completerxn": "completerxn",
                   "completerxn_scope": "completerxn_scope"}


def overrides_from_run(engine_cfg: Optional[Dict] = None, search: Optional[Dict] = None,
                       tool2: Optional[Dict] = None, max_usd_key: str = "limits.ultimate_budget_usd") -> Dict[str, Any]:
    """Dotted overrides that describe what a run actually used (EngineConfig.to_dict(), build_network params,
    post-debate settings), for write_effective(out_dir, effective(overrides))."""
    o: Dict[str, Any] = {}
    for k, v in (engine_cfg or {}).items():
        if k in _ENGINE_TO_YAML:
            o[_ENGINE_TO_YAML[k]] = v
        elif k == "max_usd" and v is not None:
            o[max_usd_key] = v
    for k, v in (search or {}).items():
        if k in SEARCH_KEYS:
            o[f"search.{k}"] = v
    for k, v in (tool2 or {}).items():
        o[f"tool2.{k}"] = v
    return o
