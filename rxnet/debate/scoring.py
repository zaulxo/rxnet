"""Post-hoc debate scoring: judge the route steps of a finished network and label the routes.

Settings come from rxnet.yaml `post_debate`: arm A3 (blinded 2-round debate), seeds [2026, 42, 137],
p_feasible = mean over readable seeds, p_spread = max - min, debater effort from config, judge scope = route steps.

Route labels (rxnet.labels): plausible >= 0.65, uncertain 0.35-0.65, contested < 0.35 from the weakest route
step's p; "needs energy input" if any step needs it; "discovery candidate" = solved, plausible, and at least one
step not found in the literature (informational only). Ranking: solved routes by weakest-step p (descending),
then fewer steps.

Writes its call log under tool2/ and the audit sidecar tool2_validation.json; final output files are written
by `rxnet.search.outputs.finalize_network`.
"""
from __future__ import annotations

import copy
import json
import math
import os
from typing import Dict, List, Optional

from rxnet import labels as LB
from rxnet.chem import ADMITTED, balance_check, canon, final_equation, sha256_text_normalised
from . import engine as E

VALID_MODES = ("off", "a6", "a3")
VALID_JUDGE_SCOPES = ("routes", "all")
CONTESTED_THRESHOLD = LB.CONTESTED_BELOW
PLAUSIBLE_THRESHOLD = LB.PLAUSIBLE_FROM


def step_route_p(s: Dict) -> Optional[float]:
    """The p used for route labels: post-hoc debate mean if judged, else the proposer-stage debate p."""
    if s.get("p_feasible") is not None:
        return float(s["p_feasible"])
    if s.get("proposer_debate_p_feasible") is not None:
        return float(s["proposer_debate_p_feasible"])
    return None


def route_label_for_steps(steps: List[Dict]) -> str:
    """Route feasibility label from the weakest step's p; a step without any p makes it uncertain
    unless another step is already contested. Never from proposer tags."""
    ps = [step_route_p(s) for s in steps]
    known = [p for p in ps if p is not None]
    if known and min(known) < CONTESTED_THRESHOLD:
        return LB.CONTESTED
    if steps and len(known) == len(steps):
        return LB.feasibility_label(min(known))
    return LB.UNCERTAIN


def aggregate_seeds(verdicts: List[Dict]) -> Dict[str, Dict]:
    """row_id -> {p_mean, p_spread, n_seeds, n_readable, verdict, deciding_argument, failure_category, ...}.
    p_mean is the mean over readable seeds; the verdict / argument come from the readable seed whose p is closest
    to the mean."""
    by: Dict[str, List[Dict]] = {}
    for v in verdicts:
        by.setdefault(str(v.get("row_id")), []).append(v)
    out = {}
    for rid, vs in by.items():
        ok = [v for v in vs if v.get("p_feasible") is not None]
        rec = {"n_seeds": len(vs), "n_readable": len(ok), "seeds": sorted({v.get("seed") for v in vs}),
               "p_by_seed": {str(v.get("seed")): v.get("p_feasible") for v in vs}}
        if ok:
            ps = [float(v["p_feasible"]) for v in ok]
            mean = sum(ps) / len(ps)
            rep = min(ok, key=lambda v: abs(float(v["p_feasible"]) - mean))
            rec.update(p_mean=round(mean, 4), p_spread=round(max(ps) - min(ps), 4), verdict=rep.get("verdict"),
                       deciding_argument=rep.get("deciding_argument"), failure_category=rep.get("failure_category"),
                       objection_answered=rep.get("objection_answered"), transcript=rep.get("transcript"))
        else:
            rec.update(p_mean=None, p_spread=None, verdict=(vs[0].get("verdict") if vs else None),
                       deciding_argument=None, failure_category=None, objection_answered=None)
        out[rid] = rec
    return out


def label_routes(net: Dict) -> Dict:
    """Apply labels, flags and ranking to the routes of `net` in place; returns net."""
    by_id = {s.get("id"): s for s in net.get("steps", [])}
    for r in net.get("routes", []):
        st = [by_id[x] for x in r.get("steps", []) if x in by_id]
        ps = [step_route_p(s) for s in st]
        known = [p for p in ps if p is not None]
        r["tool1_rank"] = r.get("tool1_rank", r.get("rank"))
        r["weakest_step_p"] = round(min(known), 4) if known and len(known) == len(st) else None
        r["route_confidence_product"] = round(math.prod(known), 4) if known and len(known) == len(st) else None
        r["route_label"] = route_label_for_steps(st)
        r["needs_energy_input"] = bool(r.get("needs_energy_input")) or any(
            (s.get("dG_best_kJ") is not None and float(s["dG_best_kJ"]) > 50.0) for s in st)
        lit = [s.get("literature_status", LB.LIT_NOT_CHECKED) for s in st]
        r["literature_statuses"] = lit
        r["discovery_candidate"] = bool(r.get("solved") and r["route_label"] == LB.PLAUSIBLE
                                        and any(x == LB.LIT_NOT_FOUND for x in lit))
        # kept for old readers: the headline numbers are now the A3 values
        r["route_confidence"] = r["route_confidence_product"]
        r["route_confidence_min"] = r["weakest_step_p"]
        r["weakest_step_confidence"] = r["weakest_step_p"]
        r.pop("category", None)
    rs = net.get("routes", [])
    rs.sort(key=lambda r: (not bool(r.get("solved")),
                           -(r["weakest_step_p"] if r.get("weakest_step_p") is not None else -1.0),
                           int(r.get("n_steps") or 0), r.get("tool1_rank") or 0))
    for i, r in enumerate(rs, 1):
        r["rank"] = i
    return net


def apply_validation_to_network(net: Dict, verdicts: List[Dict], *, arm: str, seeds, usd: float = 0.0,
                                failed_calls: int = 0, prompts_sha256: Optional[Dict[str, str]] = None,
                                judged_ids: Optional[set] = None, seed: Optional[int] = None) -> Dict:
    """Return a validated copy of `net` (seed means, spreads, route labels); `net` is not mutated."""
    if seed is not None and not seeds:
        seeds = [seed]
    seeds = list(seeds or [])
    out = copy.deepcopy(net)
    agg = aggregate_seeds(verdicts)
    judged_set = judged_ids if judged_ids is not None else set(agg)
    for s in out.get("steps", []):
        sid = str(s.get("id"))
        a = agg.get(sid)
        s["tool2_arm"] = arm if sid in judged_set else "not_judged"
        s["tool2_arm_display"] = LB.arm_display(arm) if sid in judged_set else LB.arm_display(None)
        s["tool2_seeds"] = a["seeds"] if a else []
        s["p_feasible"] = a["p_mean"] if a else None
        s["p_spread"] = a["p_spread"] if a else None
        s["p_by_seed"] = a["p_by_seed"] if a else {}
        s["tool2_n_readable"] = a["n_readable"] if a else 0
        s["tool2_verdict"] = a["verdict"] if a else None
        s["tool2_deciding_argument"] = a["deciding_argument"] if a else None
        s["tool2_failure_category"] = a["failure_category"] if a else None
        s["tool2_objection_answered"] = a["objection_answered"] if a else None
        if a and a.get("transcript"):
            s["tool2_transcript"] = a["transcript"]
    label_routes(out)
    out["tool2_validation"] = {
        "mode": arm.lower(), "arm": arm, "arm_display": LB.arm_display(arm), "seeds": seeds,
        "usd": round(usd, 6), "failed_calls": failed_calls, "judged": len(judged_set),
        "unreadable": sum(1 for a in agg.values() if a["p_mean"] is None),
        "prompts_sha256": prompts_sha256 or {},
    }
    return out


def judge_rows(net: Dict, judge_scope: str = "routes") -> tuple:
    """Rows judged by post-hoc debate: well-formed, atom-balanced steps (on routes when judge_scope = routes)."""
    route_step_ids = ({str(sid) for r in net.get("routes", []) for sid in r.get("steps", [])}
                      if judge_scope == "routes" else set())
    rows: List[Dict] = []
    judged_ids = set()
    for s in net.get("steps", []):
        if s.get("status") not in ADMITTED or s.get("replaced_by_repair"):
            continue
        sid = str(s.get("id"))
        if judge_scope == "routes" and route_step_ids and sid not in route_step_ids:   # no routes: judge all (as before)
            continue
        eq = final_equation(s)
        if not eq or not balance_check(eq)["ok"]:
            continue
        judged_ids.add(sid)
        row = {"row_id": sid, "equation": eq, "main_product": canon(s.get("product") or "") or s.get("product")}
        for k in E._STOICH_KEYS:
            if k in s and s[k] not in (None, ""):
                row[k] = s[k]
        rows.append(row)
    return rows, judged_ids


def validate_network(net: Dict, out_dir: str, *, mode: Optional[str] = None, seeds=None, seed: Optional[int] = None,
                     max_usd: Optional[float] = 1.0, model: str = "gpt-6-luna", effort: str = "medium",
                     debater_effort: Optional[str] = None, judge_scope: Optional[str] = None,
                     shared_cache: Optional[bool] = None, debater_model: Optional[str] = None,
                     replay: bool = False, workers: int = 8, stoich_cache_only: bool = False,
                     literature_source=None, log=print) -> Dict:
    """Judge the route steps of `net` with post-hoc debate (settings from rxnet.yaml `post_debate` unless given), look up the
    literature status of route steps, label and rank the routes. Returns {"net_validated", "mode", "arm", "seeds",
    "judged", "unreadable", "usd", "failed_calls", "sidecar_path"}; `net` itself is not changed. Writes only the
    debate call log / cache under `out_dir/tool2` and the audit file `out_dir/tool2_validation.json`."""
    from rxnet.config import tool2_defaults
    t2cfg = tool2_defaults()
    explicit_judge_scope = judge_scope
    explicit_debater_effort = debater_effort
    explicit_shared_cache = shared_cache
    explicit_debater_model = debater_model
    mode = mode if mode is not None else t2cfg["mode"]
    if seeds is None:
        seeds = [seed] if seed is not None else list(t2cfg["seeds"])
    seeds = [int(x) for x in seeds]
    debater_effort = debater_effort if debater_effort is not None else t2cfg["debater_effort"]
    judge_scope = (judge_scope if judge_scope is not None else t2cfg["judge_scope"]).strip().lower()
    shared_cache = bool(t2cfg["share_tool2_cache_across_runs"] if shared_cache is None else shared_cache)
    debater_model = debater_model if debater_model is not None else t2cfg.get("debater_model")
    mode_norm = (mode or "a3").strip().lower()
    if mode_norm not in VALID_MODES:
        raise ValueError(f"validate must be one of {VALID_MODES}, got {mode!r}")
    if judge_scope not in VALID_JUDGE_SCOPES:
        raise ValueError(f"judge_scope must be one of {VALID_JUDGE_SCOPES}, got {judge_scope!r}")
    from rxnet.literature import annotate_literature
    work = copy.deepcopy(net)
    if mode_norm == "off":   # no judge: labels from the proposer debate p (if any)
        label_routes(work)
        annotate_literature(work, source=literature_source, log=log)   # information only: never changes a p
        label_routes(work)
        work["tool2_validation"] = {
            "mode": "off", "arm": None, "arm_display": LB.arm_display(None),
            "seeds": [], "usd": 0.0, "failed_calls": 0, "judged": 0, "unreadable": 0,
            "judge_scope": explicit_judge_scope if explicit_judge_scope is not None else judge_scope,
            "debater_effort": explicit_debater_effort,
            "debater_model": explicit_debater_model,
            "shared_cache": explicit_shared_cache,
            "prompts_sha256": {},
        }
        return {"net_validated": work, "mode": "off", "arm": None, "seeds": [], "judged": 0, "unreadable": 0,
                "usd": 0.0, "failed_calls": 0, "sidecar_path": None}

    arm = mode_norm.upper()
    rows, judged_ids = judge_rows(work, judge_scope)
    prev_cache_env = os.environ.get("RXNET_CACHE_DIR")
    t2_dir = os.path.join(out_dir, "tool2")
    verdicts: List[Dict] = []
    usd, failed_calls = 0.0, 0
    try:
        t2 = E.Tool2(t2_dir, model=model, effort=effort, debater_effort=debater_effort, debater_model=debater_model,
                     shared_cache=shared_cache, max_usd=max_usd, replay=replay, workers=workers,
                     run_id=f"{os.path.basename(os.path.normpath(out_dir))}_{mode_norm}", include_stoich=True,
                     stoich_cache_only=stoich_cache_only, stoich_cache_path=os.path.join(t2_dir, "stoich_cache.json"))
        if rows:
            verdicts = t2.run(rows, arms=(arm,), seeds=tuple(seeds), log=log)
        usd = round(t2.usd, 6)
        failed_calls = t2.failed_calls
        prompt_dir = getattr(t2, "prompt_dir", E.PROMPTS_V4)
    finally:
        if prev_cache_env is None:
            os.environ.pop("RXNET_CACHE_DIR", None)
        else:
            os.environ["RXNET_CACHE_DIR"] = prev_cache_env
    prompts_sha = {p: sha256_text_normalised(os.path.join(prompt_dir, p + ".md"))
                   for p in ("advocate", "critic", "referee", "referee_zero_shot")}
    net_val = apply_validation_to_network(work, verdicts, arm=arm, seeds=seeds, usd=usd, failed_calls=failed_calls,
                                          prompts_sha256=prompts_sha, judged_ids=judged_ids)
    net_val["tool2_validation"].update(judge_scope=judge_scope, debater_effort=debater_effort,
                                       debater_model=debater_model, shared_cache=shared_cache,
                                       prompt_dir=os.path.relpath(prompt_dir, os.path.dirname(E.HERE)))
    os.makedirs(out_dir, exist_ok=True)
    sidecar_path = os.path.join(out_dir, "tool2_validation.json")
    json.dump({"tool2_validation": net_val["tool2_validation"], "verdicts": verdicts}, open(sidecar_path, "w", encoding="utf-8"),
              indent=1, default=str)
    annotate_literature(net_val, source=literature_source, log=log)   # information only: top A3-ranked routes first
    label_routes(net_val)                                             # update discovery_candidate from literature_status
    return {"net_validated": net_val, "mode": mode_norm, "arm": arm, "seeds": seeds, "judged": len(rows),
            "unreadable": net_val["tool2_validation"]["unreadable"], "usd": usd, "failed_calls": failed_calls,
            "sidecar_path": sidecar_path}


def validate_network_dir(net_dir: str, **kw) -> Dict:
    """Validate `net_dir/network_raw.json` (else `network.json`) and return the same dict as
    validate_network (+ "validated_path": None)."""
    src = os.path.join(net_dir, "network_raw.json")
    if not os.path.exists(src):
        src = os.path.join(net_dir, "network.json")
    if not os.path.exists(src):
        raise FileNotFoundError(src)
    net = json.load(open(src, encoding="utf-8"))
    res = validate_network(net, net_dir, **kw)
    res["validated_path"] = None
    return res
