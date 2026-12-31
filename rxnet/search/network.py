"""Network builder: one-step proposals applied level by level.

    level 1: propose one-step routes to the target
    level 2: propose routes to every new precursor that is not a feedstock
    ...      until max_depth, the expansion budget, or every leaf is a feedstock

All molecules of a level are proposed in one engine call, so their LLM requests run in parallel.
Best-first search: every well-formed, sane step whose search priority (referee screen or debate
p_feasible, x0.40 when CompleteRXN contradicts it) is >= join_threshold joins the network; each round expands the
`parallel` open molecules with the best lead value; the search stops when no open molecule has a lead value >=
min_lead ("nothing promising left") or at a safety limit (depth, expansions, $). The rest of the steps are kept
in the output for inspection. Routes are then enumerated through the AND-OR graph:

    route ranking score  product of the step scores (each step: relative validation share of valid steps)
    weakest step      the minimum step score ("a route is as good as its weakest step")
    solved            every leaf is a feedstock or utility
    promise           product of relative step promise scores
    (route labels come from debate scoring, never from proposer tags)

Network hygiene: stereo is dropped from node SMILES (isomers of one compound are one node); a step whose
precursors include a radical or a bare atom (other than NO / NO2) is kept for inspection but never
expanded. A molecule is a leaf only if it is in the run's bought list (stocks/bought.csv: feedstocks +
co-reagents); there is no separate inorganic-reagent layer.

  python -m rxnet network "phenol" --depth 3
"""
from __future__ import annotations

import argparse
import itertools
import math
import json
import os
import time
from typing import Dict, List, Optional

from rxnet.config import ROOT as REPO_ROOT

from rxnet.chem import canon  # noqa: E402
from rxnet.proposers.engine import (  # noqa: E402
    Engine,
    EngineConfig,
    _flat_smi as flat,
    proposer_family_of,
    step_sanity_problems,
)
from rxnet.thermo import EQUILIBRIUM_MAX_KJ, energy_class  # noqa: E402

TRUSTED = ("balanced", "rebalanced", "repaired")
VALID_SCREENS = ("off", "a6")


def is_step_uphill_everywhere(s: dict) -> bool:
    """True if the step's best Gibbs energy over the (T, P) grid is known and > +50 kJ/mol ("needs energy input",
    A label, never a gate."""
    dg = s.get("dG_best_kJ")
    return dg is not None and float(dg) > EQUILIBRIUM_MAX_KJ


def is_step_thermo_unknown(s: dict) -> bool:
    """True if the step lacks thermo grid data (dG_best_kJ is None)."""
    return s.get("dG_best_kJ") is None


def normalize_route_thermo_fields(r: dict) -> dict:
    """Backwards compatibility helper: default missing route thermo fields to False, None, and 0."""
    r.setdefault("needs_energy_input", False)
    r.setdefault("max_dG_best_kJ", None)
    r.setdefault("n_thermo_unknown", 0)
    return r


def _canon_set(smis):
    return {flat(x) for x in smis}


def _charge(smi: str) -> int:
    from rdkit import Chem
    m = Chem.MolFromSmiles(smi) if smi else None
    return Chem.GetFormalCharge(m) if m is not None else 0


def _formula(smi: str) -> str:
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    m = Chem.MolFromSmiles(smi) if smi else None
    return CalcMolFormula(m) if m is not None else smi


def _heavy(smi: str) -> int:
    from rdkit import Chem
    m = Chem.MolFromSmiles(smi)
    return m.GetNumHeavyAtoms() if m else 0


def _step_sanity_problems(precs: List[str], engine: Engine) -> List[str]:
    return step_sanity_problems(precs, engine.is_leaf)


from rxnet.verifier.completerxn import STOICH_PENALTY_MULTIPLIER  # noqa: E402  (0.40, hand-set)

PRIORITY_MODES = ("a6", "objective")


def stoich_penalised(p: Dict) -> bool:
    """CompleteRXN contradicts the equation, or every method failed on a non-multi-copy reaction."""
    sig = p.get("stoich_signal")
    return sig == "contradicted" or (sig == "all_failed" and not p.get("multi_copy"))


def objective_priority(p: Dict, engine) -> Optional[float]:
    """Fallback priority from objective checks only (not the default):
    CompleteRXN factor x energy-class factor x share of precursors already bought. The factors are in
    rxnet.yaml `search.objective_weights`; 0.40 is the default
    CompleteRXN multiplier as in the A6 mode."""
    from rxnet.config import get
    w = get("search.objective_weights")
    precs = [c for c in (p.get("reac") or []) if c not in (p.get("prod") or [])]
    if not precs:
        return None
    share = sum(1 for c in precs if engine.is_leaf(c)) / len(precs)
    crx = STOICH_PENALTY_MULTIPLIER if stoich_penalised(p) else 1.0
    cls = energy_class(p.get("dG_best_kJ")) or "unknown"
    th = float(w.get(cls, w.get("unknown", 1.0)))
    return round(crx * th * share, 4)


def compute_search_priority(p: Dict, mode: str = "a6", debate_stage: str = "posthoc", engine=None) -> Optional[float]:
    """The search priority of a step (never shown as a confidence).
    debate_stage in (proposer_tiered, post_verifier_tiered): p_final directly (no CompleteRXN 0.40 double-counting).
    debate_stage == proposer: the debate's p_feasible.
    mode a6 (default): A6 single-referee p_feasible x STOICH_PENALTY_MULTIPLIER (0.40, hand-set) when CompleteRXN contradicts the equation or all methods fail on a non-multi-copy reaction.
    mode objective: objective_priority. None = no priority (the step cannot join the network)."""
    if debate_stage in ("proposer_tiered", "post_verifier_tiered", "score_and_fix"):
        v = p.get("p_final") if p.get("p_final") is not None else p.get("proposer_debate_p_feasible")
        return round(float(v), 4) if v is not None else None
    if debate_stage == "proposer":
        v = p.get("proposer_debate_p_feasible")
        return round(float(v), 4) if v is not None else None
    if mode == "objective":
        return objective_priority(p, engine) if engine is not None else None
    a6 = p.get("screen_p_feasible")
    if a6 is None:
        return None
    pr = float(a6) * (STOICH_PENALTY_MULTIPLIER if stoich_penalised(p) else 1.0)
    return round(pr, 4)


def _step_steer_score(s: Dict) -> float:
    """Lead-value factor of an in-network step: its search priority (0 when it has none)."""
    v = s.get("search_priority")
    return float(v) if v is not None else 0.0


def _collect_screen_candidates(todo: List[str], res: Dict[str, List[Dict]], engine: Engine) -> List[tuple]:
    """Return [(row_dict, prop_dict)] for every sane well-formed balanced proposal of a frontier batch, including
    steps whose precursors are all bought."""
    from rxnet.chem import balance_check, final_equation
    from rxnet.debate import engine as t2_engine

    items: List[tuple] = []
    for m in todo:
        for idx, p in enumerate(res.get(m, [])):
            precs = sorted(_canon_set(p.get("reac") or []) - {m})
            if not precs or p.get("screen_p_feasible") is not None or p.get("replaced_by_repair"):
                continue
            trusted = p.get("status") in TRUSTED and p.get("right_product")
            if not trusted or _step_sanity_problems(precs, engine):
                continue
            eq = final_equation(p)
            if not eq or not balance_check(eq)["ok"]:
                continue
            row = {
                "row_id": f"{m}::{idx}",
                "equation": eq,
                "main_product": canon(m) or m,
            }
            for k in t2_engine._STOICH_KEYS:
                if k in p and p[k] not in (None, ""):
                    row[k] = p[k]
            items.append((row, p))
    return items


def _run_a6_screen(rows: List[Dict], engine: Engine, *, seed: int = 2026,
                   max_usd: Optional[float] = None, log=print) -> tuple:
    """Run blinded 1-call referee screen (A6) on `rows` with CompleteRXN facts, caching under `<engine.out_dir>/tool2_screen`."""
    if not rows:
        return [], 0.0
    replay = bool(getattr(engine.cfg, "replay", False) or getattr(engine.cfg, "no_llm", False))
    if max_usd is not None and max_usd <= 0.0 and not replay:
        log("a6 screen skipped: USD budget exhausted")
        return [], 0.0
    from rxnet.debate.engine import Tool2

    prev_cache_env = os.environ.get("RXNET_CACHE_DIR")
    t2_dir = os.path.join(engine.out_dir, "tool2_screen")
    try:
        t2 = Tool2(
            t2_dir,
            model=engine.cfg.model,
            effort=engine.cfg.effort,
            max_usd=max_usd,
            replay=replay,
            workers=engine.cfg.workers,
            run_id=f"{os.path.basename(os.path.normpath(engine.out_dir))}_screen_a6",
            include_stoich=True,
            stoich_cache_only=bool(getattr(engine.cfg, "no_llm", False)),
            stoich_cache_path=os.path.join(t2_dir, "stoich_cache.json"),
        )
        verdicts = t2.run(rows, arms=("A6",), seeds=(seed,), log=log)
        return verdicts, float(t2.usd)
    finally:
        if prev_cache_env is None:
            os.environ.pop("RXNET_CACHE_DIR", None)
        else:
            os.environ["RXNET_CACHE_DIR"] = prev_cache_env


def screen_frontier_a6(todo: List[str], res: Dict[str, List[Dict]], engine: Engine, *,
                       seed: int = 2026, max_usd: Optional[float] = None, log=print,
                       runner=None) -> float:
    """Pre-screen sane admitted non-leaf proposals in a frontier batch using blinded referee screen (A6).
    Populates `screen_p_feasible` and `screen_verdict` on screened proposals."""
    items = _collect_screen_candidates(todo, res, engine)
    if not items:
        return 0.0
    rows = [row for row, _p in items]
    fn = runner or _run_a6_screen
    result = fn(rows, engine, seed=seed, max_usd=max_usd, log=log)
    if isinstance(result, tuple) and len(result) == 2:
        verdicts, usd = result
    else:
        verdicts, usd = result, 0.0
    by_id = {str(v.get("row_id")): v for v in (verdicts or [])}
    for row, prop in items:
        v = by_id.get(str(row["row_id"]))
        if v is None:
            continue
        p_feas = v.get("p_feasible")
        prop["screen_p_feasible"] = round(float(p_feas), 4) if p_feas is not None else None
        prop["screen_verdict"] = v.get("verdict")
    return float(usd or 0.0)


def _record(m: str, props: List[Dict], depth: int, engine: Engine, mols: Dict, steps: List[Dict],
            join_threshold: float = 0.5, force: bool = False, debate_stage: str = "posthoc",
            proposer_debate_threshold: float = 0.65, proposer_debate_max_rounds: int = 5, debater=None,
            seed: int = 2026, priority_mode: str = "a6") -> List[tuple]:
    """store every proposal for molecule m as a step; every sane well-formed step with search_priority >=
    join_threshold joins the network (no fixed width, no tag-based slot).
    Returns [(precursor, step)] for the precursors of in-network steps."""
    mols[m]["n_proposals"] = mols[m].get("n_proposals", 0) + len(props) if force else len(props)

    # If mid-round budget exhaustion prevented debate scoring on every non-skip_debate proposal,
    # do not falsely mark the molecule as expanded with zero scored steps.
    if (
        debate_stage in ("score_and_fix", "proposer", "proposer_tiered", "post_verifier_tiered")
        and not force
    ):
        non_skipped = [p for p in props if not p.get("skip_debate")]
        if non_skipped and all(p.get("p_final") is None for p in non_skipped):
            mols[m]["expanded"] = False
            mols[m]["unscored_budget_exhausted"] = True
        else:
            mols[m]["expanded"] = True
    else:
        mols[m]["expanded"] = True

    evaluated = []
    for idx, p_orig in enumerate(props):
        p = dict(p_orig)
        precs = sorted(_canon_set(p.get("reac") or []) - {m})
        problems = _step_sanity_problems(precs, engine)
        trusted = p.get("status") in TRUSTED and p.get("right_product") and not p.get("replaced_by_repair")
        in_full_net = bool(trusted and not problems)
        if p.get("skip_debate") and not in_full_net:
            continue
        if debate_stage == "proposer" and not force and not p.get("_pd_evaluated") and trusted and not problems and debater is not None:
            eq = p.get("balanced_eq") or p.get("rxn") or ""
            row_id = f"step_{len(steps) + idx}_{m}"
            try:
                dres = Engine._call_debater(debater, row_id=row_id, equation=eq, seed=seed,
                                            main_product=m, proposal_rationale=p.get("rationale"),
                                            max_rounds=proposer_debate_max_rounds)
            except Exception as e:
                dres = {"p_feasible": None, "verdict": None, "deciding_argument": f"error: {e!r}", "transcript": []}
            p_feas = dres.get("p_feasible")
            verdict_raw = dres.get("verdict")
            verdict_norm = str(verdict_raw or "").strip().lower()
            passed = bool(p_feas is not None and float(p_feas) >= proposer_debate_threshold
                          and verdict_norm != "infeasible")
            p["_pd_evaluated"] = True
            p["proposer_debate_p_feasible"] = p_feas
            p["proposer_debate_verdict"] = verdict_raw
            p["proposer_debate_deciding_argument"] = dres.get("deciding_argument")
            p["proposer_debate_transcript"] = dres.get("transcript") or []
            p["proposer_debate_rounds_used"] = dres.get("rounds_used", dres.get("rounds"))
            p["proposer_debate_calls"] = dres.get("calls")
            p["proposer_debate_passed"] = passed
            p["gated_by_proposer_debate"] = not passed
        if debate_stage == "score_and_fix" and not force:
            # nothing is gated: every sane well-formed line with a debate score may join (join_threshold decides)
            sane_trusted = bool(trusted and not problems and p.get("p_final") is not None)
        elif debate_stage in ("proposer", "proposer_tiered", "post_verifier_tiered") and not force:
            sane_trusted = bool(trusted and not problems and p.get("proposer_debate_passed", False))
        else:
            sane_trusted = bool(trusted and not problems and not p.get("skip_debate"))
        p["search_priority"] = compute_search_priority(p, priority_mode, debate_stage, engine) if trusted else None
        evaluated.append((idx, p, precs, problems, sane_trusted, in_full_net))

    if force:
        selected_indices = {row[0] for row in evaluated if row[4]}
    else:
        selected_indices = {row[0] for row in evaluated if row[4] and row[1].get("search_priority") is not None
                            and float(row[1]["search_priority"]) >= join_threshold}

    new = []
    model_name = getattr(getattr(engine, "cfg", None), "model", None)
    for idx, p, precs, problems, _sane_trusted, in_full_net in evaluated:
        expand = idx in selected_indices
        if p.get("proposer_families"):
            prop_fams = sorted({str(x) for x in p["proposer_families"] if x})
        else:
            fams = {proposer_family_of(p.get("source") or "llm", model_name)}
            for af in p.get("also_from", []) or []:
                if af:
                    fams.add(proposer_family_of(af, model_name))
            prop_fams = sorted(fams)
        n_prop = int(p.get("n_proposers_agree") or len(prop_fams))
        skel_fams = list(p.get("skeleton_proposer_families") or prop_fams)
        n_skel = int(p.get("n_skeleton_agree") or len(skel_fams))
        llm_calls_seen = list(p.get("llm_calls_seen") or ([int(p["llm_call"])] if p.get("llm_call") else []))
        step = {"id": len(steps), "product": m, "depth": depth, "precursors": precs,
                "reactants": p.get("reac"), "products": p.get("prod"), "rxn": p.get("rxn"),
                "rxn_original": p.get("rxn_original"),
                "balanced_eq": p.get("balanced_eq"),
                "r_coef": p.get("r_coef"), "p_coef": p.get("p_coef"),
                "process": p.get("process"), "rationale": p.get("rationale"), "llm_call": p.get("llm_call"),
                "proposal_id": p.get("proposal_id"), "fixes_id": p.get("fixes_id"),
                "replaced_by_repair": bool(p.get("replaced_by_repair")),
                "fix_attempted": bool(p.get("fix_attempted")), "fixed_by": p.get("fixed_by") or [],
                "fix_of_source": p.get("fix_of_source"), "fix_of_p": p.get("fix_of_p"),
                "repair_of_source": p.get("repair_of_source"),
                "source": p.get("source"), "also_from": p.get("also_from", []),
                "provenance": p.get("provenance") or [],
                "proposer_families": prop_fams,
                "n_proposers_agree": n_prop,
                "n_proposers": n_prop,
                "proposers_agree": prop_fams,
                "skeleton_proposer_families": skel_fams,
                "n_skeleton_agree": n_skel,
                "llm_calls_seen": llm_calls_seen,
                "status": p.get("status"), "reason": p.get("reason"), "class": p.get("cls"),
                "search_priority": p.get("search_priority"),
                "screen_p_feasible": p.get("screen_p_feasible"),
                "screen_verdict": p.get("screen_verdict"),
                "p_final": p.get("p_final"),
                "gate_tier": p.get("gate_tier"),
                "debate_p_feasible": p.get("debate_p_feasible"),
                "early_exit_reason": p.get("early_exit_reason"),
                "skip_debate": bool(p.get("skip_debate")),
                "oversized": bool(p.get("oversized")),
                "advocate_stance": p.get("advocate_stance"),
                "critic_objection_strength": p.get("critic_objection_strength"),
                "intervention_history": p.get("intervention_history"),
                "referee_dossier_summary": p.get("referee_dossier_summary"),
                "rule_match": p.get("rule_match"), "rule_name": p.get("rule_name"),
                "dG_kJ": p.get("dG_kJ"), "thermo": p.get("thermo"),
                "thermo_status": p.get("thermo_status"), "thermo_source": p.get("thermo_source"),
                "energy_class": energy_class(p.get("dG_best_kJ")),
                "dG_best_kJ": p.get("dG_best_kJ"),
                "best_T_K": p.get("best_T_K"), "best_P_bar": p.get("best_P_bar"),
                "uphill_everywhere": is_step_uphill_everywhere(p),
                "score_without_crx": p.get("score_without_crx"),
                "score_with_crx": p.get("score_with_crx"),
                "stoich_signal": p.get("stoich_signal"),
                "consensus_category": p.get("consensus_category"),
                "crb_synrbl_agree": p.get("crb_synrbl_agree"),
                "consensus_matches": p.get("consensus_matches"),
                "contradicts": p.get("contradicts"),
                "ext_balances_where_verifier_did_not": p.get("ext_balances_where_verifier_did_not"),
                "ext_balances_where_v32_did_not": p.get("ext_balances_where_v32_did_not"),
                "ext_balances_equals_input": p.get("ext_balances_equals_input"),
                "ext_balances_added_molecules": p.get("ext_balances_added_molecules"),
                "all_ext_failed": p.get("all_ext_failed"),
                "multi_copy": p.get("multi_copy"),
                "crb_completion": p.get("crb_completion"),
                "crb_ok": p.get("crb_ok"),
                "crb_log_prob": p.get("crb_log_prob"),
                "rb_completion": p.get("rb_completion"),
                "rb_ok": p.get("rb_ok"),
                "synrbl_noRI_completion": p.get("synrbl_noRI_completion"),
                "synrbl_noRI_ok": p.get("synrbl_noRI_ok"),
                "synrbl_RI_completion": p.get("synrbl_RI_completion"),
                "synrbl_RI_ok": p.get("synrbl_RI_ok"),
                "sanity": "; ".join(problems) or None,
                "in_network": bool(expand),
                "in_full_network": bool(in_full_net)}
        if debate_stage in ("proposer", "proposer_tiered", "post_verifier_tiered", "score_and_fix") or p.get("_pd_evaluated"):
            step["proposer_debate_p_feasible"] = p.get("proposer_debate_p_feasible")
            step["proposer_debate_verdict"] = p.get("proposer_debate_verdict")
            step["proposer_debate_deciding_argument"] = p.get("proposer_debate_deciding_argument")
            step["proposer_debate_failure_category"] = p.get("proposer_debate_failure_category")
            step["proposer_debate_transcript"] = p.get("proposer_debate_transcript")
            step["proposer_debate_rounds_used"] = p.get("proposer_debate_rounds_used")
            step["proposer_debate_calls"] = p.get("proposer_debate_calls")
            step["proposer_debate_passed"] = p.get("proposer_debate_passed")
            step["gated_by_proposer_debate"] = bool(p.get("gated_by_proposer_debate", False))
            if p.get("gated_stage") is not None:
                step["gated_stage"] = p.get("gated_stage")
        steps.append(step)
        if not expand:
            continue
        for c in precs:
            if c not in mols:
                leaf = engine.is_leaf(c)
                mols[c] = {"smiles": c, "name": engine.name_of(c), "depth": depth, "leaf": leaf,
                           "leaf_kind": (getattr(engine, "leaf_role", lambda _x: "bought")(c) or "bought") if leaf else None,
                           "expanded": False, "n_proposals": 0}
            else:
                mols[c]["depth"] = min(mols[c]["depth"], depth)
            new.append((c, step))
    return new


def lead_values(target: str, mols: Dict, steps: List[Dict], route_score: str = "weakest") -> Dict[str, float]:
    """How promising it is to expand each molecule: the best path quality on a path from the target to it,
    where each step's quality is its search priority x0.85 for every other open (non-feedstock) precursor that
    step still needs, x0.5 for an isomer of the product, slightly less for big molecules.
    route_score = weakest: a path scores its weakest step (max-min, widest path);
    route_score = product: a path scores the product of its step qualities (cumulative). Both relax to a
    fixed point; cycles are harmless because a value only ever increases and products never exceed 1."""
    product = str(route_score).lower() == "product"
    val = {target: 1.0}
    net_steps = [s for s in steps if s["in_network"]]
    for _ in range(max(20, len(mols))):
        changed = False
        for s in net_steps:
            vp = val.get(s["product"])
            if vp is None:
                continue
            conf = _step_steer_score(s)
            open_precs = [c for c in s["precursors"] if not mols.get(c, {}).get("leaf")]
            for c in open_precs:
                step_q = conf * (0.85 ** (len(open_precs) - 1))
                if _formula(c) == _formula(s["product"]):
                    step_q *= 0.5
                step_q *= max(0.5, 1 - 0.005 * _heavy(c))
                v = vp * step_q if product else min(vp, step_q)
                if v > val.get(c, 0.0) + 1e-9:
                    val[c] = v
                    changed = True
        if not changed:
            break
    return val


def compute_solvable_subgraph(net: Dict, engine: Engine) -> Dict:
    """Exact acyclic O(E) fixed-point AND-OR dynamic programming over molecules and in-network steps.
    Computes solvability from bought feedstocks, best bottleneck/product feasibility, and
    minimum steps to bought feedstocks without exponential route enumeration."""
    mols = net.get("molecules") or {}
    steps = net.get("steps") or []
    tgt = net.get("target")
    # route_score = product: a molecule's value is the best product of step scores over its whole synthesis tree
    # (step p x the value of every precursor); weakest: the best weakest step (bottleneck), as before.
    product = str((net.get("params") or {}).get("route_score", "weakest")).lower() == "product"

    best_ancestors: Dict[str, set] = {}
    for smi, mv in mols.items():
        if mv.get("leaf") or engine.is_leaf(smi):
            mv["leaf"] = True
            mv["solvable_from_bought"] = True
            mv["best_bottleneck_p"] = 1.0
            mv["min_steps_to_bought"] = 0
            best_ancestors[smi] = {smi}
        else:
            mv["solvable_from_bought"] = False
            mv["best_bottleneck_p"] = 0.0
            mv["min_steps_to_bought"] = None

    in_net_steps = [s for s in steps if s.get("in_network")]
    for s in steps:
        s["solvable_from_bought"] = False
        s["step_bottleneck_p"] = None
        s["min_steps_to_bought"] = None

    for _ in range(len(mols) + 5):
        changed = False
        for s in in_net_steps:
            m = s.get("product")
            precs = s.get("precursors") or []
            if not precs or not all(mols.get(c, {}).get("solvable_from_bought") for c in precs):
                continue
            # Forbid target-consuming loops (tgt -> X -> tgt) and any ancestor cycles
            if m != tgt and tgt in precs:
                continue
            if m and any(m in best_ancestors.get(c, {c}) for c in precs):
                continue
            step_p = float(s["p_final"] if s.get("p_final") is not None else (s.get("search_priority") or 0.0))
            if product:
                bn_p = step_p
                for c in precs:
                    bn_p *= float(mols[c]["best_bottleneck_p"])
            else:
                bn_p = min([step_p] + [float(mols[c]["best_bottleneck_p"]) for c in precs])
            bn_round = round(bn_p, 4)
            d_steps = 1 + max([0] + [int(mols[c]["min_steps_to_bought"] or 0) for c in precs])
            if (
                not s.get("solvable_from_bought")
                or s.get("step_bottleneck_p") != bn_round
                or s.get("min_steps_to_bought") != d_steps
            ):
                s["solvable_from_bought"] = True
                s["step_bottleneck_p"] = bn_round
                s["min_steps_to_bought"] = d_steps
                changed = True
            if m in mols and not mols[m].get("leaf"):
                cur_p = float(mols[m].get("best_bottleneck_p") or 0.0)
                cur_d = mols[m].get("min_steps_to_bought")
                if bn_p > cur_p + 1e-9 or (abs(bn_p - cur_p) <= 1e-9 and (cur_d is None or d_steps < cur_d)):
                    mols[m]["solvable_from_bought"] = True
                    mols[m]["best_bottleneck_p"] = bn_round
                    mols[m]["min_steps_to_bought"] = d_steps
                    best_ancestors[m] = {m} | set().union(*(best_ancestors.get(c, {c}) for c in precs))
                    changed = True
        if not changed:
            break

    proposer_counts: Dict[str, int] = {}
    for s in in_net_steps:
        for fam in s.get("proposer_families") or s.get("proposers_agree") or []:
            proposer_counts[fam] = proposer_counts.get(fam, 0) + 1

    full_net_steps = [s for s in steps if s.get("in_full_network", s.get("in_network"))]
    opt_b_full = [s for s in full_net_steps if not s.get("in_network")]
    opt_b_audited = [s for s in steps if s.get("skip_debate")]

    tgt_mol = mols.get(tgt, {})
    target_solvable = bool(tgt_mol.get("solvable_from_bought"))
    summary = {
        "target_solvable": target_solvable,
        "target_best_bottleneck_p": tgt_mol.get("best_bottleneck_p") if target_solvable else 0.0,
        "target_min_steps_to_bought": tgt_mol.get("min_steps_to_bought") if target_solvable else None,
        "n_molecules": len(mols),
        "n_solvable_molecules": sum(1 for v in mols.values() if v.get("solvable_from_bought")),
        "n_in_network_steps": len(in_net_steps),
        "n_full_network_steps": len(full_net_steps),
        "n_option_b_full_network_steps": len(opt_b_full),
        "n_option_b_audited_steps": len(opt_b_audited),
        "n_solvable_steps": sum(1 for s in in_net_steps if s.get("solvable_from_bought")),
        "n_multi_proposer_steps": sum(1 for s in in_net_steps if int(s.get("n_proposers_agree") or 1) >= 2),
        "route_score": "product" if product else "weakest",
        "proposer_counts": dict(sorted(proposer_counts.items())),
    }
    net["graph_summary"] = summary
    return summary


_UNSET = object()


def build_network(target: str, name: str, engine: Engine, max_depth=_UNSET, parallel=_UNSET,
                  max_expansions=_UNSET, log=print, join_threshold=_UNSET, min_lead=_UNSET,
                  search_priority=_UNSET, screen=None, screen_fn=None, max_usd=_UNSET,
                  debate_stage=_UNSET, proposer_debate_threshold=_UNSET,
                  proposer_debate_max_rounds=_UNSET, proposer_debater=None,
                  debater_effort=_UNSET, debater_model=_UNSET, shared_cache=_UNSET,
                  post_join_routes=_UNSET, debate_tier1_accept=_UNSET, debate_tier1_reject=_UNSET,
                  **legacy) -> Dict:
    """Best-first network search. Every round expands the `parallel` open molecules with the best
    lead value. Every sane well-formed step with search_priority >= join_threshold joins the network and its
    open precursors become candidates. Computes exact solvable-subgraph DP and optionally enumerates routes
    when `post_join_routes=True`."""
    from rxnet.config import EFFECTIVE_NAME, load as load_cfg, search_defaults, tool2_defaults
    _d = search_defaults()
    if "max_frontier" in legacy and parallel is _UNSET:
        parallel = legacy.pop("max_frontier")
    for k in ("width", "enough_routes", "strategy", "min_value", "stop_ratio"):
        legacy.pop(k, None)
    fix_threshold = legacy.pop("fix_threshold", _UNSET)   # score_and_fix: debate p at or below which a line is fixed
    route_score = legacy.pop("route_score", _UNSET)       # weakest | product
    if legacy:
        raise TypeError(f"build_network got unexpected arguments {sorted(legacy)}")
    max_depth = _d["max_depth"] if max_depth is _UNSET else max_depth
    max_depth = int(max_depth) if max_depth is not None else None
    parallel = _d["parallel"] if parallel is _UNSET else parallel
    max_expansions = _d["max_expansions"] if max_expansions is _UNSET else max_expansions
    max_expansions = int(max_expansions) if max_expansions is not None else None
    join_threshold = float(_d["join_threshold"] if join_threshold is _UNSET else join_threshold)
    min_lead = float(_d["min_lead"] if min_lead is _UNSET else min_lead)
    priority_mode = str(_d["search_priority"] if search_priority is _UNSET else search_priority).lower()
    if screen is not None:   # legacy alias: screen="a6" maps to A6 priority
        if str(screen).lower() not in VALID_SCREENS:
            raise ValueError(f"screen must be one of {VALID_SCREENS}, got {screen!r}")
        if str(screen).lower() == "a6":
            priority_mode = "a6"
    if priority_mode not in PRIORITY_MODES:
        raise ValueError(f"search_priority must be one of {PRIORITY_MODES}, got {priority_mode!r}")
    debate_stage = _d["debate_stage"] if debate_stage is _UNSET else debate_stage
    proposer_debate_threshold = float(_d["proposer_debate_threshold"] if proposer_debate_threshold is _UNSET
                                      else proposer_debate_threshold)
    proposer_debate_max_rounds = int(_d["proposer_debate_max_rounds"] if proposer_debate_max_rounds is _UNSET
                                     else proposer_debate_max_rounds)
    debate_tier1_accept = float(_d["debate_tier1_accept"] if debate_tier1_accept is _UNSET else debate_tier1_accept)
    debate_tier1_reject = float(_d["debate_tier1_reject"] if debate_tier1_reject is _UNSET else debate_tier1_reject)
    post_join_routes = bool(_d["post_join_routes"] if post_join_routes is _UNSET else post_join_routes)
    fix_threshold = float(_d["fix_threshold"] if fix_threshold is _UNSET else fix_threshold)
    route_score = str(_d["route_score"] if route_score is _UNSET else route_score).lower()
    if route_score not in ("weakest", "product"):
        raise ValueError(f"route_score must be 'weakest' or 'product', got {route_score!r}")
    if max_usd is _UNSET:
        max_usd = engine.cfg.max_usd
    if debate_stage not in ("posthoc", "proposer", "proposer_tiered", "post_verifier_tiered", "score_and_fix", "off"):
        raise ValueError("debate_stage must be 'score_and_fix', 'proposer_tiered', 'post_verifier_tiered', 'posthoc', "
                         f"'proposer', or 'off', got {debate_stage!r}")
    prev_cache_env = os.environ.get("RXNET_CACHE_DIR")
    debater = proposer_debater
    proposer_t2_cfg: Optional[Dict] = None
    if debate_stage in ("proposer", "proposer_tiered", "post_verifier_tiered", "score_and_fix") and debater is None:
        from rxnet.debate.engine import Tool2
        out_dir = getattr(engine, "out_dir", None) or os.path.join(REPO_ROOT, "app_runs", "proposer_debate")
        t2cfg = tool2_defaults()
        eff_doc_t2: Dict = {}
        eng_out = getattr(engine, "out_dir", None)
        if eng_out:
            cands = [os.path.join(eng_out, EFFECTIVE_NAME)]
            parent = os.path.dirname(os.path.normpath(eng_out))
            if os.path.exists(os.path.join(parent, "RUN_MANIFEST.json")):
                cands.append(os.path.join(parent, EFFECTIVE_NAME))
            for cand in cands:
                if os.path.exists(cand):
                    try:
                        import yaml
                        doc = yaml.safe_load(open(cand, encoding="utf-8")) or {}
                        if isinstance(doc.get("tool2"), dict):
                            eff_doc_t2 = doc["tool2"]
                            t2cfg.update(eff_doc_t2)
                    except Exception:
                        pass
                    break
        eff_debater_effort = t2cfg.get("debater_effort") if debater_effort is _UNSET else debater_effort
        eff_debater_model = t2cfg.get("debater_model") if debater_model is _UNSET else debater_model
        if shared_cache is not _UNSET:
            eff_shared_cache = bool(shared_cache)
        elif "share_tool2_cache_across_runs" in eff_doc_t2:
            eff_shared_cache = bool(eff_doc_t2["share_tool2_cache_across_runs"])
        elif "shared_cache" in eff_doc_t2:
            eff_shared_cache = bool(eff_doc_t2["shared_cache"])
        else:
            eff_shared_cache = bool(t2cfg.get("share_tool2_cache_across_runs"))
        proposer_t2_cfg = {
            "debater_effort": eff_debater_effort,
            "debater_model": eff_debater_model,
            "share_tool2_cache_across_runs": eff_shared_cache,
        }
        try:
            debater = Tool2(
                out_dir=out_dir,
                model=engine.cfg.model,
                effort=engine.cfg.effort,
                max_usd=max_usd,
                replay=engine.cfg.replay,
                workers=getattr(engine.cfg, "workers", 10),
                include_stoich=(debate_stage == "post_verifier_tiered"),
                debater_effort=eff_debater_effort,
                debater_model=eff_debater_model,
                shared_cache=eff_shared_cache,
            )
            if getattr(engine, "llm", None) is not None and getattr(engine.llm, "guard", None) is not None:
                l = debater.llm(2026)
                l.guard = engine.llm.guard
        finally:
            if prev_cache_env is None:
                os.environ.pop("RXNET_CACHE_DIR", None)
            else:
                os.environ["RXNET_CACHE_DIR"] = prev_cache_env
    run_screen = priority_mode == "a6" and debate_stage not in ("proposer", "proposer_tiered", "post_verifier_tiered",
                                                                 "score_and_fix")

    tgt = flat(canon(target) or target)
    engine.names.setdefault(tgt, name)
    mols: Dict[str, Dict] = {tgt: {"smiles": tgt, "name": name, "depth": 0, "leaf": False,
                                   "expanded": False, "n_proposals": 0}}
    steps: List[Dict] = []
    expansions, rounds, t0 = 0, 0, time.time()
    screen_usd = 0.0
    stop, stop_kind = "nothing promising left", "natural"

    def spent() -> float:
        g = getattr(getattr(engine, "llm", None), "guard", None)
        notional = float(g.notional_usd) if (g is not None and getattr(g, "count_notional", False)) else 0.0
        return float(engine.usd) + screen_usd + notional

    def remaining_usd() -> Optional[float]:
        if max_usd is None:
            return None
        return max(0.0, float(max_usd) - spent())

    def budget_left() -> bool:
        llm = getattr(engine, "llm", None)
        if llm is not None and getattr(llm, "exhausted", False):
            return False
        if max_usd and spent() >= float(max_usd):
            return False
        return True

    def _propose(todo_list: List[str]) -> Dict[str, List[Dict]]:
        if debate_stage in ("proposer", "proposer_tiered", "post_verifier_tiered", "score_and_fix"):
            import inspect
            sig = inspect.signature(engine.propose_many)
            if "debate_stage" in sig.parameters:
                kw = {
                    "debate_stage": debate_stage,
                    "proposer_debate_threshold": proposer_debate_threshold,
                    "proposer_debate_max_rounds": proposer_debate_max_rounds,
                    "debater": debater,
                }
                if "tier1_accept" in sig.parameters:
                    kw["tier1_accept"] = debate_tier1_accept
                if "tier1_reject" in sig.parameters:
                    kw["tier1_reject"] = debate_tier1_reject
                if "join_threshold" in sig.parameters:
                    kw["join_threshold"] = join_threshold
                if debate_stage == "score_and_fix" and "fix_threshold" in sig.parameters:
                    kw["fix_threshold"] = fix_threshold
                return engine.propose_many(todo_list, **kw)
        return engine.propose_many(todo_list)

    try:
        while True:
            if max_expansions is not None and expansions >= max_expansions:
                stop, stop_kind = f"expansion limit ({max_expansions}) reached", "limit"
                break
            if not budget_left():
                stop, stop_kind = "cost limit reached", "limit"
                break
            val = lead_values(tgt, mols, steps, route_score)
            promising = [m for m, v in mols.items() if not v["expanded"] and not v["leaf"] and val.get(m, 0.0) >= min_lead]
            cands = [m for m in promising if max_depth is None or mols[m]["depth"] < max_depth]
            if not cands:
                if promising and max_depth is not None:
                    stop, stop_kind = f"depth limit ({max_depth}) reached", "limit"
                else:
                    stop, stop_kind = "nothing promising left", "natural"
                break
            cands.sort(key=lambda m: (-round(val.get(m, 0.0), 4), -mols[m]["depth"], _heavy(m)))
            batch_cap = int(parallel) if max_expansions is None else min(int(parallel), max_expansions - expansions)
            todo = cands[: max(1, batch_cap)]
            rounds += 1
            log(f"round {rounds}: expanding {len(todo)} molecule(s) (depth {min(mols[m]['depth'] for m in todo)}-"
                f"{max(mols[m]['depth'] for m in todo)}, lead value {val[todo[0]]:.2f}-{val[todo[-1]]:.2f}): "
                + ", ".join(engine.name_of(m)[:22] for m in todo))
            res = _propose(todo)
            expansions += len(todo)
            if run_screen:
                screen_usd += screen_frontier_a6(todo, res, engine, max_usd=remaining_usd(), log=log, runner=screen_fn)
            for m in todo:
                _record(m, res.get(m, []), mols[m]["depth"] + 1, engine, mols, steps, join_threshold,
                        debate_stage=debate_stage, proposer_debate_threshold=proposer_debate_threshold,
                        proposer_debate_max_rounds=proposer_debate_max_rounds, debater=debater,
                        priority_mode=priority_mode)
    finally:
        if prev_cache_env is None:
            os.environ.pop("RXNET_CACHE_DIR", None)
        else:
            os.environ["RXNET_CACHE_DIR"] = prev_cache_env
    log(f"search stopped: {stop} ({expansions} expansions, {rounds} rounds, deepest molecule at depth "
        f"{max(v['depth'] for v in mols.values())})")
    gated_steps = [s for s in steps if s.get("gated_by_proposer_debate")]
    params = {"strategy": "best_first", "max_depth": max_depth, "parallel": parallel,
              "max_expansions": max_expansions, "max_usd": max_usd, "join_threshold": join_threshold,
              "min_lead": min_lead, "search_priority": priority_mode,
              "thresholds_note": (load_cfg().get("search") or {}).get("thresholds_note"),
              "debate_stage": debate_stage,
              "debate_tier1_accept": debate_tier1_accept,
              "debate_tier1_reject": debate_tier1_reject,
              "proposer_debate_threshold": proposer_debate_threshold,
              "proposer_debate_max_rounds": proposer_debate_max_rounds,
              "post_join_routes": post_join_routes,
              "fix_threshold": fix_threshold, "route_score": route_score,
              "engine": engine.cfg.to_dict()}
    if proposer_t2_cfg is not None:
        params["tool2"] = proposer_t2_cfg
    net = {"target": tgt, "target_name": name, "molecules": mols, "steps": steps,
           "params": params,
           "bought_list": _bought_list_rows(engine),
           "gated_by_proposer_debate": len(gated_steps),
           "gated_by_proposer_debate_steps": gated_steps,
           "expansions": expansions, "rounds": rounds, "stop_reason": stop, "stop_kind": stop_kind,
           "seconds": round(time.time() - t0, 1), "usd": round(engine.usd + screen_usd, 6),
           "screen_usd": round(screen_usd, 6),
           # recorded price of answers replayed from the cache (what a fresh run would have paid on top of `usd`)
           "notional_usd": round(float(getattr(getattr(getattr(engine, "llm", None), "guard", None),
                                               "notional_usd", 0.0) or 0.0), 6)}
    compute_solvable_subgraph(net, engine)
    net["routes"] = enumerate_routes(net, engine) if post_join_routes else []
    return net


# ----------------------------------------------------------------------------- routes

def enumerate_routes(net: Dict, engine: Engine, beam: Optional[int] = None, max_routes: Optional[int] = None) -> List[Dict]:
    """Routes = choose one in-network step for the target and, recursively, for every non-leaf
    precursor that was expanded. Beam-limited (best `beam` sub-routes per molecule; beam and max_routes from
    rxnet.yaml). Routes are ordered by the product of search priorities; final ranking and labels come
    from debate scoring."""
    from rxnet.config import get
    beam = int(get("search.beam")) if beam is None else beam
    max_routes = int(get("search.max_routes")) if max_routes is None else max_routes
    steps = [s for s in net["steps"] if s["in_network"]]
    by_product: Dict[str, List[Dict]] = {}
    for s in steps:
        by_product.setdefault(s["product"], []).append(s)
    mols = net["molecules"]

    def score(r):
        return (r["open"] == 0, r["conf"], r["prom"], -len(r["steps"]))

    def leafy(mol: str) -> bool:
        return engine.is_leaf(mol) or bool(mols.get(mol, {}).get("leaf"))

    def combine(s: Dict, combo) -> Optional[Dict]:
        """route = step s + one sub-route per precursor; None if it would make a molecule twice by different
        steps (one plant, one way to make each intermediate) or make the product inside its own sub-route."""
        made = {s["product"]: s["id"]}
        for c in combo:
            for m, sid in c["made"].items():
                if made.get(m, sid) != sid:
                    return None
                made[m] = sid
        conf = float(s.get("search_priority") or 0.0)
        prom = conf
        r = {"steps": [s["id"]], "conf": conf, "prom": prom, "weak": conf, "open": 0, "leaves": [], "made": made}
        for c in combo:
            r["steps"] += [x for x in c["steps"] if x not in r["steps"]]
            r["conf"] *= c["conf"]
            r["prom"] *= c["prom"]
            r["weak"] = min(r["weak"], c["weak"])
            r["open"] += c["open"]
            r["leaves"] += c["leaves"]
        return r

    OPEN = lambda m: {"steps": [], "conf": 1.0, "prom": 1.0, "weak": 1.0, "open": 1, "leaves": [m], "made": {}}
    LEAF = lambda m: {"steps": [], "conf": 1.0, "prom": 1.0, "weak": 1.0, "open": 0, "leaves": [m], "made": {}}
    alts: Dict[str, List[Dict]] = {}

    def get(m: str) -> List[Dict]:
        if leafy(m):
            return [LEAF(m)]
        return alts.get(m) or [OPEN(m)]

    def build(mol: str, s: Dict) -> List[Dict]:
        if mol in s["precursors"]:
            return []
        out = []
        for combo in itertools.islice(itertools.product(*[get(c) for c in s["precursors"]]), 200):
            if any(mol in c["made"] for c in combo):  # the product made inside its own sub-route: a cycle
                continue
            r = combine(s, combo)
            if r is not None:
                out.append(r)
        return out

    # best `beam` sub-routes per molecule by fixed-point iteration (each pass can add one more level), so the
    # result does not depend on the order molecules are visited and cycles are excluded route by route
    param_depth = (net.get("params") or {}).get("max_depth")
    max_passes = max(int(param_depth) if param_depth is not None else 0, max_depth_of(net), 10) + 2
    for _ in range(max_passes):
        changed = False
        for mol, ss in by_product.items():
            cand = [r for s in ss for r in build(mol, s)]
            cand.sort(key=score, reverse=True)
            cand = cand[:beam]
            sig = [tuple(r["steps"]) for r in cand]
            if sig != [tuple(r["steps"]) for r in alts.get(mol, [])]:
                alts[mol] = cand
                changed = True
        if not changed:
            break

    def sub(mol: str, stack: frozenset = frozenset()) -> List[Dict]:
        return get(mol)

    raw = list(get(net["target"]))
    # widen at the top: all target steps x their best sub-routes
    top = []
    for s in by_product.get(net["target"], []):
        if net["target"] in s["precursors"]:
            continue
        for combo in itertools.islice(itertools.product(*[get(c) for c in s["precursors"]]), 400):
            if any(net["target"] in c["made"] for c in combo):
                continue
            r = combine(s, combo)
            if r is not None:
                top.append(r)
    allr, seen = [], set()
    for r in sorted(top + raw, key=score, reverse=True):
        key = tuple(sorted(r["steps"]))
        if not key or key in seen:
            continue
        seen.add(key)
        allr.append(r)
    by_id = {s["id"]: s for s in net["steps"]}
    routes = []
    for r in allr:  # a shared intermediate (e.g. CO needed twice) is made by one step, counted once
        uniq = list(dict.fromkeys(r["steps"]))
        if len(uniq) != len(r["steps"]):
            r["steps"] = uniq
            cs = [float(by_id[x].get("search_priority") or 0.0) for x in uniq]
            r["conf"], r["prom"], r["weak"] = math.prod(cs), math.prod(cs), min(cs)
    allr.sort(key=score, reverse=True)
    keep = allr[:max_routes]
    for s in net.get("steps", []):
        if "uphill_everywhere" not in s:
            s["uphill_everywhere"] = is_step_uphill_everywhere(s)

    for i, r in enumerate(keep, 1):
        st = [by_id[x] for x in r["steps"]]
        solved = r["open"] == 0
        dgs = [s.get("dG_best_kJ") if s.get("dG_best_kJ") is not None else s.get("dG_kJ") for s in st]
        dgs_num = [float(x) for x in dgs if x is not None]
        n_props_list = [int(s.get("n_proposers_agree") or 1) for s in st]
        known_dgs = [float(s["dG_best_kJ"]) for s in st if s.get("dG_best_kJ") is not None]
        needs_energy = any(is_step_uphill_everywhere(s) for s in st)
        n_unknown = sum(1 for s in st if is_step_thermo_unknown(s))
        routes.append({
            "rank": i, "steps": r["steps"], "n_steps": len(st), "solved": solved,
            "open_leaves": sorted({l for l in r["leaves"] if not leafy(l)}),
            "feedstocks": sorted({l for l in r["leaves"] if leafy(l)}),
            "route_priority_product": round(r["conf"], 4), "weakest_step_priority": round(r["weak"], 4),
            # filled from post-hoc debate after the search; until then the search priorities
            "route_confidence": round(r["conf"], 4), "weakest_step_confidence": round(r["weak"], 4),
            "all_rule_supported": all(s.get("rule_match") for s in st),
            "discovery_candidate": False,   # set after debate + literature lookup
            "judge_invalid_steps": sum((x.get("judge") or {}).get("verdict") == "invalid" for x in st),
            "needs_energy_input": needs_energy,
            "max_dG_best_kJ": round(max(known_dgs), 1) if known_dgs else None,
            "n_thermo_unknown": n_unknown,
            "evidence_profile": {
                "min_proposers_agree": min(n_props_list) if n_props_list else 0,
                "mean_proposers_agree": round(sum(n_props_list) / len(n_props_list), 2) if n_props_list else 0.0,
                "worst_dG_best_kJ": round(max(dgs_num), 1) if dgs_num else None,
                "any_needs_energy_input": any(is_step_uphill_everywhere(s) for s in st),
            },
        })
    return routes


# ----------------------------------------------------------------------------- literature check

def literature_check(net: Dict, engine: Engine, max_steps: int = 12, log=print) -> int:
    """Literature stamp (rxnet.literature: PubChem names -> Europe PMC / Crossref, cached) for the steps
    of the solved routes, best routes first. Adds step["literature"] =
    {status: literature-exact | literature-similar | type-only | none-found, top source}. Offline -> skipped.
    Information only: it never changes a score."""
    by_id = {s["id"]: s for s in net["steps"]}
    order = []
    for r in [r for r in net["routes"] if r["solved"]]:
        for sid in r["steps"]:
            if sid not in order:
                order.append(sid)
    if not order:
        return 0
    try:
        from rxnet import literature as source_stamp
    except Exception as e:
        log(f"literature check skipped: {e!r}")
        return 0
    if not getattr(source_stamp, "_RXNET_TEST", False):
        try:  # quick connectivity probe, so an offline run does not crawl through retries
            import urllib.request
            urllib.request.urlopen("https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=ethanol&format=json&pageSize=1",
                                   timeout=6).read(100)
        except Exception as e:
            log(f"literature check skipped (no connection to Europe PMC: {e!r})")
            return 0
    done = 0
    for sid in order[:max_steps]:
        st = by_id[sid]
        try:
            res = source_stamp.stamp({
                "product_smiles": st["product"], "product_name": engine.name_of(st["product"]),
                "reactant_smiles": st["precursors"],
                "reactant_names": [engine.name_of(x) for x in st["precursors"]],
                "process": st.get("process") or ""})
        except Exception as e:
            log(f"literature check stopped (offline?): {e!r}")
            break
        src = (res.get("sources") or [{}])[0]
        st["literature"] = check_relevance(st, {"status": res.get("status"), "title": src.get("title"), "doi": src.get("doi"),
                                                "year": src.get("year"), "url": src.get("url"), "match": src.get("match")}, engine)
        done += 1
        log(f"  literature: {engine.name_of(st['product'])[:30]} via {st.get('process', '')[:40]} -> {res.get('status')}")
    for r in net["routes"]:
        lits = [by_id[x].get("literature", {}).get("status") for x in r["steps"]]
        r["literature"] = lits
        r["novel_and_unpublished"] = bool(lits) and all(l == "none-found" for l in lits if l)
    return done


_GENERIC_NAMES = {"water", "oxygen", "hydrogen", "carbon monoxide", "carbon dioxide", "ammonia", "nitrogen",
                  "hydrogen chloride", "hydrochloric acid", "nitric acid", "sulfuric acid"}


def check_relevance(st: Dict, lit: Dict, engine: Engine) -> Dict:
    """The lookup ranks by keyword search; a hit counts only if the paper's title names the product or a
    non-generic precursor. Otherwise the status becomes 'weak-match' (shown, but not evidence)."""
    if not lit or lit.get("status") not in ("literature-exact", "literature-similar") or not lit.get("title"):
        return lit
    title = lit["title"].lower()
    names = [engine.name_of(st["product"])] + [engine.name_of(x) for x in st.get("precursors") or []]
    names = [n.lower() for n in names if n and len(n) >= 4 and n.lower() not in _GENERIC_NAMES
             and not any(ch in n for ch in "=#[]()")]
    hit = [n for n in names if n in title]
    lit = dict(lit, names_in_title=hit)
    product = names[0] if names and names[0] == engine.name_of(st["product"]).lower() else None
    # a hit is evidence only if the title names the product, or at least two of the chemicals; one shared
    # reactant ("methane") matches papers about other reactions of it
    if not ((product and product in hit) or len(hit) >= 2):
        lit["status_raw"] = lit["status"]
        lit["status"] = "weak-match"
    return lit


# ----------------------------------------------------------------------------- outputs

def _bought_list_rows(engine: Engine) -> List[Dict[str, str]]:
    """The bought list this run used: printed at the top of every report."""
    stock = getattr(engine, "stock", None)
    items = getattr(stock, "items", None)
    if not isinstance(items, dict):
        return []
    roles = getattr(stock, "roles", {})
    return [{"name": n, "smiles": smi, "role": roles.get(smi, "feedstock")} for smi, n in items.items()]


def bought_list_lines(net: Dict) -> List[str]:
    rows = net.get("bought_list") or []
    feed = [f"{r['name']} (`{r['smiles']}`)" for r in rows if r.get("role") != "co-reagent"]
    co = [f"{r['name']} (`{r['smiles']}`)" for r in rows if r.get("role") == "co-reagent"]
    stock = (net.get("params", {}).get("engine") or {}).get("stock", "?")
    return [f"## Bought list ({len(rows)} molecules; stock `{stock}` + co-reagents of `stocks/bought.csv`)", "",
            f"- feedstocks ({len(feed)}): " + ", ".join(feed),
            f"- co-reagents ({len(co)}): " + ", ".join(co), ""]


def write_outputs(net: Dict, out_dir: str, engine: Engine) -> Dict[str, str]:
    """Write the final output set without post-hoc debate (`rxnet.search.outputs.write_final`). Network runs normally go
    through `rxnet.search.outputs.finalize_network`."""
    from .outputs import write_final
    return write_final(net, out_dir, engine, getattr(engine, "az_dropped", None))


def route_text(s: Dict, engine: Engine) -> str:
    from .outputs import route_text as _rt
    return _rt(s, engine.name_of)


def report_md(net: Dict, engine: Engine) -> str:
    """Render report.md via `rxnet.search.outputs.report_md`."""
    from .outputs import report_md as _report
    return _report(net, engine.name_of)


def draw(net: Dict, engine: Engine, path: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import networkx as nx
    steps = [s for s in net["steps"] if s["in_network"]]
    if not steps:
        return
    mols = net["molecules"]
    deepest = max_depth_of(net) + 1
    G = nx.DiGraph()

    def add_mol(m):
        if m not in G:
            if m == net["target"]:
                layer = 0
            elif engine.is_leaf(m):
                layer = 2 * deepest  # all feedstocks in one column on the far left
            else:
                layer = 2 * mols.get(m, {}).get("depth", deepest)
            G.add_node(m, kind="mol", layer=layer)

    for s in steps:
        r = ("rxn", s["id"])
        G.add_node(r, kind="rxn", layer=2 * s["depth"] - 1, conf=s.get("search_priority") or 0.0)
        add_mol(s["product"])
        G.add_edge(r, s["product"])
        for c in s["precursors"]:
            add_mol(c)
            G.add_edge(c, r)
    pos = nx.multipartite_layout(G, subset_key="layer", align="vertical", scale=2.0)
    for n in pos:
        pos[n][0] = -pos[n][0]  # target on the right, feedstocks on the left
    fig, ax = plt.subplots(figsize=(14, 8))
    mol_nodes = [n for n in G if G.nodes[n]["kind"] == "mol"]
    rxn_nodes = [n for n in G if G.nodes[n]["kind"] == "rxn"]
    colors = ["#f2b134" if n == net["target"] else "#7bc47f" if engine.is_leaf(n) else "#6fa8dc" for n in mol_nodes]
    nx.draw_networkx_nodes(G, pos, nodelist=mol_nodes, node_color=colors, node_size=500, ax=ax)
    nx.draw_networkx_nodes(G, pos, nodelist=rxn_nodes, node_color=[plt.cm.RdYlGn(G.nodes[n]["conf"]) for n in rxn_nodes],
                           node_size=60, node_shape="s", ax=ax)
    nx.draw_networkx_edges(G, pos, arrows=True, arrowsize=8, width=0.7, alpha=0.6, ax=ax)
    nx.draw_networkx_labels(G, pos, labels={n: engine.name_of(n)[:18] for n in mol_nodes}, font_size=7, ax=ax)
    ax.set_title(f"{net['target_name']}: feedstocks (green) -> intermediates (blue) -> target (gold); "
                 f"squares = reactions coloured by search priority", fontsize=9)
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def max_depth_of(net: Dict) -> int:
    return max([m["depth"] for m in net["molecules"].values()] + [0])


def _opt_int_arg(v):
    if v is None or str(v).strip().lower() in ("", "none", "null", "unlimited"):
        return None
    return int(v)


def main():
    """Standalone network run. Every option left out takes its value from rxnet.yaml."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target", required=True, help="name (used in the prompt and the report)")
    ap.add_argument("--smiles", required=True)
    ap.add_argument("--depth", type=_opt_int_arg, default=_UNSET)
    ap.add_argument("--parallel", type=int, default=None, help="open molecules expanded per round")
    ap.add_argument("--join-threshold", type=float, default=None)
    ap.add_argument("--min-lead", type=float, default=None)
    ap.add_argument("--max-expansions", type=_opt_int_arg, default=_UNSET)
    ap.add_argument("--stock", default=None, help="narrow | wide | ch4_co2 | renewable | csv path (+ co-reagents)")
    ap.add_argument("--system", default=None, help="system prompt file (default: proposer.system_prompt)")
    ap.add_argument("--hints", choices=["on", "off", "auto"], default="auto")
    ap.add_argument("--no-repair", action="store_true")
    ap.add_argument("--aizynth", choices=["off", "raw", "reranked", "filtered"], default=None,
                    help="default: aizynth.mode in rxnet.yaml; filtered = deprecated name of reranked")
    ap.add_argument("--model", default=None)
    ap.add_argument("--max-usd", type=float, default=None)
    ap.add_argument("--replay", action="store_true")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--search-priority", choices=list(PRIORITY_MODES), default=None)
    ap.add_argument("--validate", choices=["off", "a6", "a3"], default=None, help="Post-hoc debate mode (default: post_debate.mode)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    kw = {k: v for k, v in (("model", a.model), ("aizynth", a.aizynth), ("workers", a.workers),
                            ("max_usd", a.max_usd), ("stock", a.stock)) if v is not None}
    cfg = EngineConfig(replay=a.replay, **kw)
    if a.no_repair:
        cfg.repair = False
    if a.system:
        cfg.system_prompt = a.system
    if a.hints != "auto":
        cfg.hints = a.hints == "on"
    eng = Engine(cfg, a.out, names={canon(a.smiles): a.target})
    search = {k: v for k, v in (("parallel", a.parallel), ("join_threshold", a.join_threshold),
                                ("min_lead", a.min_lead), ("search_priority", a.search_priority)) if v is not None}
    if a.depth is not _UNSET:
        search["max_depth"] = a.depth
    if a.max_expansions is not _UNSET:
        search["max_expansions"] = a.max_expansions
    net = build_network(a.smiles, a.target, eng, **search)
    from .outputs import finalize_network
    fin = finalize_network(net, a.out, eng, mode=a.validate)
    net, paths = fin["net"], fin["paths"]
    solved = [r for r in net["routes"] if r["solved"]]
    gs = net.get("graph_summary") or {}
    if net["routes"]:
        print(f"{a.target}: {len(net['steps'])} steps, {len(net['routes'])} routes, {len(solved)} solved, "
              f"{net['usd']:.4f} USD")
    else:
        print(f"{a.target}: {len(net['steps'])} steps ({gs.get('n_in_network_steps', 0)} in network, "
              f"{gs.get('n_solvable_steps', 0)} solvable), target_solvable={gs.get('target_solvable')}, "
              f"best_p={gs.get('target_best_bottleneck_p')}, {net['usd']:.4f} USD")
    print(json.dumps(paths, indent=1))


if __name__ == "__main__":
    main()
