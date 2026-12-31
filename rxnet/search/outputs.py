"""The one final output set of a network run, written by finalize_network.

finalize_network(net, out_dir, engine):
  1. network_raw.json            the network before post-hoc debate / finalization (audit file only)
  2. Optional post-hoc debate / literature + route labels when enabled
  3. network.json, steps.csv, nodes.csv, edges.csv, (routes.csv when routes non-empty),
     report.md, network.png, rxnet_<target>.xlsx + rxnet_effective.yaml
"""
from __future__ import annotations

import copy
import csv
import json
import os
import re
import time
from typing import Dict, List, Optional

from rxnet import labels as LB

REACTION_COLS = [
    "id", "proposal id", "molecule", "equation", "source", "proposer families", "n proposers agree",
    "skeleton agree", "status", "reason", "CompleteRXN signal", "dG_298 (kJ/mol)", "dG_best (kJ/mol)",
    "dG_best T (K)", "dG_best P (bar)", "energy class", "gate tier", "skip debate", "screen p", "p final",
    "search priority", "verdict", "deciding argument", "failure category", "early exit reason",
    "advocate stance", "DORAnet rule match (info)", "in network", "in full network", "solvable from bought",
]
NODE_COLS = [
    "smiles", "name", "depth", "leaf", "leaf kind", "expanded", "n proposals",
    "solvable from bought", "best route p", "min steps to bought",
]
EDGE_COLS = [
    "step id", "product smiles", "product name", "precursor smiles", "precursor name",
    "equation", "proposer families", "n proposers agree", "p final", "gate tier",
    "energy class", "solvable from bought",
]
ROUTE_COLS = ["rank", "label", "weakest-step p", "number of steps", "feedstocks", "needs energy input",
              "discovery candidate", "route p product (secondary)", "solved", "open leaves", "route"]


def _slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(s).lower()).strip("_")[:40] or "target"


def route_text(s: Dict, name_of) -> str:
    lhs = " + ".join(name_of(x) for x in (s.get("precursors") or []))
    return f"{lhs} -> {name_of(s['product'])} [{s.get('process') or s.get('source')}]"


def _step_p_final(s: Dict) -> Optional[float]:
    for k in ("p_final", "p_feasible", "proposer_debate_p_feasible"):
        if s.get(k) is not None:
            return float(s[k])
    return None


def reaction_rows(net: Dict, name_of, az_dropped: Optional[List[Dict]] = None) -> List[Dict]:
    """One row per reaction: every proposal of the network + AiZynthFinder proposals not used."""
    rows = []
    for s in net.get("steps", []):
        fams = s.get("proposer_families") or s.get("proposers_agree") or []
        n_prop = s.get("n_proposers_agree") if s.get("n_proposers_agree") is not None else len(fams)
        p_final = _step_p_final(s)
        verdict = s.get("proposer_debate_verdict") or s.get("tool2_verdict") or s.get("screen_verdict")
        deciding = s.get("proposer_debate_deciding_argument") or s.get("tool2_deciding_argument")
        fail_cat = s.get("proposer_debate_failure_category") or s.get("tool2_failure_category")
        rows.append({
            "id": s.get("id"),
            "proposal id": s.get("proposal_id"),
            "molecule": name_of(s["product"]),
            "equation": s.get("balanced_eq") or s.get("rxn"),
            "source": LB.source_display(s),
            "proposer families": ", ".join(fams),
            "n proposers agree": n_prop,
            "skeleton agree": s.get("n_skeleton_agree"),
            "status": LB.step_status_display(s),
            "reason": s.get("reason"),
            "CompleteRXN signal": s.get("stoich_signal"),
            "dG_298 (kJ/mol)": s.get("dG_kJ"),
            "dG_best (kJ/mol)": s.get("dG_best_kJ"),
            "dG_best T (K)": s.get("best_T_K"),
            "dG_best P (bar)": s.get("best_P_bar"),
            "energy class": s.get("energy_class") or "unknown",
            "gate tier": s.get("gate_tier") or s.get("tool2_arm_display") or "",
            "skip debate": bool(s.get("skip_debate")),
            "screen p": s.get("screen_p_feasible"),
            "p final": p_final,
            "search priority": s.get("search_priority"),
            "verdict": verdict,
            "deciding argument": deciding,
            "failure category": fail_cat,
            "early exit reason": s.get("early_exit_reason"),
            "advocate stance": s.get("advocate_stance"),
            "DORAnet rule match (info)": (s.get("rule_name") or "yes") if s.get("rule_match") else "no",
            "in network": bool(s.get("in_network")),
            "in full network": bool(s.get("in_full_network", s.get("in_network"))),
            "solvable from bought": bool(s.get("solvable_from_bought")),
        })
    for i, d in enumerate(az_dropped or [], 1):
        precs = d.get("precursors")
        raw_precs = d.get("raw_precursors")
        tgt = d.get("target_smiles") or d.get("target") or ""
        if d.get("rxn"):
            eq = str(d["rxn"])
        else:
            has_none = isinstance(precs, (list, tuple)) and any(p is None for p in precs)
            src_precs = raw_precs if (has_none and raw_precs) else (precs if precs is not None else (raw_precs or []))
            if isinstance(src_precs, str):
                lhs = src_precs
            else:
                lhs = ".".join(str(p) if p is not None else "<unparsable>" for p in src_precs)
            eq = f"{lhs}>>{tgt}"
        reasons = "; ".join(str(x) for x in (d.get("reasons") or []) if x is not None)
        rows.append({
            "id": f"AZ-not-used-{i}",
            "molecule": d.get("target"),
            "equation": eq,
            "source": "AiZynthFinder",
            "proposer families": "aizynth",
            "n proposers agree": 1,
            "status": "not used",
            "reason": reasons + (f" (policy rank {d.get('policy_rank')})" if d.get("policy_rank") else ""),
            "in network": False,
            "solvable from bought": False,
        })
    return rows


def nodes_rows(net: Dict, name_of) -> List[Dict]:
    """One row per molecule node in the reaction network graph."""
    mols = net.get("molecules") or {}
    items = sorted(mols.items(), key=lambda kv: (int((kv[1] or {}).get("depth") or 0), str(name_of(kv[0]))))
    out: List[Dict] = []
    for smi, v in items:
        v = v or {}
        out.append({
            "smiles": smi,
            "name": v.get("name") or name_of(smi),
            "depth": v.get("depth"),
            "leaf": bool(v.get("leaf")),
            "leaf kind": v.get("leaf_kind") or "",
            "expanded": bool(v.get("expanded")),
            "n proposals": v.get("n_proposals", 0),
            "solvable from bought": bool(v.get("solvable_from_bought")),
            "best route p": v.get("best_bottleneck_p"),
            "min steps to bought": v.get("min_steps_to_bought"),
        })
    return out


def edges_rows(net: Dict, name_of) -> List[Dict]:
    """One row per (precursor -> step -> product) edge among in-network steps."""
    out: List[Dict] = []
    for s in net.get("steps", []):
        if not s.get("in_network"):
            continue
        fams = s.get("proposer_families") or s.get("proposers_agree") or []
        n_prop = s.get("n_proposers_agree") if s.get("n_proposers_agree") is not None else len(fams)
        p_final = _step_p_final(s)
        prod = s.get("product") or ""
        for pre in s.get("precursors") or []:
            out.append({
                "step id": s.get("id"),
                "product smiles": prod,
                "product name": name_of(prod),
                "precursor smiles": pre,
                "precursor name": name_of(pre),
                "equation": s.get("balanced_eq") or s.get("rxn"),
                "proposer families": ", ".join(fams),
                "n proposers agree": n_prop,
                "p final": p_final,
                "gate tier": s.get("gate_tier") or "",
                "energy class": s.get("energy_class") or "unknown",
                "solvable from bought": bool(s.get("solvable_from_bought")),
            })
    return out


def full_network_payload(net: Dict, engine) -> Dict:
    """Secondary 'Full-Out Reaction Network': every stoichiometrically valid, sane step
    (including balanced oversized-precursor steps that skip the LLM debate)."""
    name_of = engine.name_of
    mols = copy.deepcopy(net.get("molecules") or {})
    full_steps = [
        copy.deepcopy(s)
        for s in (net.get("steps") or [])
        if s.get("in_full_network", s.get("in_network"))
    ]
    for s in full_steps:
        depth = int(s.get("depth") or 1)
        for pre in s.get("precursors") or []:
            if pre not in mols:
                leaf = bool(engine.is_leaf(pre))
                mols[pre] = {
                    "smiles": pre,
                    "name": name_of(pre),
                    "depth": depth,
                    "leaf": leaf,
                    "leaf_kind": (getattr(engine, "leaf_role", lambda _x: "bought")(pre) or "bought") if leaf else None,
                    "expanded": False,
                    "n_proposals": 0,
                    "solvable_from_bought": leaf,
                    "best_bottleneck_p": 1.0 if leaf else 0.0,
                    "min_steps_to_bought": 0 if leaf else None,
                    "option_b_only": bool(s.get("skip_debate")),
                }
    proposer_counts: Dict[str, int] = {}
    for s in full_steps:
        for fam in s.get("proposer_families") or s.get("proposers_agree") or []:
            proposer_counts[fam] = proposer_counts.get(fam, 0) + 1
    return {
        "target": net.get("target"),
        "target_name": net.get("target_name"),
        "molecules": mols,
        "steps": full_steps,
        "summary": {
            "n_molecules": len(mols),
            "n_option_b_only_molecules": sum(1 for v in mols.values() if v.get("option_b_only")),
            "n_full_network_steps": len(full_steps),
            "n_primary_in_network_steps": sum(1 for s in full_steps if s.get("in_network")),
            "n_option_b_only_steps": sum(1 for s in full_steps if s.get("skip_debate") and not s.get("in_network")),
            "proposer_counts": dict(sorted(proposer_counts.items())),
        },
    }


def full_nodes_rows(full_net: Dict, name_of) -> List[Dict]:
    """One row per molecule node in the secondary full-out reaction network."""
    return nodes_rows({"molecules": full_net.get("molecules") or {}}, name_of)


def full_edges_rows(full_net: Dict, name_of) -> List[Dict]:
    """One row per (precursor -> step -> product) edge in the secondary full-out reaction network."""
    out: List[Dict] = []
    for s in full_net.get("steps", []):
        fams = s.get("proposer_families") or s.get("proposers_agree") or []
        n_prop = s.get("n_proposers_agree") if s.get("n_proposers_agree") is not None else len(fams)
        p_final = _step_p_final(s)
        prod = s.get("product") or ""
        for pre in s.get("precursors") or []:
            out.append({
                "step id": s.get("id"),
                "product smiles": prod,
                "product name": name_of(prod),
                "precursor smiles": pre,
                "precursor name": name_of(pre),
                "equation": s.get("balanced_eq") or s.get("rxn"),
                "proposer families": ", ".join(fams),
                "n proposers agree": n_prop,
                "p final": p_final,
                "gate tier": s.get("gate_tier") or "",
                "energy class": s.get("energy_class") or "unknown",
                "solvable from bought": bool(s.get("solvable_from_bought")),
            })
    return out


def route_rows(net: Dict, name_of) -> List[Dict]:
    by_id = {s["id"]: s for s in net.get("steps", [])}
    out = []
    for r in net.get("routes", []):
        out.append({"rank": r.get("rank"), "label": r.get("route_label") or LB.UNCERTAIN,
                    "weakest-step p": r.get("weakest_step_p"), "number of steps": r.get("n_steps"),
                    "feedstocks": "; ".join(name_of(x) for x in r.get("feedstocks", [])),
                    "needs energy input": bool(r.get("needs_energy_input")),
                    "discovery candidate": bool(r.get("discovery_candidate")),
                    "route p product (secondary)": r.get("route_confidence_product"), "solved": bool(r.get("solved")),
                    "open leaves": "; ".join(name_of(x) for x in r.get("open_leaves", [])),
                    "route": " || ".join(route_text(by_id[x], name_of) for x in r.get("steps", []) if x in by_id)})
    return out


def status_counts(net: Dict) -> Dict[str, int]:
    c: Dict[str, int] = {}
    for s in net.get("steps", []):
        k = LB.step_status_display(s)
        c[k] = c.get(k, 0) + 1
    return c


def cost_usd(net: Dict) -> Dict[str, float]:
    t1 = float(net.get("usd") or 0.0)
    t2 = float((net.get("tool2_validation") or {}).get("usd") or 0.0)
    return {"search (proposers + gate)": round(t1, 6), "post-hoc debate": round(t2, 6), "total": round(t1 + t2, 6)}


def _flatten(d, prefix=""):
    for k, v in (d or {}).items():
        key = f"{prefix}.{k}" if prefix else str(k)
        if isinstance(v, dict):
            yield from _flatten(v, key)
        else:
            yield key, v


def settings_rows(net: Dict, effective_cfg: Dict) -> List[Dict]:
    from rxnet.chem import sha256_text_normalised
    rows = [{"section": "config", "key": k, "value": json.dumps(v) if isinstance(v, (list, dict)) else v}
            for k, v in _flatten({k: v for k, v in effective_cfg.items() if not k.startswith("_")})]
    eng = (net.get("params") or {}).get("engine") or {}
    rows.append({"section": "run", "key": "model", "value": eng.get("model")})
    t2 = net.get("tool2_validation") or {}
    rows.append({"section": "run", "key": "post-hoc debate arm", "value": LB.arm_display(t2.get("arm")) if t2.get("arm") else "not run"})
    rows.append({"section": "run", "key": "post-hoc debate seeds", "value": json.dumps(t2.get("seeds") or [])})
    sp = eng.get("system_prompt")
    if sp:
        from rxnet.config import abspath
        try:
            rows.append({"section": "prompt hashes", "key": f"system prompt {sp}", "value": sha256_text_normalised(abspath(sp))})
        except Exception:
            pass
    for k, v in (t2.get("prompts_sha256") or {}).items():
        rows.append({"section": "prompt hashes", "key": f"post-hoc debate {k}", "value": v})
    for b in net.get("bought_list") or []:
        rows.append({"section": "bought list", "key": f"{b['name']} ({b['role']})", "value": b["smiles"]})
    rows.append({"section": "notes", "key": "DORAnet rule match", "value": "hints make matches more likely; not evidence"})
    return rows


def summary_rows(net: Dict, seconds: float) -> List[Dict]:
    rows = [{"item": "target", "value": f"{net.get('target_name')} ({net.get('target')})"}]
    rows += [{"item": f"reactions: {k}", "value": v} for k, v in sorted(status_counts(net).items())]
    gs = net.get("graph_summary") or {}
    if gs:
        rows.append({"item": "target solvable from bought", "value": bool(gs.get("target_solvable"))})
        rows.append({"item": f"target {LB.route_score_label(gs)}", "value": gs.get("target_best_bottleneck_p")})
        rows.append({"item": "target min steps to bought", "value": gs.get("target_min_steps_to_bought")})
        rows.append({"item": "molecules (all / solvable)", "value": f"{gs.get('n_molecules', 0)} / {gs.get('n_solvable_molecules', 0)}"})
        rows.append({"item": "in-network steps (all / solvable)", "value": f"{gs.get('n_in_network_steps', 0)} / {gs.get('n_solvable_steps', 0)}"})
        if gs.get("n_full_network_steps") is not None:
            rows.append({"item": "full-out network steps (incl. oversized)", "value": gs.get("n_full_network_steps", 0)})
            rows.append({"item": "oversized steps (in full-out / audited)", "value": f"{gs.get('n_option_b_full_network_steps', 0)} / {gs.get('n_option_b_audited_steps', 0)}"})
        rows.append({"item": "multi-proposer steps (2+)", "value": gs.get("n_multi_proposer_steps", 0)})
    routes = net.get("routes", [])
    if routes:
        solved = [r for r in routes if r.get("solved")]
        rows.append({"item": "routes (all / solved)", "value": f"{len(routes)} / {len(solved)}"})
        for lb in LB.ROUTE_LABELS:
            rows.append({"item": f"solved routes: {lb}", "value": sum(r.get("route_label") == lb for r in solved)})
        rows.append({"item": "discovery candidates", "value": sum(bool(r.get("discovery_candidate")) for r in solved)})
    rows.append({"item": "stop reason", "value": net.get("stop_reason")})
    rows.append({"item": "stopped by", "value": "a safety limit" if net.get("stop_kind") == "limit" else "nothing promising left"})
    rows.append({"item": "expansions / rounds", "value": f"{net.get('expansions')} / {net.get('rounds')}"})
    for k, v in cost_usd(net).items():
        rows.append({"item": f"cost USD: {k}", "value": v})
    rows.append({"item": "run time (s)", "value": round(seconds, 1)})
    return rows


def report_md(net: Dict, name_of, effective_cfg: Optional[Dict] = None, seconds: Optional[float] = None) -> str:
    """report.md: settings, bought list, stop reason, cost and time first; then Graph Summary & Solvable
    Subgraph (or routes when post_join_routes=True), then reaction counts."""
    from .network import bought_list_lines
    p, t2 = net.get("params") or {}, net.get("tool2_validation") or {}
    eng = p.get("engine") or {}
    by_id = {s["id"]: s for s in net["steps"]}
    routes = net.get("routes") or []
    solved = [r for r in routes if r.get("solved")]
    gs = net.get("graph_summary") or {}
    cost = cost_usd(net)
    secs = seconds if seconds is not None else float(net.get("seconds") or 0.0)
    d_lim = p.get("max_depth") if p.get("max_depth") is not None else "unlimited"
    e_lim = p.get("max_expansions") if p.get("max_expansions") is not None else "unlimited"
    L = [f"# Reaction network: {net['target_name']} (`{net['target']}`)", "",
         "## Settings, stop reason, cost", "",
         f"- model `{eng.get('model')}` (effort {eng.get('effort')}), system prompt `{eng.get('system_prompt')}`, "
         f"{eng.get('calls_per_molecule')} LLM call(s) of k = {eng.get('k')} per molecule, hints {'on' if eng.get('hints') else 'off'}, "
         f"repair {'on' if eng.get('repair') else 'off'}, DORAnet {eng.get('doranet', 'on')}, AiZynthFinder {eng.get('aizynth')}, "
         f"IBM RXN {eng.get('ibmrxn', 'on')}, RetroChimera {eng.get('retrochimera', 'on')}, ReactionT5 {eng.get('reactiont5', 'on')}, "
         f"CompleteRXN {eng.get('completerxn')}, well-formedness check",
         f"- search: priority {p.get('search_priority')}, join threshold {p.get('join_threshold')}, min lead "
         f"{p.get('min_lead')} ({p.get('thresholds_note')}), {p.get('parallel')} molecules per round, limits: depth "
         f"{d_lim}, {e_lim} expansions, {p.get('max_usd')} USD; debate stage {p.get('debate_stage')}",
         f"- post-hoc debate: {LB.arm_display(t2.get('arm')) if t2.get('arm') else 'not run'}, seeds {t2.get('seeds') or []}, "
         f"judge scope {t2.get('judge_scope', '-') if t2.get('arm') else '-'}",
         f"- **stopped:** {net.get('stop_reason')} "
         f"({'a safety limit' if net.get('stop_kind') == 'limit' else 'nothing promising left'}); "
         f"{net.get('expansions')} expansions in {net.get('rounds')} rounds",
         f"- **cost:** {cost['total']:.4f} USD (search {cost['search (proposers + gate)']:.4f}, post-hoc debate {cost['post-hoc debate']:.4f}); "
         f"**time:** {secs:.0f} s",
         f"- molecules {len(net['molecules'])}, reactions {len(net['steps'])}, "
         f"in-network steps {gs.get('n_in_network_steps', sum(1 for s in net['steps'] if s.get('in_network')))}, "
         f"solvable steps {gs.get('n_solvable_steps', 0)}, routes {len(routes)}, solved {len(solved)}", "",
         *bought_list_lines(net)]

    if routes:
        for lb in LB.ROUTE_LABELS:
            rs = [r for r in solved if r.get("route_label") == lb]
            L += [f"## {lb.capitalize()} routes ({len(rs)})", ""]
            if not rs:
                L += ["(none)", ""]
            for r in rs[:15]:
                flags = ", ".join(x for x in ((LB.NEEDS_ENERGY_INPUT if r.get("needs_energy_input") else ""),
                                              (LB.DISCOVERY_CANDIDATE if r.get("discovery_candidate") else "")) if x)
                wp = r.get("weakest_step_p")
                L.append(f"**Route {r['rank']}**: {r['n_steps']} step(s), weakest-step p "
                         f"{wp if wp is not None else 'n/a'}{'; ' + flags if flags else ''}; feedstocks: "
                         f"{', '.join(name_of(x) for x in r['feedstocks'])}")
                for sid in reversed(r["steps"]):
                    s = by_id[sid]
                    pf = f", A3 p {s['p_feasible']:.2f} ± {s.get('p_spread') or 0:.2f}" if s.get("p_feasible") is not None else ""
                    L.append(f"  1. {route_text(s, name_of)} — {LB.step_status_display(s)}{pf}, "
                             f"{s.get('energy_class') or 'energy unknown'}, literature: {s.get('literature_status') or LB.LIT_NOT_CHECKED}"
                             + (f", matches DORAnet rule {s['rule_name']} (info)" if s.get("rule_match") else ""))
                L.append("")
    else:
        L += ["## Graph Summary & Solvable Subgraph", ""]
        solv_txt = "YES" if gs.get("target_solvable") else "NO"
        bn_p = gs.get("target_best_bottleneck_p")
        min_d = gs.get("target_min_steps_to_bought")
        L += [
            f"- **Target solvable from bought list:** {solv_txt}"
            + (f" ({LB.route_score_label(gs)} = {float(bn_p):.2f}, min steps = {min_d})" if gs.get("target_solvable") and bn_p is not None else ""),
            f"- **Molecules:** {gs.get('n_molecules', len(net['molecules']))} total, {gs.get('n_solvable_molecules', 0)} solvable",
            f"- **In-network steps:** {gs.get('n_in_network_steps', 0)} total, {gs.get('n_solvable_steps', 0)} solvable, "
            f"{gs.get('n_multi_proposer_steps', 0)} multi-proposer (2+)",
            f"- **Full-out network (incl. balanced oversized steps):** {gs.get('n_full_network_steps', gs.get('n_in_network_steps', 0))} total steps "
            f"({gs.get('n_option_b_full_network_steps', 0)} oversized balanced steps; {gs.get('n_option_b_audited_steps', 0)} oversized audited)",
        ]
        pc = gs.get("proposer_counts") or {}
        if pc:
            L.append("- **Proposer breakdown (in-network steps):** " + ", ".join(f"{k}: {v}" for k, v in sorted(pc.items())))
        L.append("")

        in_net = [s for s in net.get("steps", []) if s.get("in_network")]

        def _step_rank_key(s: Dict):
            pf = _step_p_final(s)
            if pf is None:
                pf = float(s.get("search_priority") or 0.0)
            return (-int(bool(s.get("solvable_from_bought"))), -pf, -int(s.get("n_proposers_agree") or 1), int(s.get("id") or 0))

        tgt_steps = sorted([s for s in in_net if s.get("product") == net.get("target")], key=_step_rank_key)
        L += [f"### Top target disconnections ({len(tgt_steps)})", ""]
        if not tgt_steps:
            L += ["(none)", ""]
        for s in tgt_steps[:15]:
            pf = _step_p_final(s)
            p_str = f"{pf:.2f}" if pf is not None else "n/a"
            fams = ", ".join(s.get("proposer_families") or s.get("proposers_agree") or []) or LB.source_display(s)
            sol_tag = "solvable" if s.get("solvable_from_bought") else "open"
            tier = s.get("gate_tier") or "-"
            arg = (s.get("proposer_debate_deciding_argument") or s.get("tool2_deciding_argument") or "").strip()
            L.append(f"- **Step {s.get('id')}** ({sol_tag}, p={p_str}, {tier}, proposers={s.get('n_proposers_agree', 1)} [{fams}]): "
                     f"{route_text(s, name_of)} — {LB.step_status_display(s)}, {s.get('energy_class') or 'energy unknown'}"
                     + (f" — {arg[:160]}" if arg else ""))
        L.append("")

        solv_steps = sorted([s for s in in_net if s.get("solvable_from_bought")], key=_step_rank_key)
        L += [f"### Top solvable steps ({len(solv_steps)})", ""]
        if not solv_steps:
            L += ["(none)", ""]
        for s in solv_steps[:20]:
            pf = _step_p_final(s)
            p_str = f"{pf:.2f}" if pf is not None else "n/a"
            fams = ", ".join(s.get("proposer_families") or s.get("proposers_agree") or []) or LB.source_display(s)
            tier = s.get("gate_tier") or "-"
            L.append(f"- **Step {s.get('id')}** (p={p_str}, bn={s.get('step_bottleneck_p')}, {tier}, "
                     f"proposers={s.get('n_proposers_agree', 1)} [{fams}]): "
                     f"{route_text(s, name_of)} — {s.get('energy_class') or 'energy unknown'}")
        L.append("")

    L += ["## Reactions by status", ""] + [f"- {k}: {v}" for k, v in sorted(status_counts(net).items())] + [""]
    L += ["## Notes", "", LB.report_notes((net.get("params") or {}).get("debate_stage")), ""]
    return "\n".join(L) + "\n"


def effective_config_for(net: Dict, engine) -> Dict:
    from rxnet import config as RC
    params = dict(net.get("params") or {})
    base_t2 = dict(params.get("tool2") or {})
    t2 = net.get("tool2_validation") or {}
    tool2: Dict[str, object] = {}
    if base_t2:
        for k in ("debater_effort", "debater_model", "share_tool2_cache_across_runs"):
            if base_t2.get(k) is not None:
                tool2[k] = base_t2[k]
        if "shared_cache" in base_t2 and "share_tool2_cache_across_runs" not in tool2 and base_t2["shared_cache"] is not None:
            tool2["share_tool2_cache_across_runs"] = bool(base_t2["shared_cache"])
    mode = t2.get("mode")
    tool2["mode"] = mode if mode is not None else "off"
    if t2.get("seeds"):
        tool2["seeds"] = list(t2["seeds"])
    if t2.get("judge_scope") is not None:
        tool2["judge_scope"] = t2["judge_scope"]
    if t2.get("debater_effort") is not None:
        tool2["debater_effort"] = t2["debater_effort"]
    if t2.get("debater_model") is not None:
        tool2["debater_model"] = t2["debater_model"]
    if t2.get("shared_cache") is not None:
        tool2["share_tool2_cache_across_runs"] = bool(t2["shared_cache"])
    elif t2.get("share_tool2_cache_across_runs") is not None:
        tool2["share_tool2_cache_across_runs"] = bool(t2["share_tool2_cache_across_runs"])
    eng_cfg = dict(params.get("engine") or {})
    if not eng_cfg and engine is not None and hasattr(engine, "cfg"):
        eng_cfg = engine.cfg.to_dict()
    ov = RC.overrides_from_run(eng_cfg, params, tool2)
    if params.get("max_usd") is not None:
        ov["limits.max_usd_network"] = params["max_usd"]
    ver = params.get("verifier_version") or eng_cfg.get("verifier_version") or getattr(
        getattr(engine, "cfg", None), "verifier_version", None
    )
    if ver is not None:
        ov["verifier_version"] = ver
    return RC.effective(ov)


def write_raw(net: Dict, out_dir: str) -> str:
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "network_raw.json")
    json.dump(net, open(path, "w", encoding="utf-8"), indent=1, default=str)
    return path


def _write_csv(path: str, cols: List[str], rows: List[Dict]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def write_final(net: Dict, out_dir: str, engine, az_dropped: Optional[List[Dict]] = None,
                seconds: Optional[float] = None) -> Dict[str, str]:
    """The final output set: network.json, steps.csv, nodes.csv, edges.csv, (routes.csv if non-empty),
    report.md, network.png, rxnet_<target>.xlsx."""
    from rxnet import config as RC
    from .excel import write_workbook
    from .network import draw
    os.makedirs(out_dir, exist_ok=True)
    name_of = engine.name_of
    secs = float(seconds if seconds is not None else net.get("seconds") or 0.0)
    cfg = effective_config_for(net, engine)
    paths = {
        "network": os.path.join(out_dir, "network.json"),
        "full_network": os.path.join(out_dir, "full_network.json"),
        "steps": os.path.join(out_dir, "steps.csv"),
        "nodes": os.path.join(out_dir, "nodes.csv"),
        "edges": os.path.join(out_dir, "edges.csv"),
        "full_nodes": os.path.join(out_dir, "full_network_nodes.csv"),
        "full_edges": os.path.join(out_dir, "full_network_edges.csv"),
        "report": os.path.join(out_dir, "report.md"),
        "figure": os.path.join(out_dir, "network.png"),
        "excel": os.path.join(out_dir, f"rxnet_{_slug(net.get('target_name') or net.get('target'))}.xlsx"),
    }
    try:
        paths["config"] = RC.write_effective(out_dir, cfg)
    except Exception as e:   # recorded, never fatal
        net.setdefault("warnings", []).append(f"effective config not written: {e!r}")
    with open(paths["network"], "w", encoding="utf-8") as f:
        json.dump(net, f, indent=1, default=str)
    full_net = full_network_payload(net, engine)
    with open(paths["full_network"], "w", encoding="utf-8") as f:
        json.dump(full_net, f, indent=1, default=str)
    rx = reaction_rows(net, name_of, az_dropped)
    nr = nodes_rows(net, name_of)
    er = edges_rows(net, name_of)
    rr = route_rows(net, name_of)
    _write_csv(paths["steps"], REACTION_COLS, rx)
    _write_csv(paths["nodes"], NODE_COLS, nr)
    _write_csv(paths["edges"], EDGE_COLS, er)
    _write_csv(paths["full_nodes"], NODE_COLS, full_nodes_rows(full_net, name_of))
    _write_csv(paths["full_edges"], EDGE_COLS, full_edges_rows(full_net, name_of))
    if net.get("routes"):
        paths["routes"] = os.path.join(out_dir, "routes.csv")
        _write_csv(paths["routes"], ROUTE_COLS, rr)
    open(paths["report"], "w", encoding="utf-8").write(report_md(net, name_of, cfg, secs))
    try:
        draw(net, engine, paths["figure"])
    except Exception as e:   # a figure must never break a run
        paths["figure"] = f"(figure failed: {e!r})"
    write_workbook(
        paths["excel"], rr, ROUTE_COLS, rx, REACTION_COLS,
        settings_rows(net, cfg), summary_rows(net, secs),
        nodes=nr, node_cols=NODE_COLS,
    )
    return paths


def finalize_network(net: Dict, out_dir: str, engine, *, mode: Optional[str] = None, seeds=None,
                     max_usd: Optional[float] = None, debater_effort: Optional[str] = None,
                     judge_scope: Optional[str] = None, shared_cache: Optional[bool] = None,
                     debater_model: Optional[str] = None, stoich_cache_only: bool = False,
                     literature_source=None, log=print) -> Dict:
    """network_raw.json -> optional post-hoc debate + literature + labels -> final output set. Returns {"net", "paths", "tool2"}."""
    t0 = time.time()
    paths = {"raw": write_raw(net, out_dir)}
    from rxnet.config import load as load_cfg, tool2_defaults
    t2cfg = tool2_defaults()
    eff_mode = (mode if mode is not None else t2cfg["mode"] or "off").strip().lower()
    lit_check = bool((load_cfg().get("literature") or {}).get("check", False))

    if eff_mode == "off" and not lit_check:
        final = copy.deepcopy(net)
        for s in final.get("steps", []):
            s.setdefault("literature_status", LB.LIT_NOT_CHECKED)
        if final.get("routes"):
            from rxnet.debate.scoring import label_routes
            label_routes(final)
        final["tool2_validation"] = {
            "mode": "off",
            "arm": None,
            "arm_display": LB.arm_display(None),
            "seeds": [],
            "usd": 0.0,
            "failed_calls": 0,
            "judged": 0,
            "unreadable": 0,
            "judge_scope": judge_scope if judge_scope is not None else t2cfg.get("judge_scope", "routes"),
            "debater_effort": debater_effort,
            "debater_model": debater_model,
            "shared_cache": bool(t2cfg.get("share_tool2_cache_across_runs", True) if shared_cache is None else shared_cache),
            "prompts_sha256": {},
        }
        res = {
            "mode": "off", "arm": None, "seeds": [], "judged": 0, "unreadable": 0,
            "usd": 0.0, "failed_calls": 0, "sidecar_path": None,
        }
    else:
        from rxnet.debate.scoring import validate_network
        cfg = engine.cfg
        res_full = validate_network(
            net, out_dir, mode=mode, seeds=seeds, max_usd=max_usd if max_usd is not None else cfg.max_usd,
            model=cfg.model, effort=cfg.effort, debater_effort=debater_effort, judge_scope=judge_scope,
            shared_cache=shared_cache, debater_model=debater_model, replay=bool(cfg.replay),
            workers=max(1, int(getattr(cfg, "workers", 8))), stoich_cache_only=stoich_cache_only,
            literature_source=literature_source, log=log,
        )
        final = res_full["net_validated"]
        if res_full.get("sidecar_path"):
            paths["tool2"] = res_full["sidecar_path"]
        res = {k: v for k, v in res_full.items() if k != "net_validated"}

    seconds = float(net.get("seconds") or 0.0) + (time.time() - t0)
    final["seconds_total"] = round(seconds, 1)
    paths.update(write_final(final, out_dir, engine, getattr(engine, "az_dropped", None), seconds))
    return {"net": final, "paths": paths, "tool2": res}



def _get_step_evidence(step: Dict, base_dir: Optional[str] = None, use_curated_reviews: bool = False) -> str:
    judge = step.get("judge") or step.get("judge_review") or {}
    if str(judge.get("verdict") or step.get("judge_verdict") or "").strip().lower() == "invalid":
        return "judged invalid"
    if str(judge.get("known") or "").strip().lower() in ("published", "industrial", "known", "literature"):
        return "published"
    lit = step.get("literature") or step.get("source_stamp") or {}
    lit_status = str(lit.get("status") or "").strip().lower()
    if lit_status in ("literature-exact", "literature-similar"):
        return "published"
    if lit.get("doi") and lit_status not in ("weak-match", "none-found", "type-only"):
        return "published"
    doc_status = str(step.get("doc_status") or "").strip().lower()
    if doc_status in ("documented-exact", "documented-abstract") or step.get("top_doi") or step.get("evidence_tier") == "published":
        return "published"
    return "unverified"
