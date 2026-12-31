"""
rxnet: reaction networks for bulk chemicals, from a target back to bought feedstocks.

  Interactive menu:
    python -m rxnet

  Commands:
    python -m rxnet explore  "phenol"             one-step disconnections across active proposers
    python -m rxnet network  "styrene" --depth 3  multi-step reaction network -> graph, report, figure
    python -m rxnet routes   app_runs\\<run_dir>  enumerate routes from an existing network.json
    python -m rxnet runs                          browse saved runs
    python -m rxnet doctor                        check environment, API key & all 6 proposers
    python -m rxnet selftest [--quick] [--gpt]    run every tool once, live, on ethyl acetate (free without --gpt)

  Defaults come from rxnet.yaml; CLI flags override them for a single run.
"""
from __future__ import annotations

import argparse
import datetime
import glob
import importlib.metadata
import importlib.util
import json
import os
import re
import subprocess
import sys
import time

try:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass
try:
    from rdkit import RDLogger
    RDLogger.DisableLog("rdApp.*")
except Exception:
    pass

APP = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(APP)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
RUNS = os.path.join(REPO_ROOT, "app_runs")
SETTINGS = os.path.join(REPO_ROOT, "app_runs", "settings.json")
PROMPTS = os.path.join(APP, "prompts")

# The CLI prints plain text. These names are kept empty so the format strings below stay readable
# and colour can be put back in one place if it is ever wanted.
R0 = B = D = CO = EM = CY = YE = RE = GR = GY = WH = PU = BG_G = BG_Y = BG_R = BG_B = BG_M = ""

# No defaults live here: every setting comes from rxnet.yaml (rxnet.config.cli_defaults).


# ----------------------------------------------------------------------------- plain-text output helpers

def _glyphs() -> dict:
    return {"arrow": "->", "bullet": "*", "check": "OK", "times": "x", "mul": "x"}


def _box(title: str, lines: list, width: int = 80, border_col: str = "", title_col: str = "") -> None:
    """A titled block of lines. `None` in `lines` is a blank separator line."""
    print()
    if title:
        print(title)
        print("-" * len(title))
    for ln in lines:
        print("" if ln is None else f"  {ln}")


def _pill(label: str, active: bool = True, accent: str = "") -> str:
    return label


def banner() -> None:
    print("\nrxnet: reaction networks for bulk chemicals, from a target back to bought feedstocks.")


# ----------------------------------------------------------------------------- settings

def load_settings() -> dict:
    """The settings of this session, built from rxnet.yaml only."""
    from rxnet.config import cli_defaults
    return cli_defaults()


def save_settings(s: dict) -> None:
    """Changes from the settings menu apply to this session only; edit rxnet.yaml to change the defaults."""
    return None


def prompt_path(choice: str) -> str:
    from rxnet.proposers.engine import resolve_system_prompt
    return resolve_system_prompt(choice)


def engine_config(s: dict, kind: str = "network"):
    """EngineConfig for this session: rxnet.yaml defaults, with the values the user changed in `s`."""
    from rxnet.proposers.engine import EngineConfig
    usd = s.get("max_usd_depth1") if kind == "depth1" else s.get("max_usd")
    kw = {}
    for k in ("doranet", "ibmrxn", "retrochimera", "reactiont5"):
        if s.get(k) is not None:
            kw[k] = s[k]
    for k in ("doranet_k", "doranet_max_per_class", "ibmrxn_k", "retrochimera_k", "reactiont5_k", "calls_per_molecule"):
        if s.get(k) is not None:
            kw[k] = int(s[k])
    cfg = EngineConfig(
        model=s["model"],
        k=int(s["k"]),
        aizynth=s["aizynth"],
        stock=s["stock"],
        max_usd=float(usd) if usd not in (None, "") else None,
        replay=bool(s["replay"]),
        **kw,
    )
    cfg.system_prompt = prompt_path(s["prompt"])
    if s.get("hints") in ("on", "off"):
        cfg.hints = s["hints"] == "on"
    if s.get("repair") in ("on", "off"):
        cfg.repair = s["repair"] == "on"
    return cfg


# ----------------------------------------------------------------------------- helpers

def ask(label, default, vtype=str):
    try:
        v = input(f"  > {label} {GY}[{default}]{R0}: ").strip()
    except (EOFError, KeyboardInterrupt):
        print(f"\n{YE}Aborted.{R0}")
        sys.exit(0)
    if not v:
        return default
    try:
        return vtype(v)
    except Exception:
        return default


def badge(status, replaced_by_repair=False):
    """Well-formedness badge with display names from rxnet.labels."""
    from rxnet import labels as LB
    st = str(status or "").lower()
    name = LB.status_display(st, replaced_by_repair)
    if replaced_by_repair:
        return f"{BG_B} {name.upper()} {R0}"
    if LB.is_well_formed(st):
        return f"{BG_G} {LB.WELL_FORMED_BADGE} {R0} {GY}{name}{R0}"
    if st == "unverified":
        return f"{BG_Y} {name.upper()} {R0}"
    if st == "rejected":
        return f"{BG_R} {name.upper()} {R0}"
    return f"{BG_B} {name.upper() or '?'} {R0}"


def source_col(p):
    """Formatted proposer origin label from rxnet.labels."""
    from rxnet import labels as LB
    return GY + LB.source_display(p) + R0


def _record_run_ledger(out, set_name, note="", model=None):
    """Record run spend in COST_LEDGER.csv when run dir exists; skip real ledger writes under pytest unless mocked/redirected."""
    if not out or not os.path.isdir(out):
        return None
    from rxnet import ledger as cost_ledger
    if "pytest" in sys.modules:
        real_runs = os.path.normcase(os.path.abspath(os.path.join(REPO_ROOT, "runs_final")))
        cur_runs = os.path.normcase(os.path.abspath(cost_ledger.RUNS_FINAL))
        rec_is_real = getattr(cost_ledger.record_run, "__module__", "") == "rxnet.ledger"
        add_is_real = getattr(cost_ledger.add, "__module__", "") == "rxnet.ledger"
        if rec_is_real and add_is_real and cur_runs == real_runs:
            return None
        if cur_runs != real_runs and rec_is_real:
            return cost_ledger.record_run(out, set_name, note=note, model=model, out_root=cost_ledger.RUNS_FINAL)
    return cost_ledger.record_run(out, set_name, note=note, model=model)


def pct(x):
    return f"{100 * x:4.0f}%" if isinstance(x, (int, float)) else " n/a"


def slug(s):
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")[:40] or "target"


def new_run_dir(kind, name):
    d = os.path.join(RUNS, f"{datetime.datetime.now():%Y%m%d_%H%M%S}_{kind}_{slug(name)}")
    os.makedirs(d, exist_ok=True)
    return d


def resolve(text: str):
    """(name, smiles): accepts a SMILES or a name (local lists first, then PubChem/OPSIN)."""
    from rdkit import Chem
    from rxnet.chem import canon
    t = text.strip()
    m = Chem.MolFromSmiles(t) if t else None
    if m is not None and " " not in t and not (t.isalpha() and t.islower()):
        return t, Chem.MolToSmiles(m)
    low = t.lower()
    import csv
    for f in glob.glob(os.path.join(REPO_ROOT, "stocks", "*.csv")):
        try:
            with open(f, encoding="utf-8") as fh:
                for r in csv.DictReader(fh):
                    if (r.get("name") or "").lower() == low and r.get("smiles"):
                        return t, canon(r["smiles"])
        except Exception:
            pass
    from rxnet.names import resolve as rt
    r = rt(t)
    if r.get("status") == "resolved" and r.get("smiles"):
        return t, canon(r["smiles"])
    if r.get("status") == "ambiguous":
        cands = ", ".join(f"{c.get('iupac') or c.get('name')} [{c.get('smiles')}]" for c in (r.get("candidates") or [])[:4])
        raise ValueError(f"'{t}' is ambiguous: {cands}. Type the SMILES instead.")
    raise ValueError(f"could not resolve '{t}'. Type the SMILES instead.")


def _priority_label(s):
    """What actually orders the search: tiered debate p, single-stage proposer debate p, or search_priority."""
    stage = str(s.get("debate_stage"))
    if stage in ("proposer_tiered", "post_verifier_tiered"):
        kind = "proposer-stage tiered debate" if stage == "proposer_tiered" else "post-verifier tiered debate"
        return (f"{kind} (accept {s.get('debate_tier1_accept', 0.82)}, "
                f"reject {s.get('debate_tier1_reject', 0.35)}, join {s.get('join_threshold', 0.72)})")
    if stage == "proposer":
        return f"proposer debate (gate {s.get('proposer_debate_threshold')})"
    return str(s.get("search_priority", "a6"))


def show_config(s, cfg):
    g = _glyphs()
    mul = g["mul"]
    calls = getattr(cfg, "calls_per_molecule", s.get("calls_per_molecule", 2))
    effort = getattr(cfg, "effort", "medium")
    prompt_rel = os.path.relpath(cfg.system_prompt, REPO_ROOT)
    hints_txt = f"{GR}on{R0}" if cfg.hints else f"{GY}off{R0}"
    repair_txt = f"{GR}on{R0}" if cfg.repair else f"{GY}off{R0}"

    llm_on = not getattr(cfg, "no_llm", False)
    dn_on = getattr(cfg, "doranet", "on") == "on"
    az_mode = str(getattr(cfg, "aizynth", "off"))
    az_on = az_mode != "off"
    ibm_on = getattr(cfg, "ibmrxn", "on") == "on"
    rc_on = getattr(cfg, "retrochimera", "on") == "on"
    rt5_on = getattr(cfg, "reactiont5", "on") == "on"

    row1_pills = " ".join([
        _pill(f"LLM {'ON' if llm_on else 'OFF'}", llm_on, BG_G),
        _pill(f"DORAnet {'ON' if dn_on else 'OFF'}", dn_on, BG_G),
        _pill(f"AiZynth {az_mode}" if az_on else "AiZynth OFF", az_on, BG_B),
    ])
    row2_pills = " ".join([
        _pill(f"IBM RXN {'ON' if ibm_on else 'OFF'}", ibm_on, BG_G),
        _pill(f"RetroChimera {'ON' if rc_on else 'OFF'}", rc_on, BG_G),
        _pill(f"ReactionT5 {'ON' if rt5_on else 'OFF'}", rt5_on, BG_G),
    ])

    stage = s.get("debate_stage", "proposer_tiered")
    acc = s.get("debate_tier1_accept", 0.82)
    rej = s.get("debate_tier1_reject", 0.35)
    join_t = s.get("join_threshold", 0.72)
    min_lead = s.get("min_lead", 0.05)
    depth_txt = str(s.get("depth")) if s.get("depth") is not None else "unlimited"
    exp_txt = str(s.get("max_expansions")) if s.get("max_expansions") is not None else "unlimited"
    usd_txt = f"{YE}${cfg.max_usd:.2f}{R0}" if cfg.max_usd is not None else f"{GY}unlimited{R0}"
    mode_txt = f"{YE}REPLAY (cache only, free){R0}" if cfg.replay else f"{GR}LIVE{R0}"

    lines = [
        f"{B}Model{R0}      {CY}{cfg.model}{R0} {GY}({effort}){R0}  {B}Calls:{R0} {calls} {mul} k={cfg.k}  "
        f"{B}Hints:{R0} {hints_txt}  {B}Repair:{R0} {repair_txt}",
        f"{B}Prompt{R0}     {GY}{prompt_rel}{R0}",
        f"{B}Proposers{R0}  {row1_pills}",
        f"           {row2_pills}",
        *([f"{B}Debate{R0}     {CY}{stage}{R0} {GY}scores every line, never gates (clear at >= {acc} / <= {rej}){R0}",
           f"           {B}Fix:{R0} {GY}p <= {s.get('fix_threshold', 0.35)}{R0}  {B}Join:{R0} {GY}p >= {join_t}{R0}  "
           f"{B}Route score:{R0} {GY}{s.get('route_score', 'product')}{R0}  {B}min_lead:{R0} {GY}{min_lead}{R0}  "
           f"{B}Repair:{R0} {GY}{getattr(cfg, 'repair_scope', 'llm')} proposers{R0}"]
          if stage == "score_and_fix" else
          [f"{B}Gate{R0}       {B}debate_stage:{R0} {CY}{stage}{R0} {GY}(accept {acc} | reject {rej} | join {join_t} | min_lead {min_lead}){R0}",
           f"           {B}search_priority:{R0} {GY}{_priority_label(s)}{R0}"]),
        f"{B}Search{R0}     {B}Stock:{R0} {cfg.stock}  {B}Depth:{R0} {depth_txt}  {B}Expansions:{R0} {exp_txt}  {B}Parallel:{R0} {s.get('parallel', 10)}",
        f"{B}Budget{R0}     {B}Ultimate Cap:{R0} {usd_txt}  {B}Mode:{R0} {mode_txt}",
    ]
    _box("Active Configuration", lines, width=80, border_col=CO, title_col=CY)


# ----------------------------------------------------------------------------- explore (depth 1)

def write_session_config(out, s, cfg, kind="network"):
    """The effective configuration of this run (rxnet.yaml + this session's changes) into the run folder."""
    from rxnet import config as RC
    search = {k: s[k_] for k, k_ in (("max_depth", "depth"), ("parallel", "parallel"),
                                       ("max_expansions", "max_expansions"), ("join_threshold", "join_threshold"),
                                       ("min_lead", "min_lead"), ("search_priority", "search_priority"),
                                       ("debate_stage", "debate_stage"),
                                       ("debate_tier1_accept", "debate_tier1_accept"),
                                       ("debate_tier1_reject", "debate_tier1_reject"),
                                       ("proposer_debate_max_rounds", "proposer_debate_max_rounds"),
                                       ("post_join_routes", "post_join_routes")) if k_ in s}
    post_val = {"mode": s.get("validate"), "judge_scope": s.get("judge_scope"), "debater_effort": s.get("debater_effort"),
                "share_tool2_cache_across_runs": s.get("shared_tool2_cache")}
    o = RC.overrides_from_run(cfg.to_dict(), search, post_val, max_usd_key="limits.ultimate_budget_usd")
    return RC.write_effective(out, RC.effective(o), extra={"kind": kind, "replay": bool(s.get("replay"))})


def cmd_explore(target_text, s):
    from rxnet import labels as LB
    from rxnet.proposers.engine import Engine
    g = _glyphs()
    name, smi = resolve(target_text)
    cfg = engine_config(s, kind="depth1")
    out = new_run_dir("explore", name)
    try:
        write_session_config(out, s, cfg, kind="depth1")
        print()
        _box(
            f"ONE-STEP DISCONNECTIONS: {name.upper()}",
            [f"{B}Target{R0}  {CY}{name}{R0}  {GY}({smi}){R0}"],
            width=80,
            border_col=EM,
            title_col=WH,
        )
        show_config(s, cfg)
        t0 = time.time()
        eng = Engine(cfg, out, names={smi: name})
        props = eng.propose(smi)
        dt = time.time() - t0
        trusted = [p for p in props if not p.get("replaced_by_repair") and LB.is_well_formed(p.get("status"))]
        n_cls = len({p.get("cls") for p in trusted if p.get("cls")})
        print()
        _box(
            "Proposal Summary",
            [
                f"{B}{len(props)}{R0} distinct proposals {g['bullet']} "
                f"{GR}{B}{len(trusted)} well-formed{R0} {g['bullet']} "
                f"{CY}{n_cls}{R0} reaction classes {g['bullet']} "
                f"{dt:.0f}s {g['bullet']} {YE}${eng.usd:.4f}{R0}"
            ],
            width=80,
            border_col=CO,
            title_col=WH,
        )
        print()
        for i, p in enumerate(props, 1):
            lhs = " + ".join(eng.name_of(x) for x in (p.get("reac") or []) if x != smi) or (p.get("rxn") or "")[:60]
            rule = f"{GR}DORAnet {g['check']}{R0}" if p.get("rule_match") else ""
            stoich = f"  {GY}CRX:{p['stoich_signal']}{R0}" if p.get("stoich_signal") else ""
            dg = f"  {GY}dG_best {p['dG_best_kJ']:+.0f} kJ/mol{R0}" if p.get("dG_best_kJ") is not None else ""
            print(f"  {B}{i:2d}.{R0} {badge(p.get('status'), p.get('replaced_by_repair'))} {source_col(p)}{stoich}{dg}  "
                  f"{GY}{p.get('cls') or ''}{R0} {rule}")
            print(f"      {CY}{lhs}{R0} {g['arrow']} {B}{name}{R0}   {GY}[{p.get('process') or p.get('source')}]{R0}")
            if p.get("rationale"):
                print(f"      {D}{p['rationale'][:110]}{R0}")
            if not LB.is_well_formed(p.get("status")) and p.get("reason"):
                print(f"      {RE}{str(p['reason'])[:110]}{R0}")
        with open(os.path.join(out, "explore.json"), "w", encoding="utf-8") as f:
            json.dump({"target": name, "smiles": smi, "config": cfg.to_dict(), "proposals": props, "usd": eng.usd},
                      f, indent=1, default=str)
    finally:
        _record_run_ledger(out, "cli-explore", note=f"rxnet explore {name}", model=cfg.model)
    print(f"\n  {GY}Saved to:{R0} {out}\n")
    return eng, props


# ----------------------------------------------------------------------------- network

def _parse_opt_int(v):
    if v is None or str(v).strip().lower() in ("", "none", "null", "unlimited"):
        return None
    return int(v)


_UNSET_ARG = object()


def cmd_network(target_text, s):
    from rxnet.proposers.engine import Engine
    from rxnet.search.network import build_network
    name, smi = resolve(target_text)
    cfg = engine_config(s)
    out = new_run_dir("network", name)
    max_d = _parse_opt_int(s.get("depth"))
    max_e = _parse_opt_int(s.get("max_expansions"))
    s["depth"], s["max_expansions"] = max_d, max_e
    d_txt = str(max_d) if max_d is not None else "unlimited"
    e_txt = f"{max_e} expansions" if max_e is not None else "unlimited expansions"
    try:
        write_session_config(out, s, cfg)
        print()
        _box(
            f"REACTION NETWORK: {name.upper()}",
            [
                f"{B}Target{R0}  {CY}{name}{R0}  {GY}({smi}){R0}",
                f"{B}Search{R0}  join {s['join_threshold']} | min_lead {s['min_lead']} | "
                f"parallel {s['parallel']} | depth {d_txt} | {e_txt} | cap ${s['max_usd']}",
            ],
            width=80,
            border_col=EM,
            title_col=WH,
        )
        show_config(s, cfg)
        print()
        t0 = time.time()
        eng = Engine(cfg, out, names={smi: name})

        def log(msg):
            print(f"  {GY}[{time.time() - t0:5.0f}s]{R0} {msg}  {YE}${eng.usd:.3f}{R0}", flush=True)

        net = build_network(smi, name, eng, max_depth=max_d, parallel=int(s["parallel"]),
                            max_expansions=max_e, log=log,
                            join_threshold=float(s["join_threshold"]), min_lead=float(s["min_lead"]),
                            search_priority=str(s["search_priority"]), debate_stage=s["debate_stage"],
                            proposer_debate_threshold=float(s["proposer_debate_threshold"]),
                            proposer_debate_max_rounds=int(s["proposer_debate_max_rounds"]),
                            debate_tier1_accept=float(s.get("debate_tier1_accept", 0.82)),
                            debate_tier1_reject=float(s.get("debate_tier1_reject", 0.35)),
                            post_join_routes=bool(s.get("post_join_routes", False)),
                            fix_threshold=float(s.get("fix_threshold", 0.35)),
                            route_score=str(s.get("route_score", "weakest")))
        # network_raw.json -> optional post-search validation + literature + labels -> final output set
        from rxnet.search.outputs import finalize_network
        validate_mode = str(s["validate"]).lower()
        log(f"Finalizing ({validate_mode.upper()}) + outputs...")
        fin = finalize_network(net, out, eng, mode=validate_mode, seeds=list(s["seeds"]),
                               debater_effort=s["debater_effort"], judge_scope=str(s["judge_scope"]),
                               shared_cache=bool(s["shared_tool2_cache"]), debater_model=s.get("debater_model"), log=log)
        net, paths = fin["net"], fin["paths"]
    finally:
        _record_run_ledger(out, "cli-network", note=f"rxnet network {name}", model=cfg.model)
    show_network(net, eng, paths)


def show_network(net, eng, paths):
    """Display graph summary or enumerated routes (when routes are present)."""
    from rxnet import labels as LB
    g = _glyphs()
    routes = net.get("routes") or []
    solved = [r for r in routes if r.get("solved")]
    by_id = {s["id"]: s for s in net["steps"]}
    wf = sum(LB.is_well_formed(s["status"]) for s in net["steps"])
    extra_usd = float((net.get("tool2_validation") or {}).get("usd") or 0.0)
    gs = net.get("graph_summary") or {}

    print()
    if routes:
        if solved:
            n_lab = {lb: sum(r.get("route_label") == lb for r in solved) for lb in LB.ROUTE_LABELS}
            headline = (
                f"{GR}{B}{len(solved)} ROUTE(S) FROM THE BOUGHT LIST{R0}  "
                f"{GY}plausible {n_lab[LB.PLAUSIBLE]}, uncertain {n_lab[LB.UNCERTAIN]}, "
                f"contested {n_lab[LB.CONTESTED]}, discovery {sum(bool(r.get('discovery_candidate')) for r in solved)}{R0}"
            )
            bcol = GR
        else:
            headline = f"{YE}{B}NO ROUTE REACHES THE BOUGHT LIST{R0}"
            bcol = YE
        _box(
            "Network Result",
            [
                headline,
                f"{B}Stats{R0}   molecules {len(net['molecules'])} {g['bullet']} proposals {len(net['steps'])} {g['bullet']} "
                f"well-formed {wf} {g['bullet']} routes {len(routes)}",
                f"{B}Run{R0}     {net['seconds']:.0f}s {g['bullet']} {YE}${net['usd'] + extra_usd:.3f}{R0} {g['bullet']} "
                f"stopped: {net.get('stop_reason')}",
            ],
            width=80,
            border_col=bcol,
            title_col=WH,
        )
        for lb, col in ((LB.PLAUSIBLE, GR), (LB.UNCERTAIN, YE), (LB.CONTESTED, RE)):
            rs = [r for r in solved if r.get("route_label") == lb][:5]
            if not rs:
                continue
            print(f"\n  {B}{col}{lb.upper()} ROUTES{R0}")
            for r in rs:
                flags = (f" {YE}[{LB.NEEDS_ENERGY_INPUT}]{R0}" if r.get("needs_energy_input") else "") + \
                        (f" {PU}[{LB.DISCOVERY_CANDIDATE}]{R0}" if r.get("discovery_candidate") else "")
                wp = r.get("weakest_step_p")
                print(f"\n  {B}Route {r['rank']}{R0}: {r['n_steps']} step(s) | weakest step p {pct(wp)}{flags}")
                print(f"    {GY}feedstocks:{R0} {', '.join(eng.name_of(x) for x in r['feedstocks'])}")
                for n, sid in enumerate(reversed(r["steps"]), 1):
                    st = by_id[sid]
                    lhs = " + ".join(eng.name_of(x) for x in st["precursors"])
                    pf = f" {CY}p={st['p_feasible']:.2f}{R0}" if st.get("p_feasible") is not None else ""
                    sp = f"{GY}+/-{st['p_spread']:.2f}{R0}" if st.get("p_spread") is not None else ""
                    lit = f" {GY}lit: {st.get('literature_status')}{R0}" if st.get("literature_status") else ""
                    print(f"    {D}{n}.{R0} {CY}{lhs}{R0} {g['arrow']} {B}{eng.name_of(st['product'])}{R0} "
                          f"{GY}[{st.get('process') or st.get('source')}]{R0} {GY}{LB.step_status_display(st)}{R0}{pf}{sp}{lit}")
    else:
        if gs.get("target_solvable"):
            bn_p = gs.get("target_best_bottleneck_p")
            min_d = gs.get("target_min_steps_to_bought")
            headline = f"{GR}{B}TARGET SOLVABLE FROM BOUGHT LIST{R0}  {LB.route_score_label(gs)} = {CY}{pct(bn_p)}{R0} {g['bullet']} min steps = {B}{min_d}{R0}"
            bcol = GR
        else:
            headline = (f"{YE}{B}TARGET NOT SOLVABLE FROM BOUGHT LIST{R0}  "
                        f"{GY}({gs.get('n_in_network_steps', 0)} in-network steps, {gs.get('n_solvable_steps', 0)} solvable){R0}")
            bcol = YE
        lines = [
            headline,
            f"{B}Graph{R0}   molecules {gs.get('n_molecules', len(net['molecules']))} ({gs.get('n_solvable_molecules', 0)} solvable) "
            f"{g['bullet']} proposals {len(net['steps'])} {g['bullet']} well-formed {wf}",
            f"{B}Steps{R0}   in-network {gs.get('n_in_network_steps', 0)} {g['bullet']} "
            f"multi-proposer {gs.get('n_multi_proposer_steps', 0)}",
            f"{B}Run{R0}     {net['seconds']:.0f}s {g['bullet']} {YE}${net['usd'] + extra_usd:.3f}{R0} {g['bullet']} "
            f"stopped: {net.get('stop_reason')}",
        ]
        pc = gs.get("proposer_counts") or {}
        if pc:
            lines.append(f"{B}Proposers (in-network){R0}  " + " | ".join(f"{k}={v}" for k, v in sorted(pc.items())))
        _box("Network Summary", lines, width=80, border_col=bcol, title_col=WH)

        in_net = [s for s in net["steps"] if s.get("in_network")]

        def _sk(s):
            pf = s.get("p_final") if s.get("p_final") is not None else (s.get("search_priority") or 0.0)
            return (-int(bool(s.get("solvable_from_bought"))), -float(pf), -int(s.get("n_proposers_agree") or 1))

        tgt_steps = sorted([s for s in in_net if s.get("product") == net["target"]], key=_sk)
        if tgt_steps:
            step_lines = []
            for st in tgt_steps[:8]:
                lhs = " + ".join(eng.name_of(x) for x in st["precursors"])
                pf = st.get("p_final") if st.get("p_final") is not None else st.get("search_priority")
                fams = "+".join(st.get("proposer_families") or st.get("proposers_agree") or [LB.source_display(st)])
                sol_tag = f"{GR}solvable{R0}" if st.get("solvable_from_bought") else f"{GY}open    {R0}"
                tier = st.get("gate_tier") or ""
                step_lines.append(
                    f"{B}#{st['id']:<3}{R0} {sol_tag} {CY}p={pct(pf)}{R0} {GY}[{fams}]{R0} "
                    f"{CY}{lhs}{R0} {g['arrow']} {B}{eng.name_of(st['product'])}{R0} {GY}({tier}){R0}"
                )
            print()
            _box(f"Top Target Disconnections ({len(tgt_steps)})", step_lines, width=80, border_col=CO, title_col=CY)

    out_lines = [f"{B}{k:<8}{R0} {GY}{paths[k]}{R0}" for k in ("report", "nodes", "edges", "routes", "steps", "figure", "excel") if paths.get(k)]
    if out_lines:
        print()
        _box("Generated Outputs", out_lines, width=80, border_col=GY, title_col=WH)
    print()


def cmd_routes(run_dir: str):
    """Enumerate routes on demand from an existing network.json run directory."""
    from rxnet.proposers.engine import Engine, EngineConfig
    from rxnet.search.network import enumerate_routes
    from rxnet.search.outputs import ROUTE_COLS, _write_csv, route_rows
    from rxnet.debate.scoring import label_routes

    target_dir = run_dir if os.path.exists(run_dir) else os.path.join(RUNS, run_dir)
    net_path = os.path.join(target_dir, "network.json")
    if not os.path.exists(net_path):
        raise FileNotFoundError(f"network.json not found in {target_dir}")
    with open(net_path, encoding="utf-8") as fh:
        net = json.load(fh)
    names = {smi: (mv.get("name") or smi) for smi, mv in (net.get("molecules") or {}).items()}
    stock = ((net.get("params") or {}).get("engine") or {}).get("stock") or "narrow"
    cfg = EngineConfig(no_llm=True, doranet="off", aizynth="off", ibmrxn="off",
                       retrochimera="off", reactiont5="off", completerxn="off", stock=stock)
    eng = Engine(cfg, target_dir, names=names)
    net["routes"] = enumerate_routes(net, eng)
    label_routes(net)
    with open(net_path, "w", encoding="utf-8") as fh:
        json.dump(net, fh, indent=1, default=str)
    routes_csv = os.path.join(target_dir, "routes.csv")
    _write_csv(routes_csv, ROUTE_COLS, route_rows(net, eng.name_of))
    show_network(net, eng, {"routes": routes_csv, "network": net_path})


# ----------------------------------------------------------------------------- runs & doctor

def cmd_runs():
    rows = sorted(glob.glob(os.path.join(RUNS, "*")), reverse=True)[:25]
    if not rows:
        print()
        _box("Past Runs", [f"{GY}No saved runs in {RUNS} yet.{R0}"], width=80, border_col=CO, title_col=CY)
        return []
    lines = []
    for i, d in enumerate(rows, 1):
        summary_txt = ""
        kind_col = GY
        if os.path.exists(os.path.join(d, "network.json")):
            with open(os.path.join(d, "network.json"), encoding="utf-8") as fh:
                n = json.load(fh)
            if n.get("routes"):
                n_sol = sum(r.get("solved") for r in n["routes"])
                kind_col = GR if n_sol else YE
                summary_txt = f"{len(n['routes'])} routes, {n_sol} solved"
            elif n.get("graph_summary"):
                gs = n["graph_summary"]
                sol = bool(gs.get("target_solvable"))
                kind_col = GR if sol else YE
                summary_txt = (f"{gs.get('n_in_network_steps', 0)} steps, "
                               f"{'SOLVABLE' if sol else 'open'} "
                               f"(p={float(gs.get('target_best_bottleneck_p') or 0.0):.2f})")
            else:
                summary_txt = f"{len(n.get('steps', []))} steps"
        elif os.path.exists(os.path.join(d, "explore.json")):
            with open(os.path.join(d, "explore.json"), encoding="utf-8") as fh:
                e = json.load(fh)
            kind_col = CY
            summary_txt = f"{len(e.get('proposals', []))} proposals"
        elif os.path.exists(os.path.join(d, "summary.json")):
            with open(os.path.join(d, "summary.json"), encoding="utf-8") as fh:
                e = json.load(fh)
            summary_txt = f"summary ({e.get('stop_reason') or 'saved'})"
        bname = os.path.basename(d)
        lines.append(f"{B}{i:2d}.{R0} {WH}{bname[:46]:<46}{R0}  {kind_col}{summary_txt}{R0}")
    print()
    _box(f"Past Runs ({len(rows)} most recent)", lines, width=80, border_col=CO, title_col=CY)
    return rows


def _pkg_ver(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except Exception:
        return None


def _status_badge(level: str) -> str:
    if level == "OK":
        return f"{GR}{B}[OK]  {R0}"
    if level == "WARN":
        return f"{YE}{B}[WARN]{R0}"
    return f"{RE}{B}[FAIL]{R0}"


def _python_import_error(py_exe: str, mod_name: str, timeout: int = 120) -> str:
    """Really import mod_name in py_exe (catches broken dependencies that find_spec misses). '' = OK."""
    try:
        r = subprocess.run([py_exe, "-c", f"import {mod_name}"], capture_output=True, text=True, timeout=timeout)
    except Exception as e:
        return repr(e)[:160]
    if r.returncode == 0:
        return ""
    tail = [ln for ln in (r.stderr or "").strip().splitlines() if ln.strip()]
    return (tail[-1] if tail else f"exit {r.returncode}")[:160]


def _python_has_module(py_exe: str, mod_name: str) -> bool:
    if not py_exe or not os.path.isfile(py_exe):
        return False
    sp = os.path.join(os.path.dirname(os.path.dirname(py_exe)), "Lib", "site-packages", mod_name)
    if os.path.isdir(sp) or os.path.isfile(sp + ".py"):
        return True
    try:
        r = subprocess.run(
            [py_exe, "-c", f"import importlib.util, sys; sys.exit(0 if importlib.util.find_spec({mod_name!r}) else 1)"],
            capture_output=True, text=True, timeout=10,
        )
        return r.returncode == 0
    except Exception:
        return False


def _hf_model_cached(repo_id: str) -> bool:
    try:
        from huggingface_hub import try_to_load_from_cache
        hit = try_to_load_from_cache(repo_id, "config.json")
        if isinstance(hit, str) and os.path.isfile(hit):
            return True
    except Exception:
        pass
    hf_hub = os.path.join(os.path.expanduser("~"), ".cache", "huggingface", "hub",
                          "models--" + repo_id.replace("/", "--"))
    return os.path.isdir(hf_hub)


def cmd_doctor():
    from rxnet import config as RC
    from rxnet.proposers.aizynth import aizynth_python, find_aizynth_data
    from rxnet.proposers.engine import best_system_prompt
    from rxnet.llm import load_api_key, load_gemini_api_key
    from rxnet.proposers.external import (
        IBMRXN_CACHE,
        IBMRXN_PYTHON,
        RETROCHIMERA_CACHE,
        RETROCHIMERA_PYTHON,
        REACTIONT5_CACHE,
        _ibmrxn_http_available,
    )
    from rxnet.proposers.hints import DORANET_CACHE
    try:
        from rxnet.verifier.completerxn import COMPLETERXN_VENV_PY, detect_crb_backend
        completerxn_error = ""
    except Exception as exc:                      # the CompleteRXN code itself is missing or broken
        COMPLETERXN_VENV_PY, detect_crb_backend, completerxn_error = None, None, f"{type(exc).__name__}: {exc}"

    checks: list[tuple[str, str, str]] = []

    # 1. rxnet.yaml & bought list
    cfg_p = RC.config_path()
    bought_p = RC.bought_list_path()
    prompt_p = best_system_prompt()
    cfg_ok = os.path.isfile(cfg_p)
    bought_ok = os.path.isfile(bought_p)
    prompt_ok = os.path.isfile(prompt_p)
    n_bought = len(RC.bought_rows()) if bought_ok else 0
    if cfg_ok and bought_ok and prompt_ok:
        checks.append(("OK", "Config & Stock",
                       f"{os.path.basename(cfg_p)}, {n_bought} bought ({os.path.relpath(bought_p, REPO_ROOT)}), {os.path.relpath(prompt_p, REPO_ROOT)}"))
    elif cfg_ok and bought_ok:
        checks.append(("WARN", "Config & Stock", f"{os.path.basename(cfg_p)} OK, system prompt missing ({prompt_p})"))
    else:
        checks.append(("FAIL", "Config & Stock", f"config={cfg_ok}, bought={bought_ok}"))

    # 2. OPENAI_API_KEY
    raw_openai = load_api_key()
    has_openai = bool(raw_openai) and "your_openai_api_key" not in str(raw_openai).lower()
    has_gemini = bool(load_gemini_api_key())
    if has_openai:
        extra = " + GEMINI_API_KEY" if has_gemini else ""
        checks.append(("OK", "OPENAI_API_KEY", f"configured (LLM proposer + tiered debate{extra})"))
    elif raw_openai:
        checks.append(("WARN", "OPENAI_API_KEY", "placeholder in .env, replace it with a real key"))
    elif has_gemini:
        checks.append(("WARN", "OPENAI_API_KEY", "OPENAI_API_KEY missing (GEMINI_API_KEY set; OpenAI live calls disabled)"))
    else:
        checks.append(("FAIL", "OPENAI_API_KEY", "missing (live LLM calls disabled; --replay still works)"))

    # 3. RDKit & Thermo
    rd_ver = _pkg_ver("rdkit")
    chem_ver = _pkg_ver("chemicals")
    th_ver = _pkg_ver("thermo")
    if rd_ver and chem_ver and th_ver:
        checks.append(("OK", "RDKit & Thermo", f"rdkit {rd_ver}, chemicals {chem_ver}, thermo {th_ver}"))
    elif rd_ver:
        miss = [x for x, v in (("chemicals", chem_ver), ("thermo", th_ver)) if not v]
        checks.append(("WARN", "RDKit & Thermo", f"rdkit {rd_ver}, missing: {', '.join(miss)}"))
    else:
        checks.append(("FAIL", "RDKit & Thermo", "rdkit not installed"))

    # 4. CompleteRXN (CRB / RB / SynRBL)
    if detect_crb_backend is None:
        checks.append(("FAIL", "CompleteRXN", f"{completerxn_error} (run install.bat --completerxn)"))
    else:
        crb = detect_crb_backend()
        syn_in_proc = importlib.util.find_spec("synrbl") is not None
        syn_venv = COMPLETERXN_VENV_PY.is_file()
        if crb.get("ok") and (syn_in_proc or syn_venv):
            syn_where = "in-proc" if syn_in_proc else "venv"
            checks.append(("OK", "CompleteRXN", f"CRB ({crb.get('backend')}) + RB + SynRBL ({syn_where})"))
        elif crb.get("ok") or syn_in_proc or syn_venv:
            parts = [f"CRB={'ok' if crb.get('ok') else 'missing'}",
                     f"SynRBL={'ok' if (syn_in_proc or syn_venv) else 'missing'}", "RB=ok"]
            checks.append(("WARN", "CompleteRXN", ", ".join(parts)))
        else:
            checks.append(("FAIL", "CompleteRXN", crb.get("error") or "CRB and SynRBL unavailable"))

    # 5. DORAnet
    dn_ok = importlib.util.find_spec("doranet") is not None and importlib.util.find_spec("doranet.modules.synthetic.Reaction_Smarts_Retro") is not None
    dn_ver = _pkg_ver("doranet") or "installed"
    dn_cache = os.path.isfile(DORANET_CACHE)
    if dn_ok:
        checks.append(("OK", "DORAnet", f"doranet {dn_ver} (SMARTS rules" + (", cached" if dn_cache else "") + ")"))
    elif dn_cache:
        checks.append(("WARN", "DORAnet", f"module missing; cache only ({os.path.relpath(DORANET_CACHE, REPO_ROOT)})"))
    else:
        checks.append(("FAIL", "DORAnet", "doranet not installed"))

    # 6. AiZynthFinder
    az_in_proc = importlib.util.find_spec("aizynthfinder") is not None
    az_py = aizynth_python()
    az_data = find_aizynth_data()
    az_cache = os.path.isfile(os.path.join(REPO_ROOT, "cache", "aizynth_retro.json"))
    az_err = _python_import_error(az_py, "aizynthfinder.aizynthfinder") if (az_py and not az_in_proc) else ""
    if az_err:
        checks.append(("FAIL", "AiZynthFinder", f"worker does not start: {az_err} (run: install.bat --aizynth)"))
    elif (az_in_proc or az_py) and az_data:
        where = "in-process" if az_in_proc else f"worker ({os.path.basename(os.path.dirname(os.path.dirname(az_py)))})"
        checks.append(("OK", "AiZynthFinder", f"{where} + USPTO model"))
    elif (az_in_proc or az_py) or az_cache:
        checks.append(("WARN", "AiZynthFinder", "model files missing" if (az_in_proc or az_py) else "cached predictions only"))
    else:
        checks.append(("FAIL", "AiZynthFinder", "worker Python and USPTO models not found"))

    # 7. IBM RXN worker
    ibm_http = _ibmrxn_http_available()
    ibm_py_ok = os.path.isfile(IBMRXN_PYTHON)
    ibm_script_ok = os.path.isfile(os.path.join(APP, "proposers", "ibmrxn_worker.py"))
    try:
        from rxnet.proposers.ibmrxn_worker import CKPT_PATH as _IBM_CKPT, VOCAB_PATH as _IBM_VOCAB
        ibm_ckpt_ok = _IBM_CKPT.is_file() and _IBM_VOCAB.is_file()
    except Exception:
        ibm_ckpt_ok = False
    ibm_cache = os.path.isfile(IBMRXN_CACHE)
    if ibm_http:
        checks.append(("OK", "IBM RXN worker", "HTTP server active (:8001)"))
    elif ibm_py_ok and ibm_script_ok and ibm_ckpt_ok:
        checks.append(("OK", "IBM RXN worker", "rxn-sandbox worker + Pistachio ckpt"))
    elif ibm_py_ok or ibm_cache:
        checks.append(("WARN", "IBM RXN worker", "worker Python found, checkpoint/vocab missing" if ibm_py_ok else "cached predictions only"))
    else:
        checks.append(("FAIL", "IBM RXN worker", f"IBMRXN_PYTHON missing ({IBMRXN_PYTHON})"))

    # 8. RetroChimera worker
    rc_py_ok = os.path.isfile(RETROCHIMERA_PYTHON)
    rc_script_ok = os.path.isfile(os.path.join(APP, "proposers", "retrochimera_worker.py"))
    rc_syn_ok = _python_has_module(RETROCHIMERA_PYTHON, "syntheseus") if rc_py_ok else False
    syn_env = os.environ.get("SYNTHESEUS_CACHE_DIR")
    rc_cands = ([os.path.join(syn_env, "RetroChimeraDeNovo_backward")] if syn_env else []) + [
        os.path.join(REPO_ROOT, "external", "syntheseus_cache", "RetroChimeraDeNovo_backward"),
    ]
    rc_ckpt_ok = any(os.path.isdir(p) and any(f.endswith(".ckpt") for f in os.listdir(p)) for p in rc_cands)
    rc_cache = os.path.isfile(RETROCHIMERA_CACHE)
    if rc_py_ok and rc_script_ok and rc_syn_ok and rc_ckpt_ok:
        checks.append(("OK", "RetroChimera", "syntheseus worker + ckpt"))
    elif (rc_py_ok and rc_syn_ok) or rc_cache:
        checks.append(("WARN", "RetroChimera", "syntheseus ok, local ckpt missing" if (rc_py_ok and rc_syn_ok) else "cached predictions only"))
    else:
        checks.append(("FAIL", "RetroChimera", f"worker or syntheseus missing ({RETROCHIMERA_PYTHON})"))

    # 9. ReactionT5v2 worker
    rt5_in_proc = importlib.util.find_spec("transformers") is not None and importlib.util.find_spec("torch") is not None
    rt5_worker = os.path.isfile(RETROCHIMERA_PYTHON) and _python_has_module(RETROCHIMERA_PYTHON, "transformers")
    rt5_hf_ok = _hf_model_cached("sagawa/ReactionT5v2-retrosynthesis")
    rt5_cache = os.path.isfile(REACTIONT5_CACHE)
    if (rt5_in_proc or rt5_worker) and rt5_hf_ok:
        where = "in-process" if rt5_in_proc else "worker Python"
        checks.append(("OK", "ReactionT5v2", f"{where} + HF cache (sagawa/ReactionT5v2-retrosynthesis)"))
    elif rt5_in_proc or rt5_worker or rt5_cache:
        checks.append(("WARN", "ReactionT5v2", "transformers ok, HF model not cached locally" if (rt5_in_proc or rt5_worker) else "cached predictions only"))
    else:
        checks.append(("FAIL", "ReactionT5v2", "transformers/torch unavailable"))

    lines = [
        f"{B}Python{R0}  {sys.version.split()[0]} {GY}({sys.executable}){R0}",
        None,
    ]
    n_ok = sum(1 for lv, _, _ in checks if lv == "OK")
    n_warn = sum(1 for lv, _, _ in checks if lv == "WARN")
    n_fail = sum(1 for lv, _, _ in checks if lv == "FAIL")
    for lv, label, detail in checks:
        lines.append(f"{_status_badge(lv)} {B}{label:<16}{R0}  {GY}{detail}{R0}")
    lines.append(None)
    lines.append(
        f"{B}Summary{R0}  {GR}{n_ok} OK{R0}  |  {YE}{n_warn} WARN{R0}  |  {RE}{n_fail} FAIL{R0}"
    )
    print()
    _box("Environment & Proposer Diagnostics", lines, width=84, border_col=CO, title_col=CY)
    print()


# ----------------------------------------------------------------------------- interactive

def _ask_onoff(label: str, current) -> str:
    cur = "on" if str(current).lower() in ("on", "true", "1", "yes") else "off"
    raw = str(ask(f"{label} (on | off)", cur)).strip().lower()
    if raw in ("on", "true", "1", "yes", "y"):
        return "on"
    if raw in ("off", "false", "0", "no", "n"):
        return "off"
    return cur


def settings_menu(s):
    cfg = engine_config(s)
    cur_calls = int(s.get("calls_per_molecule", cfg.calls_per_molecule))
    print()
    _box(
        "Settings (Enter keeps the value; for this session only, defaults are in rxnet.yaml)",
        [f"{B}Current model:{R0} {CY}{s['model']}{R0}  {B}Stock:{R0} {s['stock']}  {B}Cap:{R0} ${s.get('max_usd')}"],
        width=84,
        border_col=CO,
        title_col=CY,
    )
    s["model"] = ask("Model", s["model"])
    s["calls_per_molecule"] = ask("LLM calls per molecule", cur_calls, int)
    s["k"] = ask("LLM proposals per call (k)", s["k"], int)
    s["hints"] = ask("DORAnet rule hints (auto | on | off)", s["hints"])
    s["repair"] = ask("Self-repair turn (auto | on | off)", s["repair"])
    s["doranet"] = _ask_onoff("Proposer: DORAnet", s.get("doranet", "on"))
    s["aizynth"] = ask("Proposer: AiZynthFinder (off | raw | reranked)", s["aizynth"])
    s["ibmrxn"] = _ask_onoff("Proposer: IBM RXN", s.get("ibmrxn", "on"))
    s["retrochimera"] = _ask_onoff("Proposer: RetroChimera", s.get("retrochimera", "on"))
    s["reactiont5"] = _ask_onoff("Proposer: ReactionT5v2", s.get("reactiont5", "on"))
    s["stock"] = ask("Feedstock (narrow | wide | ch4_co2 | renewable | path.csv)", s["stock"])
    s["depth"] = ask("Network depth (none = unlimited)", s["depth"], _parse_opt_int)
    s["max_expansions"] = ask("Max expansions (none = unlimited)", s["max_expansions"], _parse_opt_int)
    s["join_threshold"] = ask("Network join threshold (p_final)", s["join_threshold"], float)
    s["min_lead"] = ask("Min lead value to keep expanding", s["min_lead"], float)
    s["parallel"] = ask("Open molecules expanded per round", s["parallel"], int)
    s["max_usd"] = ask("Ultimate budget cap in USD", s["max_usd"], float)
    s["replay"] = str(ask("Replay mode (cache only, free: y/n)", "y" if s["replay"] else "n")).lower().startswith("y")
    save_settings(s)
    print(f"\n  {GR}Applied for this session{R0} {GY}(persistent defaults live in rxnet.yaml){R0}")
    show_config(s, engine_config(s))


def _browse_run_report(rows: list[str]) -> None:
    if not rows:
        return
    pick = ask("View report for run # (Enter = back to menu)", "")
    if not str(pick).isdigit() or not (1 <= int(pick) <= len(rows)):
        return
    run_dir = rows[int(pick) - 1]
    rep = os.path.join(run_dir, "report.md")
    exp = os.path.join(run_dir, "explore.json")
    if os.path.isfile(rep):
        print()
        with open(rep, encoding="utf-8", errors="replace") as fh:
            lines = fh.read().splitlines()[:120]
        _box(f"Report: {os.path.basename(run_dir)}", lines, width=84, border_col=EM, title_col=WH)
    elif os.path.isfile(exp):
        with open(exp, encoding="utf-8") as fh:
            data = json.load(fh)
        props = data.get("proposals") or []
        summary = [f"{B}Target:{R0} {data.get('target')} ({data.get('smiles')})  {B}Proposals:{R0} {len(props)}  {B}USD:{R0} ${float(data.get('usd') or 0.0):.4f}"]
        for i, p in enumerate(props[:12], 1):
            summary.append(f"{i:2d}. [{p.get('status')}] {p.get('rxn')}")
        print()
        _box(f"Explore: {os.path.basename(run_dir)}", summary, width=84, border_col=CY, title_col=WH)
    else:
        print(f"  {YE}No report.md or explore.json in {run_dir}{R0}")


def interactive():
    s = load_settings()
    banner()
    while True:
        menu_lines = [
            f"{B}[1]{R0} {CY}Explore a molecule{R0}         {GY}one-step disconnections across all active proposers{R0}",
            f"{B}[2]{R0} {CY}Build a reaction network{R0}   {GY}multi-step synthesis graph from feedstocks{R0}",
            f"{B}[3]{R0} {CY}Past runs{R0}                  {GY}browse saved runs and view reports{R0}",
            f"{B}[4]{R0} {CY}Settings{R0}                   {GY}configure model, proposers, gate & budget cap{R0}",
            f"{B}[5]{R0} {CY}Doctor{R0}                     {GY}check environment, API key & all 6 proposers{R0}",
            f"{B}[q]{R0} {GY}Quit{R0}",
        ]
        _box("Main Menu", menu_lines, width=80, border_col=CO, title_col=WH)
        c = str(ask("Choose", "1")).strip().lower()
        try:
            if c in ("1", "e", "explore"):
                target = ask("Chemical name or SMILES", "acetone")
                while target:
                    eng, props = cmd_explore(target, s)
                    pick = ask("Go one level deeper: proposal number (Enter = back to menu)", "")
                    if not str(pick).isdigit() or not (1 <= int(pick) <= len(props)):
                        break
                    precs = [x for x in (props[int(pick) - 1].get("reac") or []) if not eng.is_leaf(x)]
                    if not precs:
                        print(f"  {GR}All precursors of that step are feedstocks or co-reagents (bought list){R0}")
                        break
                    for i, x in enumerate(precs, 1):
                        print(f"   {i}. {eng.name_of(x)} ({x})")
                    j = ask("Which precursor", 1, int)
                    target = precs[max(1, min(len(precs), j)) - 1]
            elif c in ("2", "n", "network"):
                s["depth"] = ask("Depth (none = unlimited)", s["depth"], _parse_opt_int)
                s["stock"] = ask("Feedstock (narrow | wide | ch4_co2 | renewable)", s["stock"])
                cmd_network(ask("Chemical name or SMILES", "styrene"), s)
            elif c in ("3", "6", "r", "runs"):
                rows = cmd_runs()
                _browse_run_report(rows)
            elif c in ("4", "7", "s", "settings"):
                settings_menu(s)
            elif c in ("5", "8", "d", "doctor"):
                cmd_doctor()
            elif c in ("q", "quit", "exit"):
                return
        except KeyboardInterrupt:
            print(f"\n{YE}Stopped.{R0}")
        except Exception as e:
            print(f"\n{RE}Error: {e}{R0}")
        print()


def main():
    if sys.argv[1:2] == ["selftest"]:   # its own options (--quick, --gpt)
        from rxnet import selftest
        raise SystemExit(selftest.main(sys.argv[2:]))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", nargs="?", choices=["explore", "network", "routes", "runs", "doctor", "selftest"])
    ap.add_argument("target", nargs="?")
    ap.add_argument("--depth", type=_parse_opt_int, default=_UNSET_ARG)
    ap.add_argument("--parallel", type=int, help="open molecules expanded per round")
    ap.add_argument("--join-threshold", type=float)
    ap.add_argument("--min-lead", type=float)
    ap.add_argument("--search-priority", choices=["a6", "objective"])
    ap.add_argument("--debate-stage", choices=["score_and_fix", "proposer_tiered", "post_verifier_tiered", "posthoc",
                                               "proposer", "off"],
                    help="score_and_fix (default: nothing thrown out) | proposer_tiered (debate as a gate) | "
                         "post_verifier_tiered | posthoc | proposer | off")
    ap.add_argument("--fix-threshold", type=float, help="score_and_fix: debate p at or below which GPT tries a fix")
    ap.add_argument("--route-score", choices=["product", "weakest"], help="route score: product of steps | weakest step")
    ap.add_argument("--post-join-routes", dest="post_join_routes", action="store_true", default=None)
    ap.add_argument("--no-post-join-routes", dest="post_join_routes", action="store_false")
    ap.add_argument("--max-expansions", type=_parse_opt_int, default=_UNSET_ARG)
    ap.add_argument("--stock")
    ap.add_argument("--prompt")
    ap.add_argument("--hints", choices=["auto", "on", "off"])
    ap.add_argument("--repair", choices=["auto", "on", "off"])
    ap.add_argument("--doranet", choices=["on", "off"])
    ap.add_argument("--aizynth", choices=["off", "raw", "reranked", "filtered"], help="filtered = legacy alias of reranked")
    ap.add_argument("--ibmrxn", choices=["on", "off"])
    ap.add_argument("--retrochimera", choices=["on", "off"])
    ap.add_argument("--reactiont5", choices=["on", "off"])
    ap.add_argument("--model")
    ap.add_argument("--k", type=int)
    ap.add_argument("--calls-per-molecule", type=int)
    ap.add_argument("--max-usd", type=float)
    ap.add_argument("--validate", choices=["off", "a6", "a3"])
    ap.add_argument("--judge-scope", choices=["routes", "all"])
    ap.add_argument("--debater-effort", choices=["low", "medium", "high", "same"])
    ap.add_argument("--shared-tool2-cache", dest="shared_tool2_cache", action="store_true", default=None)
    ap.add_argument("--no-shared-tool2-cache", dest="shared_tool2_cache", action="store_false")
    ap.add_argument("--replay", action="store_true")
    a = ap.parse_args()
    os.environ["RXNET_LEDGER_MANAGED"] = "1"   # explore and network write their own ledger row
    if not a.command:
        interactive()
        return
    s = load_settings()
    for k in ["depth", "parallel", "join_threshold", "min_lead", "search_priority", "debate_stage", "post_join_routes",
              "max_expansions", "stock", "prompt", "hints", "repair", "doranet", "aizynth", "ibmrxn",
              "retrochimera", "reactiont5", "model", "k", "calls_per_molecule", "max_usd", "validate",
              "judge_scope", "debater_effort", "shared_tool2_cache", "fix_threshold", "route_score"]:
        v = getattr(a, k)
        if v is _UNSET_ARG:
            continue
        if v is not None or k in ("depth", "max_expansions"):
            s[k] = v
    if a.replay:
        s["replay"] = True
    banner()
    if a.command == "explore":
        cmd_explore(a.target or "acetone", s)
    elif a.command == "network":
        cmd_network(a.target or "styrene", s)
    elif a.command == "routes":
        if not a.target:
            raise SystemExit("Usage: rxnet routes <run_dir>")
        cmd_routes(a.target)
    elif a.command == "runs":
        cmd_runs()
    elif a.command == "doctor":
        cmd_doctor()


if __name__ == "__main__":
    main()
