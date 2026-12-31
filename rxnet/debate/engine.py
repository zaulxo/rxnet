"""Reaction feasibility debate engine for scoring proposed reaction steps.

Arms:
  P1   proposer confidence score alone, no model call (the baseline)
  A6   one referee call (zero-shot)
  A3   two-round debate: advocate, critic, advocate, critic, then the referee (5 calls)

Agents see only the reaction facts: reactant and product SMILES with coefficients. Names, process names,
tags, scores and the target are masked. Agents have no tools: no web, no literature, no database.
Every answer is cached per (arm, seed, reaction), so a run can be repeated at zero cost.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Optional

from rxnet.config import ROOT as REPO_ROOT
HERE = os.path.dirname(os.path.abspath(__file__))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from rxnet.chem import canon, parse_equation  # noqa: E402

PROMPTS = os.path.join(os.path.dirname(HERE), "prompts")
PROMPTS_V5 = PROMPTS
SEEDS = (2026, 42, 137)
ARMS = {"P1": 0, "A6": 1, "A3": 5, "A3_nofacts": 5}   # model calls per reaction
FAILURES = ("none", "thermodynamic", "selectivity_regiochemistry", "kinetic_barrier", "stability_decomposition",
            "stoichiometry")
FAILURES_V5 = FAILURES + ("missing_reagent",)
_CRITIC_STRENGTHS_V5 = ("fatal", "serious", "moderate", "weak", "none")
_ADVOCATE_STANCES_V5 = ("DEFEND", "CONCEDE", "PARTIAL_CONCEDE")
_EVIDENCE_DELTAS_V5 = (
    "opening", "new_mechanism", "new_selectivity_argument",
    "repetitive_or_speculative", "unresolved_empirical",
)
_INTERVENTION_TYPES_V5 = (
    "close_debate", "halt_speculation", "redirect_selectivity",
    "demand_conditions_catalyst", "challenge_missing_reagent",
    "challenge_thermodynamics", "verify_stoichiometry_repair",
)
_REDOX_PARTNER_SMILES = ("O=O", "[H][H]", "OO", "ClCl", "O=[N+]([O-])O", "N#N", "[N-]=[N+]=O")
STOICH_WARNING = (
    "These tools were trained on patent (laboratory) chemistry; they often fail on bulk reactions with several "
    "copies of a molecule and can add H2 or O atoms instead of fitting coefficients. A failure is not evidence "
    "that the reaction is wrong."
)
_STOICH_KEYS = (
    "stoich_signal", "consensus_category", "crb_synrbl_agree", "consensus_matches", "contradicts",
    "ext_balances_where_verifier_did_not", "all_ext_failed", "multi_copy", "n_agree_v32_4", "n_failed_4",
    "crb_completion", "crb_ok", "rb_completion", "rb_ok",
    "synrbl_noRI_completion", "synrbl_noRI_ok", "synrbl_RI_completion", "synrbl_RI_ok",
)


def prompt(name: str, prompt_dir: Optional[str] = None) -> str:
    base = prompt_dir or PROMPTS
    return open(os.path.join(base, name + ".md"), encoding="utf-8").read().strip()


def formula(smi: str) -> str:
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    m = Chem.MolFromSmiles(smi)
    return CalcMolFormula(m) if m is not None else "?"


def _expand_side_smiles(side) -> List[str]:
    out = []
    for k, smi in side:
        c = canon(smi) or smi
        out.extend([c] * max(1, int(k)))
    return out


def compute_stoich_facts(equation: str, cache_only: bool = False, cache_path: Optional[str] = None) -> Dict:
    """Compute strictly blinded CompleteRXN stoichiometry consensus fields for one balanced equation."""
    from rxnet.verifier import completerxn as SC
    parsed = parse_equation(equation)
    if parsed is None:
        return {}
    rec = {
        "rxn": equation,
        "final_equation": equation,
        "status": "balanced",
        "reac": _expand_side_smiles(parsed[0]),
        "prod": _expand_side_smiles(parsed[1]),
    }
    SC.annotate_steps([rec], completerxn="on", cache_only=cache_only, cache_path=cache_path)
    return {k: rec.get(k) for k in _STOICH_KEYS if k in rec}


def format_stoich_facts(stoich: Dict, equation: str = "") -> str:
    """Render blinded CompleteRXN consensus facts + required caveat warning."""
    if not stoich:
        return ""
    from rxnet.verifier.completerxn import equation_to_reaction_smiles, reactions_equivalent
    eq_rxn = equation_to_reaction_smiles(equation) if equation else ""
    methods = [
        ("CRB", "crb_ok", "crb_completion"),
        ("RB", "rb_ok", "rb_completion"),
        ("SynRBL_noRI", "synrbl_noRI_ok", "synrbl_noRI_completion"),
        ("SynRBL_RI", "synrbl_RI_ok", "synrbl_RI_completion"),
    ]
    agree, disagree, failed, diffs = [], [], [], []
    for label, ok_k, comp_k in methods:
        ok = bool(stoich.get(ok_k))
        comp = (stoich.get(comp_k) or "").strip()
        if not ok or not comp:
            failed.append(label)
            continue
        comp_rxn = equation_to_reaction_smiles(comp)
        if eq_rxn and reactions_equivalent(comp_rxn, eq_rxn):
            agree.append(label)
        else:
            disagree.append(label)
            diffs.append(f"    - {label}: {comp}")
    lines = [
        "Stoichiometry consensus (CompleteRXN vs verifier):",
        f"  stoich_signal: {stoich.get('stoich_signal') or 'unknown'}",
        f"  CRB & SynRBL agree with verifier: {', '.join(agree) if agree else 'none'}",
        f"  disagree with verifier: {', '.join(disagree) if disagree else 'none'}",
        f"  failed methods: {', '.join(failed) if failed else 'none'}",
    ]
    if stoich.get("multi_copy"):
        lines.append("  note: equation has multiple copies of a species (multi_copy=True).")
    if diffs:
        lines.append("  completions proposed where different from verifier:")
        lines.extend(diffs)
    lines.append(f"  Warning: {STOICH_WARNING}")
    return "\n".join(lines)


def reaction_facts(equation: str, main_product: Optional[str] = None,
                   stoich: Optional[Dict] = None, include_stoich: bool = False,
                   require_balanced: bool = True) -> str:
    """the masked input every agent gets: species with coefficients and molecular formulas, which product is the
    intended one, the fact that the atom balance was verified (or not yet verified when require_balanced=False),
    and optionally CompleteRXN stoichiometry consensus. Post-hoc debate arms judge balanced equations only
    (they sit behind the verifier), so an unbalanced equation is refused when require_balanced=True."""
    from rxnet.chem import balance_check
    parsed = parse_equation(equation)
    if parsed is None:
        raise ValueError(f"not a reaction: {equation!r}")
    if require_balanced and not balance_check(equation)["ok"]:
        raise ValueError(f"post-hoc debate judges balanced equations only: {equation!r}")

    def side(s):
        merged: Dict[str, int] = {}
        for k, smi in s:
            c = canon(smi) or smi
            merged[c] = merged.get(c, 0) + k
        return " + ".join((f"{k} " if k != 1 else "") + f"{smi} [{formula(smi)}]" for smi, k in merged.items())

    balance_line = ("\nAtom balance: verified by an independent count."
                    if require_balanced
                    else "\nAtom balance: not yet verified (pre-verifier raw proposal).")

    base = ("Reaction (SMILES with molecular formula in brackets, and stoichiometric coefficients):\n"
            f"  reactants: {side(parsed[0])}\n  products:  {side(parsed[1])}"
            + (f"\nIntended main product: {canon(main_product)}; any other product is a co-product."
               if main_product and canon(main_product) else "")
            + balance_line)
    if stoich is None and include_stoich and require_balanced:
        stoich = compute_stoich_facts(equation)
    if stoich:
        block = format_stoich_facts(stoich, equation=equation)
        if block:
            return base + "\n" + block
    return base


def raw_reaction_facts(equation: str, main_product: Optional[str] = None,
                       stoich: Optional[Dict] = None, include_stoich: bool = False) -> str:
    """Format a raw (potentially unbalanced) proposed reaction for pre-verifier proposer debate."""
    return reaction_facts(equation, main_product=main_product, stoich=stoich,
                          include_stoich=include_stoich, require_balanced=False)


def parse_verdict(text: str) -> Dict:
    """the referee's JSON -> {p_feasible, verdict, ...}; p_feasible is None when the answer cannot be read."""
    out = {"p_feasible": None, "verdict": None, "deciding_argument": None, "failure_category": None,
           "objection_answered": None, "satisfied": True, "follow_up": None,
           "parse_ok": False, "inconsistent": False}
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        return out
    try:
        d = json.loads(m.group(0))
    except ValueError:
        return out
    try:
        p = float(d.get("p_feasible"))
    except (TypeError, ValueError):
        return out
    if not 0.0 <= p <= 1.0:
        return out
    verdict = str(d.get("verdict") or "").strip().lower()
    if (verdict == "infeasible" and p > 0.5) or (verdict == "feasible" and p < 0.5):
        # the number contradicts the verdict (the referee gave its confidence, not the feasibility): do not guess
        out["inconsistent"] = True
        return out
    fc = str(d.get("failure_category") or "none")
    raw_sat = d.get("satisfied")
    if raw_sat is None:
        satisfied = True
    elif isinstance(raw_sat, bool):
        satisfied = raw_sat
    else:
        satisfied = str(raw_sat).strip().lower() not in ("false", "0", "no")
    raw_fu = str(d.get("follow_up") or "").strip()
    follow_up = raw_fu[:400] if raw_fu else None
    out.update(p_feasible=p, verdict=str(d.get("verdict") or ""), deciding_argument=str(d.get("deciding_argument") or "")[:600],
               failure_category=fc if fc in FAILURES else "none", objection_answered=bool(d.get("objection_answered")),
               satisfied=satisfied, follow_up=follow_up, parse_ok=True)
    return out


def classify(p: Optional[float], low: float, high: float) -> str:
    """one set of thresholds for every arm: infeasible below `low`, feasible at or above `high`."""
    if p is None:
        return "unreadable"
    return "infeasible" if p < low else ("feasible" if p >= high else "uncertain")


# ------------------------------------------------------------------ referee dossier & parsers
_HYDROLYZABLE_SMARTS = (
    ("acyl_halide", "[CX3](=[OX1])[F,Cl,Br,I]"),
    ("anhydride", "[CX3](=[OX1])[OX2][CX3](=[OX1])"),
    ("ketene", "[#6]=[CX2]=[OX1]"),
    ("isocyanate", "[NX2]=[CX2]=[OX1]"),
)
_ELECTRONEGATIVE_Z = frozenset({7, 8, 9, 16, 17, 34, 35, 53})


def _merge_side_counts(side) -> Dict[str, int]:
    merged: Dict[str, int] = {}
    for k, smi in side:
        c = canon(smi) or smi
        merged[c] = merged.get(c, 0) + max(1, int(k))
    return merged


def _carbon_ox_sum(side_counts: Dict[str, int]) -> Optional[int]:
    from rdkit import Chem
    total = 0.0
    has_c = False
    for smi, coef in side_counts.items():
        m = Chem.MolFromSmiles(smi)
        if m is None:
            return None
        mh = Chem.AddHs(m)
        mol_ox = 0.0
        for a in mh.GetAtoms():
            if a.GetAtomicNum() != 6:
                continue
            has_c = True
            ox = float(a.GetFormalCharge())
            for b in a.GetBonds():
                bo = float(b.GetBondTypeAsDouble())
                z = b.GetOtherAtom(a).GetAtomicNum()
                if z == 1:
                    ox -= bo
                elif z == 6:
                    pass
                elif z in _ELECTRONEGATIVE_Z:
                    ox += bo
                else:
                    ox -= bo
            mol_ox += ox
        total += coef * mol_ox
    return int(round(total)) if has_c else 0


def _has_strained_ring_unsaturation(mol) -> bool:
    from rdkit import Chem
    ri = mol.GetRingInfo()
    for ring in ri.AtomRings():
        if len(ring) not in (3, 4):
            continue
        rset = set(ring)
        for idx in ring:
            atom = mol.GetAtomWithIdx(idx)
            double_bonds = sum(1 for b in atom.GetBonds() if b.GetBondType() == Chem.BondType.DOUBLE)
            if double_bonds >= 2:
                return True
        for b in mol.GetBonds():
            if b.GetBondType() == Chem.BondType.TRIPLE:
                if b.GetBeginAtomIdx() in rset and b.GetEndAtomIdx() in rset:
                    return True
    return False


def _has_carbene(mol) -> bool:
    for a in mol.GetAtoms():
        if a.GetAtomicNum() == 6 and (
            a.GetNumRadicalElectrons() >= 2
            or (a.GetTotalValence() == 2 and a.GetFormalCharge() == 0)
        ):
            return True
    return False


def rdkit_hazard_flags(equation: str) -> List[str]:
    """Deterministic RDKit chemical hazard flags for a balanced reaction equation."""
    from rdkit import Chem
    parsed = parse_equation(equation)
    if parsed is None:
        return []
    lhs_raw, rhs_raw = parsed
    lhs = _merge_side_counts(lhs_raw)
    rhs = _merge_side_counts(rhs_raw)
    flags: List[str] = []

    hydro_smarts = [(name, Chem.MolFromSmarts(pat)) for name, pat in _HYDROLYZABLE_SMARTS]
    peroxide_q = Chem.MolFromSmarts("[#6][OX2][OX2]")

    # 1. Hydrolyzable motif co-produced with water ("O")
    if "O" in rhs:
        hydro_hits: List[str] = []
        for smi in rhs:
            m = Chem.MolFromSmiles(smi)
            if m is None:
                continue
            for name, q in hydro_smarts:
                if q is not None and m.HasSubstructMatch(q) and name not in hydro_hits:
                    hydro_hits.append(name)
        if hydro_hits:
            flags.append(f"hydrolyzable_with_water: {', '.join(hydro_hits)} co-produced with O")

    # 2. High-energy / unstable motif (organic peroxide, carbene, strained 3/4-ring alkyne or cumulene)
    unstable_hits: List[str] = []
    for smi in list(lhs.keys()) + list(rhs.keys()):
        m = Chem.MolFromSmiles(smi)
        if m is None:
            continue
        if peroxide_q is not None and m.HasSubstructMatch(peroxide_q) and "organic_peroxide" not in unstable_hits:
            unstable_hits.append("organic_peroxide")
        if _has_carbene(m) and "carbene" not in unstable_hits:
            unstable_hits.append("carbene")
        if _has_strained_ring_unsaturation(m) and "strained_ring_alkyne_or_cumulene" not in unstable_hits:
            unstable_hits.append("strained_ring_alkyne_or_cumulene")
    if unstable_hits:
        flags.append(f"unstable_motif: {', '.join(unstable_hits)}")

    # 3. Net carbon oxidation-state jump with no explicit redox partner
    r_ox = _carbon_ox_sum(lhs)
    p_ox = _carbon_ox_sum(rhs)
    if r_ox is not None and p_ox is not None and p_ox != r_ox:
        redox_set = {canon(s) or s for s in _REDOX_PARTNER_SMILES}
        all_species = set(lhs.keys()) | set(rhs.keys())
        if not (all_species & redox_set):
            flags.append(f"redox_jump_no_partner: net_C_ox_change={p_ox - r_ox:+d}")

    # 4. Multi-copy species (any reactant or product stoichiometric coefficient >= 2)
    if (
        any(k >= 2 for k, _ in lhs_raw)
        or any(k >= 2 for k, _ in rhs_raw)
        or any(v >= 2 for v in lhs.values())
        or any(v >= 2 for v in rhs.values())
    ):
        flags.append("multi_copy: stoichiometric coefficient >= 2")

    return flags


def build_referee_dossier(step: Dict, equation: str, pre_verifier: bool = False,
                          main_product: Optional[str] = None) -> str:
    """Format the referee dossier for the Tier 1 screen and the Tier 2 debate.

    Strictly excludes proposer provenance and rule metadata (n_proposers_agree,
    proposer_families, source, process, rule_match, rule_name).
    """
    from rxnet.chem import balance_check
    s = step or {}
    prof = s.get("thermo_profile") if isinstance(s.get("thermo_profile"), dict) else {}

    dg_298 = s.get("dG_298_kJ") if s.get("dG_298_kJ") is not None else prof.get("dG_298_kJ")
    if dg_298 is None:
        dg_298 = s.get("dG_kJ")
    dg_best = s.get("dG_best_kJ") if s.get("dG_best_kJ") is not None else prof.get("dG_best_kJ")
    best_t = s.get("best_T_K") if s.get("best_T_K") is not None else prof.get("best_T_K")
    best_p = s.get("best_P_bar") if s.get("best_P_bar") is not None else prof.get("best_P_bar")
    energy_cls = (
        s.get("energy_class")
        or s.get("thermo_status")
        or prof.get("status")
        or s.get("thermo")
    )
    thermo_src = s.get("thermo_source") or prof.get("thermo_source")

    raw_bal = balance_check(equation) if equation else {"ok": False}
    raw_bal_ok = bool(raw_bal.get("ok"))

    if pre_verifier and dg_298 is None and dg_best is None and raw_bal_ok:
        parsed = parse_equation(equation)
        if parsed is not None:
            try:
                from rxnet.thermo import reaction_thermo_profile
                r_coef = _merge_side_counts(parsed[0])
                p_coef = _merge_side_counts(parsed[1])
                tgt = canon(main_product) or canon(s.get("product")) or (next(iter(p_coef)) if p_coef else "")
                tp = reaction_thermo_profile(list(r_coef.keys()), list(p_coef.keys()), tgt, r_coef=r_coef, p_coef=p_coef)
                if isinstance(tp, dict):
                    dg_298 = tp.get("dG_298_kJ")
                    dg_best = tp.get("dG_best_kJ")
                    best_t = tp.get("best_T_K")
                    best_p = tp.get("best_P_bar")
                    energy_cls = tp.get("status") or energy_cls
                    thermo_src = tp.get("thermo_source") or thermo_src
            except Exception:
                pass

    def _fmt_val(v, unit: str = "") -> str:
        if v is None:
            return "unavailable"
        return f"{v}{unit}"

    lines: List[str] = []
    if pre_verifier:
        lines.extend([
            "Pre-verifier raw check:",
            "  stage: before the verifier (co-product completion & balancing have not run yet)",
            f"  raw_atom_balance: {'balanced' if raw_bal_ok else 'unbalanced (minor co-products may be completed downstream)'}",
        ])

    if pre_verifier and not raw_bal_ok and dg_298 is None and dg_best is None:
        lines.extend([
            "Thermodynamics:",
            "  status: unavailable (raw unbalanced equation; the verifier has not yet balanced co-products)",
        ])
    else:
        lines.extend([
            "Thermodynamics:",
            f"  dG_298_kJ: {_fmt_val(dg_298, ' kJ/mol')}",
            f"  dG_best_kJ: {_fmt_val(dg_best, ' kJ/mol')} (at best_T_K={_fmt_val(best_t, ' K')}, best_P_bar={_fmt_val(best_p, ' bar')})",
            f"  energy_class: {energy_cls or 'unknown'}",
            f"  thermo_source: {thermo_src or 'unknown'}",
        ])

    if not pre_verifier or s.get("status") not in (None, "", "gated_by_proposer_debate"):
        lines.extend([
            "Verifier:",
            f"  status: {s.get('status') or 'unknown'}",
            f"  coreactants: {', '.join(map(str, s['coreactants'])) if s.get('coreactants') else 'none'}",
            f"  byproducts: {', '.join(map(str, s['byproducts'])) if s.get('byproducts') else 'none'}",
        ])

    if not pre_verifier:
        stoich = {k: s[k] for k in _STOICH_KEYS if k in s and s[k] is not None}
        if stoich:
            stoich_block = format_stoich_facts(stoich, equation=equation)
            if stoich_block:
                lines.append(stoich_block)

    hazards = rdkit_hazard_flags(equation)
    lines.append("RDKit chemical hazard checklist:")
    if hazards:
        for h in hazards:
            lines.append(f"  - {h}")
    else:
        lines.append("  - none detected")

    return "\n".join(lines)


def _extract_json_dict(text: str) -> Optional[Dict]:
    raw = (text or "").strip()
    if not raw:
        return None
    m = re.search(r"\{.*\}", raw, re.S)
    if not m:
        return None
    blob = m.group(0)
    try:
        obj = json.loads(blob)
        return obj if isinstance(obj, dict) else None
    except ValueError:
        idx = raw.find("{")
        if idx >= 0:
            try:
                obj, _ = json.JSONDecoder().raw_decode(raw[idx:])
                return obj if isinstance(obj, dict) else None
            except ValueError:
                return None
        return None


def parse_advocate(text: str) -> Dict:
    """Parse Advocate JSON with safe fallback (detect leading CONCEDE: prefix -> CONCEDE, else DEFEND)."""
    raw = (text or "").strip()
    d = _extract_json_dict(raw)
    if d is None:
        m = re.match(r"^\s*CONCEDE\s*:\s*(.*)$", raw, re.I | re.S)
        if m:
            reason = m.group(1).strip()[:500] or "Advocate conceded."
            return {
                "stance": "CONCEDE",
                "mechanism_summary": "",
                "concession_reason": reason,
                "dominant_alternative_product": None,
                "failure_category": "none",
                "parse_ok": False,
            }
        return {
            "stance": "DEFEND",
            "mechanism_summary": raw[:800],
            "concession_reason": None,
            "dominant_alternative_product": None,
            "failure_category": "none",
            "parse_ok": False,
        }

    stance = str(d.get("stance") or "DEFEND").strip().upper()
    if stance not in _ADVOCATE_STANCES_V5:
        stance = "DEFEND"
    fc = str(d.get("failure_category") or "none").strip()
    if fc not in FAILURES_V5:
        fc = "none"
    conc = d.get("concession_reason")
    conc_str = str(conc).strip()[:500] if conc is not None and str(conc).strip() else None
    alt = d.get("dominant_alternative_product")
    alt_str = str(alt).strip()[:300] if alt is not None and str(alt).strip() else None
    return {
        "stance": stance,
        "mechanism_summary": str(d.get("mechanism_summary") or "")[:800],
        "concession_reason": conc_str,
        "dominant_alternative_product": alt_str,
        "failure_category": fc,
        "parse_ok": True,
    }


def parse_critic(text: str) -> Dict:
    """Parse Critic JSON with safe fallback (defaults objection_strength to 'moderate' on failure)."""
    raw = (text or "").strip()
    d = _extract_json_dict(raw)
    if d is None:
        return {
            "objection_strength": "moderate",
            "main_objection": raw[:800],
            "dominant_alternative_product": None,
            "failure_category": "none",
            "parse_ok": False,
        }

    strength = str(d.get("objection_strength") or "moderate").strip().lower()
    if strength not in _CRITIC_STRENGTHS_V5:
        strength = "moderate"
    fc = str(d.get("failure_category") or "none").strip()
    if fc not in FAILURES_V5:
        fc = "none"
    alt = d.get("dominant_alternative_product")
    alt_str = str(alt).strip()[:300] if alt is not None and str(alt).strip() else None
    return {
        "objection_strength": strength,
        "main_objection": str(d.get("main_objection") or "")[:800],
        "dominant_alternative_product": alt_str,
        "failure_category": fc,
        "parse_ok": True,
    }


def parse_referee(text: str) -> Dict:
    """Parse Referee JSON (screen or debate) and enforce verdict-probability consistency."""
    out = {
        "p_feasible": None,
        "verdict": None,
        "deciding_argument": None,
        "failure_category": None,
        "objection_answered": None,
        "evidence_delta": None,
        "decision": "CLOSE",
        "intervention_type": None,
        "to_advocate": None,
        "to_critic": None,
        "satisfied": True,
        "follow_up": None,
        "parse_ok": False,
        "inconsistent": False,
    }
    d = _extract_json_dict(text)
    if d is None:
        return out
    try:
        p = float(d.get("p_feasible"))
    except (TypeError, ValueError):
        return out
    if not 0.0 <= p <= 1.0:
        return out

    verdict = str(d.get("verdict") or "").strip().lower()
    if verdict not in ("feasible", "infeasible", "uncertain"):
        verdict = "feasible" if p >= 0.70 else ("infeasible" if p < 0.40 else "uncertain")
    if (verdict == "infeasible" and p > 0.5) or (verdict == "feasible" and p < 0.5):
        out["inconsistent"] = True
        return out

    fc = str(d.get("failure_category") or "none").strip()
    if fc not in FAILURES_V5:
        fc = "none"

    ev_delta = str(d.get("evidence_delta") or "opening").strip()
    if ev_delta not in _EVIDENCE_DELTAS_V5:
        ev_delta = "opening"

    decision = str(d.get("decision") or "CLOSE").strip().upper()
    if decision not in ("CLOSE", "STEER_NEXT_ROUND"):
        decision = "CLOSE"

    raw_itype = d.get("intervention_type")
    itype = str(raw_itype).strip() if raw_itype is not None else ""
    if itype not in _INTERVENTION_TYPES_V5:
        itype = "close_debate" if decision == "CLOSE" else None

    raw_adv = d.get("to_advocate")
    to_adv = str(raw_adv).strip()[:400] if raw_adv is not None and str(raw_adv).strip() else None
    raw_crit = d.get("to_critic")
    to_crit = str(raw_crit).strip()[:400] if raw_crit is not None and str(raw_crit).strip() else None

    out.update(
        p_feasible=p,
        verdict=verdict,
        deciding_argument=str(d.get("deciding_argument") or "")[:600],
        failure_category=fc,
        objection_answered=bool(d.get("objection_answered")),
        evidence_delta=ev_delta,
        decision=decision,
        intervention_type=itype,
        to_advocate=to_adv,
        to_critic=to_crit,
        satisfied=(decision == "CLOSE"),
        follow_up=to_adv or to_crit,
        parse_ok=True,
    )
    return out


class Tool2:
    def __init__(self, out_dir: str, model: str = "gpt-6-luna", effort: str = "medium", max_usd: Optional[float] = None,
                 replay: bool = False, workers: int = 10, run_id: Optional[str] = None,
                 include_stoich: bool = True, prompt_dir: Optional[str] = None,
                 stoich_cache_only: bool = False, stoich_cache_path: Optional[str] = None,
                 debater_effort: Optional[str] = "low", shared_cache: bool = False,
                 debater_model: Optional[str] = None):
        """out_dir holds the call log (llm_calls.jsonl) and, when shared_cache=False, the per-run cache (cache/)."""
        self.out_dir, self.workers = out_dir, workers
        self.include_stoich = bool(include_stoich)
        self.prompt_dir = prompt_dir or PROMPTS
        # the no-facts arms (A3_nofacts, a debate without facts) use the no-facts prompts, unless an
        # old prompt folder was asked for explicitly
        self.nofacts_dir = prompt_dir or PROMPTS
        self.stoich_cache_only = bool(stoich_cache_only)
        self.stoich_cache_path = stoich_cache_path or os.path.join(out_dir, "stoich_cache.json")
        self.shared_cache = bool(shared_cache)
        self.cache_dir = os.path.join(REPO_ROOT, "cache", "debate") if self.shared_cache else os.path.join(out_dir, "cache")
        if os.environ.get("RXNET_TOOL2_CACHE_DIR"):   # optional: a separate cache folder
            self.cache_dir = os.environ["RXNET_TOOL2_CACHE_DIR"]
        os.makedirs(out_dir, exist_ok=True)
        os.makedirs(self.cache_dir, exist_ok=True)
        os.environ["RXNET_CACHE_DIR"] = self.cache_dir
        from rxnet.llm import LLM
        self.model, self.effort = model, effort
        if debater_effort is None or str(debater_effort).strip().lower() == "same":
            self.debater_effort = effort
        else:
            self.debater_effort = str(debater_effort).strip().lower()
        # advocate and critic may use a separate (smaller) model; the referee stays on `model`
        self.debater_model = debater_model or model
        self._llm = {}
        self._mk = lambda seed, eff, mdl=None: LLM(mdl or model, eff, out_dir, max_usd, replay,
                                                    run_id=run_id or os.path.basename(out_dir),
                                                    cache_dir=self.cache_dir)
        self.max_usd = max_usd
        self._pd_lock = threading.RLock()
        self._pd_cache_path = os.path.join(self.cache_dir, "proposer_debate_cache.jsonl")
        self._pd_cache: Dict[str, Dict] = {}
        if os.path.exists(self._pd_cache_path):
            try:
                with open(self._pd_cache_path, encoding="utf-8") as f:
                    for line in f:
                        try:
                            rec = json.loads(line)
                            if "k" in rec and "v" in rec:
                                self._pd_cache[rec["k"]] = rec["v"]
                        except Exception:
                            continue
            except Exception:
                pass
        self._v5_lock = threading.RLock()
        self._v5_cache_path = os.path.join(self.cache_dir, "debate_v5_cache.jsonl")
        self._v5_cache: Dict[str, Dict] = {}
        if os.path.exists(self._v5_cache_path):
            try:
                with open(self._v5_cache_path, encoding="utf-8") as f:
                    for line in f:
                        try:
                            rec = json.loads(line)
                            if "k" in rec and "v" in rec:
                                self._v5_cache[rec["k"]] = rec["v"]
                        except Exception:
                            continue
            except Exception:
                pass

    def llm(self, seed: int, effort: Optional[str] = None, model: Optional[str] = None):
        eff = effort or self.effort
        mdl = model or self.model
        key = (seed, eff) if mdl == self.model else (seed, eff, mdl)
        if key not in self._llm:
            l = self._mk(seed, eff) if mdl == self.model else self._mk(seed, eff, mdl)
            l.sample = seed          # a different seed is a different cache entry: an independent answer
            if self._llm:            # one budget and one cache for all seeds/efforts of this run
                first = next(iter(self._llm.values()))
                l.guard, l.cache = first.guard, first.cache
            self._llm[key] = l
        return self._llm[key]

    @property
    def usd(self) -> float:
        return max([l.usd for l in self._llm.values()] or [0.0])

    @property
    def failed_calls(self) -> int:
        return sum(l.errors for l in self._llm.values())

    def _facts(self, equation: str, main_product: Optional[str] = None, stoich: Optional[Dict] = None,
               *, use_stoich: bool) -> str:
        if use_stoich and stoich is None:
            stoich = compute_stoich_facts(equation, cache_only=self.stoich_cache_only,
                                          cache_path=self.stoich_cache_path)
        return reaction_facts(equation, main_product, stoich=stoich if use_stoich else None, include_stoich=False)

    # ------------------------------------------------------------------ arms
    def a6(self, row_id: str, equation: str, seed: int, main_product: Optional[str] = None,
           stoich: Optional[Dict] = None) -> Dict:
        llm = self.llm(seed)
        facts = self._facts(equation, main_product, stoich, use_stoich=self.include_stoich)
        text = llm([{"role": "system", "content": prompt("referee_zero_shot", self.prompt_dir)},
                    {"role": "user", "content": facts}], f"{row_id}:A6:{seed}", row_id)
        return dict(parse_verdict(text), arm="A6", seed=seed, row_id=row_id, calls=1)

    def _run_debate(self, arm_name: str, row_id: str, equation: str, seed: int,
                    main_product: Optional[str], stoich: Optional[Dict],
                    pdir: str, use_stoich: bool) -> Dict:
        ref_llm = self.llm(seed)
        deb_llm = self.llm(seed, effort=self.debater_effort, model=self.debater_model)
        facts = self._facts(equation, main_product, stoich, use_stoich=use_stoich)
        transcript: List[tuple] = []

        def turn(role: str, instruction: str) -> str:
            said = "\n\n".join(f"{who}: {what}" for who, what in transcript)
            user = facts + ("\n\nDebate so far:\n" + said if said else "") + "\n\n" + instruction
            caller = ref_llm if role == "referee" else deb_llm
            text = caller([{"role": "system", "content": prompt(role, pdir)}, {"role": "user", "content": user}],
                          f"{row_id}:{arm_name}:{seed}:{len(transcript)}:{role}", row_id)
            return (text or "").strip()

        transcript.append(("ADVOCATE", turn("advocate", "Give your opening case.")))
        transcript.append(("CRITIC", turn("critic", "Give your main objection to the Advocate's case.")))
        transcript.append(("ADVOCATE", turn("advocate", "Answer the Critic's objection directly.")))
        transcript.append(("CRITIC", turn("critic", "Say whether the Advocate's answer holds, and why.")))
        text = turn("referee", "Give your verdict as the JSON object.")
        ok = all(what for _who, what in transcript)
        v = parse_verdict(text) if ok else parse_verdict("")
        return dict(v, arm=arm_name, seed=seed, row_id=row_id, calls=5,
                    transcript=[{"role": w, "text": t} for w, t in transcript])

    def a3(self, row_id: str, equation: str, seed: int, main_product: Optional[str] = None,
           stoich: Optional[Dict] = None) -> Dict:
        return self._run_debate("A3", row_id, equation, seed, main_product, stoich,
                                self.prompt_dir, self.include_stoich)

    def a3_nofacts(self, row_id: str, equation: str, seed: int, main_product: Optional[str] = None,
                   stoich: Optional[Dict] = None) -> Dict:
        return self._run_debate("A3_nofacts", row_id, equation, seed, main_product, None, self.nofacts_dir, False)

    @staticmethod
    def _canonical_eq_key(equation: str, main_product: Optional[str], include_stoich: bool, seed: int,
                          require_balanced: bool = False) -> str:
        parsed = parse_equation(equation)
        if parsed is not None:
            def _norm_side(side):
                merged: Dict[str, int] = {}
                for k, smi in side:
                    c = canon(smi) or smi
                    merged[c] = merged.get(c, 0) + int(k)
                return sorted(merged.items())
            canon_eq = {"r": _norm_side(parsed[0]), "p": _norm_side(parsed[1])}
        else:
            canon_eq = equation.strip()
        mp = (canon(main_product) or main_product or "") if main_product else ""
        blob = json.dumps({"eq": canon_eq, "mp": mp, "stoich": bool(include_stoich),
                           "seed": int(seed), "req_bal": bool(require_balanced)}, sort_keys=True)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]

    def proposer_debate(self, row_id: str, equation: str, seed: int = 2026,
                        main_product: Optional[str] = None, stoich: Optional[Dict] = None,
                        proposal_rationale: Optional[str] = None, max_rounds: int = 5,
                        rounds: Optional[int] = None,
                        include_stoich: Optional[bool] = None,
                        require_balanced: bool = False) -> Dict:
        """Dynamic early-exit Proposer (Advocate) -> Critic -> Referee debate at proposal time (pre-verifier by default).
        Runs round by round up to max_rounds (default 5), exiting as soon as the Referee
        returns parse_ok=True and satisfied=True (or at r == max_rounds)."""
        if rounds is not None:
            max_rounds = rounds
        max_rounds = max(1, int(max_rounds))
        use_stoich = (self.include_stoich if include_stoich is None else bool(include_stoich)) and require_balanced
        eq_hash = self._canonical_eq_key(equation, main_product, use_stoich, seed, require_balanced=require_balanced)

        with self._pd_lock:
            # equal-spend comparisons (RXNET_NOTIONAL_BUDGET=1) replay a debate call by call from the LLM cache, so
            # every replayed call is charged its recorded price; the whole-debate shortcut would charge nothing.
            cached = None if os.environ.get("RXNET_NOTIONAL_BUDGET") == "1" else self._pd_cache.get(eq_hash)
        if cached is not None:
            return dict(cached, row_id=row_id, calls=0, cache_hit=True)

        ref_llm = self.llm(seed)
        deb_llm = self.llm(seed, effort=self.debater_effort, model=self.debater_model)
        pdir = self.prompt_dir if use_stoich else self.nofacts_dir
        facts = reaction_facts(equation, main_product, stoich=stoich if use_stoich else None,
                               include_stoich=use_stoich, require_balanced=require_balanced)
        transcript: List[tuple] = []
        last_follow_up: Optional[str] = None
        v: Dict = parse_verdict("")
        rounds_used = 0

        def turn(r_idx: int, role: str, instruction: str) -> str:
            said = "\n\n".join(f"{who}: {what}" for who, what in transcript)
            user = facts + ("\n\nDebate so far:\n" + said if said else "") + "\n\n" + instruction
            caller = ref_llm if role == "referee" else deb_llm
            text = caller([{"role": "system", "content": prompt(role, pdir)}, {"role": "user", "content": user}],
                          f"{eq_hash}:PD:{seed}:r{r_idx}:{role}", row_id)
            return (text or "").strip()

        for r in range(1, max_rounds + 1):
            rounds_used = r
            if r == 1:
                prop_instr = "Give your opening case for why this proposed reaction is feasible. Keep your response concise (<= 100 words)."
                if proposal_rationale:
                    prop_instr = f"Proposer context: {proposal_rationale}\n{prop_instr}"
                critic_instr = "Give your main objection to the Proposer's case. Keep your response concise (<= 100 words)."
            else:
                if last_follow_up:
                    prop_instr = (f"Answer the Critic's objection and the Referee's follow-up ({last_follow_up}) directly. "
                                  "Keep your response concise (<= 100 words).")
                else:
                    prop_instr = "Answer the Critic's objection directly. Keep your response concise (<= 100 words)."
                critic_instr = "Evaluate whether the Proposer's reply resolves your objection, and explain why. Keep your response concise (<= 100 words)."

            transcript.append(("PROPOSER", turn(r, "advocate", prop_instr)))
            transcript.append(("CRITIC", turn(r, "critic", critic_instr)))

            if r < max_rounds:
                ref_instr = (
                    'Give your verdict as the JSON object, also including "satisfied": true|false '
                    '(true if you have enough evidence to decide now, false if another round is needed) '
                    'and optional "follow_up": "..." (a concise question for the next round if satisfied is false).'
                )
            else:
                ref_instr = (
                    f'This is the final round (round {r} of {max_rounds}). '
                    'Give your final verdict as the JSON object, including "satisfied": true.'
                )
            ref_text = turn(r, "referee", ref_instr)
            ok = all(what for _who, what in transcript)
            v = parse_verdict(ref_text) if ok else parse_verdict("")
            last_follow_up = v.get("follow_up")
            if (v["parse_ok"] and v["satisfied"]) or r == max_rounds:
                break

        n_calls = len(transcript) + rounds_used
        result = dict(
            v,
            arm=f"proposer_debate_r{rounds_used}",
            seed=seed,
            row_id=row_id,
            rounds=rounds_used,
            rounds_used=rounds_used,
            max_rounds=max_rounds,
            calls=n_calls,
            early_exit=(rounds_used < max_rounds),
            cache_hit=False,
            transcript=[{"role": w, "text": t} for w, t in transcript],
        )
        if v["parse_ok"]:
            with self._pd_lock:
                self._pd_cache[eq_hash] = dict(result)
                try:
                    os.makedirs(os.path.dirname(self._pd_cache_path), exist_ok=True)
                    with open(self._pd_cache_path, "a", encoding="utf-8") as f:
                        f.write(json.dumps({"k": eq_hash, "v": result}) + "\n")
                except Exception:
                    pass
        return result

    def _preannotate_stoich(self, rows: List[Dict]) -> None:
        from rxnet.chem import balance_check
        from rxnet.verifier import completerxn as SC
        todo_recs, todo_rows = [], []
        for r in rows:
            if r.get("stoich_signal"):
                continue
            eq = r.get("equation") or ""
            parsed = parse_equation(eq) if eq else None
            if parsed is None or not balance_check(eq)["ok"]:
                continue
            rec = {
                "rxn": eq,
                "final_equation": eq,
                "status": "balanced",
                "reac": _expand_side_smiles(parsed[0]),
                "prod": _expand_side_smiles(parsed[1]),
            }
            todo_recs.append(rec)
            todo_rows.append(r)
        if todo_recs:
            SC.annotate_steps(todo_recs, completerxn="on", cache_only=self.stoich_cache_only,
                              cache_path=self.stoich_cache_path)
            for r, rec in zip(todo_rows, todo_recs):
                for k in _STOICH_KEYS:
                    if k in rec:
                        r[k] = rec[k]

    def run(self, rows: List[Dict], arms=("A6", "A3"), seeds=SEEDS, log=print) -> List[Dict]:
        """rows: [{row_id, equation, ...}]. -> one verdict record per (row, arm, seed)."""
        if self.include_stoich and any(arm != "A3_nofacts" for arm in arms):
            self._preannotate_stoich(rows)
        jobs = [(r, arm, seed) for arm in arms for seed in seeds for r in rows]
        fn = {"A6": self.a6, "A3": self.a3, "A3_nofacts": self.a3_nofacts}

        def one(job):
            r, arm, seed = job
            try:
                stoich = {k: r[k] for k in _STOICH_KEYS if k in r} if (self.include_stoich and arm != "A3_nofacts" and "stoich_signal" in r) else None
                return fn[arm](r["row_id"], r["equation"], seed, r.get("main_product"), stoich=stoich)
            except Exception as e:   # one odd row must not stop the run; it is reported as unreadable
                return dict(parse_verdict(""), arm=arm, seed=seed, row_id=r["row_id"], calls=0, error=repr(e))

        with ThreadPoolExecutor(max_workers=max(1, self.workers)) as ex:
            out = list(ex.map(one, jobs))
        log(f"debate: {len(out)} verdicts, {sum(1 for o in out if not o['parse_ok'])} unreadable, "
            f"{self.failed_calls} failed calls, {self.usd:.4f} USD")
        return out

    # ------------------------------------------------------------------ tiered screening & steered debate
    @staticmethod
    def _v5_cache_key(kind: str, equation: str, main_product: Optional[str],
                      dossier_text: str, seed: int, corroborated: bool = False,
                      require_balanced: bool = False) -> str:
        parsed = parse_equation(equation)
        if parsed is not None:
            def _norm_side(side):
                merged: Dict[str, int] = {}
                for k, smi in side:
                    c = canon(smi) or smi
                    merged[c] = merged.get(c, 0) + int(k)
                return sorted(merged.items())
            canon_eq = {"r": _norm_side(parsed[0]), "p": _norm_side(parsed[1])}
        else:
            canon_eq = (equation or "").strip()
        mp = (canon(main_product) or main_product or "") if main_product else ""
        blob = json.dumps(
            {
                "v": "v5",
                "kind": str(kind),
                "eq": canon_eq,
                "mp": mp,
                "dossier": dossier_text or "",
                "seed": int(seed),
                "corroborated": bool(corroborated),
                "req_bal": bool(require_balanced),
            },
            sort_keys=True,
        )
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]

    def _v5_cache_get(self, key: str) -> Optional[Dict]:
        if os.environ.get("RXNET_NOTIONAL_BUDGET") == "1":
            return None
        with self._v5_lock:
            return self._v5_cache.get(key)

    def _v5_cache_put(self, key: str, result: Dict) -> None:
        with self._v5_lock:
            self._v5_cache[key] = dict(result)
            try:
                os.makedirs(os.path.dirname(self._v5_cache_path), exist_ok=True)
                with open(self._v5_cache_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps({"k": key, "v": result}) + "\n")
            except Exception:
                pass

    def screen(self, row_id: str, equation: str, main_product: Optional[str] = None,
                  dossier_text: str = "", seed: int = 2026,
                  require_balanced: bool = False) -> Dict:
        """Tier 1: one referee call, with the dossier."""
        cache_k = self._v5_cache_key(
            "screen", equation, main_product, dossier_text, seed,
            corroborated=False, require_balanced=require_balanced,
        )
        cached = self._v5_cache_get(cache_k)
        if cached is not None:
            return dict(cached, row_id=row_id, calls=0, cache_hit=True)

        ref_llm = self.llm(seed)
        facts = reaction_facts(equation, main_product, stoich=None, include_stoich=False, require_balanced=require_balanced)
        user = facts + (f"\n\nPrivileged Referee Dossier:\n{dossier_text}" if dossier_text else "")
        user += "\n\nEvaluate feasibility and respond with the strict JSON object only."
        text = ref_llm(
            [{"role": "system", "content": prompt("referee_screen", PROMPTS_V5)}, {"role": "user", "content": user}],
            f"{cache_k}:V5_SCREEN:{seed}",
            row_id,
        )
        v = parse_referee(text or "")
        result = dict(v, arm="screen_v5", seed=seed, row_id=row_id, calls=1, cache_hit=False)
        if v["parse_ok"]:
            self._v5_cache_put(cache_k, result)
        return result

    def debate(self, row_id: str, equation: str, main_product: Optional[str] = None,
                  dossier_text: str = "", n_proposers_agree: int = 1,
                  seed: int = 2026, max_rounds: int = 2,
                  require_balanced: bool = False) -> Dict:
        """Tier 2: advocate and critic (blinded), then the referee, which also sees the dossier."""
        max_rounds = min(3, max(1, int(max_rounds)))
        corroborated = int(n_proposers_agree or 1) >= 2
        cache_k = self._v5_cache_key(
            "debate", equation, main_product, dossier_text, seed,
            corroborated=corroborated, require_balanced=require_balanced,
        )
        cached = self._v5_cache_get(cache_k)
        if cached is not None:
            return dict(cached, row_id=row_id, calls=0, cache_hit=True)

        ref_llm = self.llm(seed)
        deb_llm = self.llm(seed, effort=self.debater_effort, model=self.debater_model)
        facts = reaction_facts(equation, main_product, stoich=None, include_stoich=False, require_balanced=require_balanced)
        transcript: List[Dict[str, str]] = []
        intervention_history: List[str] = []
        calls = 0

        def _said() -> str:
            return "\n\n".join(f"{t['role']}: {t['text']}" for t in transcript)

        def _call(role: str, r_idx: int, instruction: str, include_dossier: bool = False) -> str:
            nonlocal calls
            said = _said()
            parts = [facts]
            if include_dossier and dossier_text:
                parts.append(f"Privileged Referee Dossier:\n{dossier_text}")
            if said:
                parts.append(f"Debate so far:\n{said}")
            parts.append(instruction)
            user = "\n\n".join(parts)
            caller = ref_llm if role == "referee" else deb_llm
            calls += 1
            text = caller(
                [{"role": "system", "content": prompt(role, PROMPTS_V5)}, {"role": "user", "content": user}],
                f"{cache_k}:V5:{seed}:r{r_idx}:{role}",
                row_id,
            )
            return (text or "").strip()

        adv_stance: Optional[str] = None
        critic_strength: Optional[str] = None
        early_exit_reason: Optional[str] = None
        rounds_used = 0
        prev_p: Optional[float] = None
        v: Dict = parse_referee("")

        for r in range(1, max_rounds + 1):
            rounds_used = r
            if r == 1:
                adv_instr = "Give your opening case as the strict JSON object only."
            else:
                steer_adv = v.get("to_advocate")
                if steer_adv:
                    adv_instr = (
                        f"Referee's targeted instruction for you: {steer_adv}\n"
                        "Address the Critic's objection and the Referee's instruction directly, "
                        "using CONCEDE or PARTIAL_CONCEDE if warranted. Respond with the strict JSON object only."
                    )
                else:
                    adv_instr = (
                        "Answer the Critic's objection directly, using CONCEDE or PARTIAL_CONCEDE if warranted. "
                        "Respond with the strict JSON object only."
                    )

            adv_text = _call("advocate", r, adv_instr, include_dossier=False)
            transcript.append({"role": "ADVOCATE", "text": adv_text})
            adv = parse_advocate(adv_text)
            adv_stance = adv["stance"]

            if adv_stance == "CONCEDE":
                if not corroborated:
                    result = {
                        "p_feasible": 0.08,
                        "verdict": "infeasible",
                        "deciding_argument": adv.get("concession_reason") or adv.get("mechanism_summary") or "Advocate conceded infeasibility.",
                        "failure_category": adv["failure_category"],
                        "objection_answered": False,
                        "evidence_delta": "opening" if r == 1 else "new_selectivity_argument",
                        "decision": "CLOSE",
                        "intervention_type": "close_debate",
                        "to_advocate": None,
                        "to_critic": None,
                        "satisfied": True,
                        "follow_up": None,
                        "parse_ok": True,
                        "inconsistent": False,
                        "arm": f"debate_v5_r{rounds_used}",
                        "seed": seed,
                        "row_id": row_id,
                        "rounds_used": rounds_used,
                        "max_rounds": max_rounds,
                        "calls": calls,
                        "early_exit_reason": "advocate_conceded",
                        "advocate_stance": adv_stance,
                        "critic_objection_strength": critic_strength,
                        "intervention_history": intervention_history,
                        "cache_hit": False,
                        "transcript": transcript,
                    }
                    self._v5_cache_put(cache_k, result)
                    return result

                ref_text = _call(
                    "referee",
                    r,
                    "The Advocate conceded, but multiple independent proposers agreed on this step. "
                    "Check the Advocate's concession against the reaction facts and Privileged Referee Dossier, "
                    "and return your final verdict as the strict JSON object only.",
                    include_dossier=True,
                )
                v = parse_referee(ref_text)
                if v.get("intervention_type"):
                    intervention_history.append(v["intervention_type"])
                early_exit_reason = "advocate_conceded_referee_checked"
                break

            if r == 1:
                crit_instr = "Give your main objection to the Advocate's case as the strict JSON object only."
            else:
                steer_crit = v.get("to_critic")
                if steer_crit:
                    crit_instr = (
                        f"Referee's targeted instruction for you: {steer_crit}\n"
                        "Evaluate whether the Advocate's reply resolves your objection and follow the Referee's instruction. "
                        "Respond with the strict JSON object only."
                    )
                else:
                    crit_instr = "Say whether the Advocate's reply resolves your objection, and why. Respond with the strict JSON object only."

            crit_text = _call("critic", r, crit_instr, include_dossier=False)
            transcript.append({"role": "CRITIC", "text": crit_text})
            critic = parse_critic(crit_text)
            critic_strength = critic["objection_strength"]
            force_close = critic_strength in ("none", "weak")

            prev_p = v.get("p_feasible") if r >= 2 else None
            ref_instr = (
                "Evaluate the debate and Privileged Referee Dossier, and respond with the strict JSON object only."
                if r < max_rounds
                else f"This is the final round (round {r} of {max_rounds}). Give your final verdict with decision='CLOSE' as the strict JSON object only."
            )
            ref_text = _call("referee", r, ref_instr, include_dossier=True)
            v = parse_referee(ref_text)
            if v.get("intervention_type"):
                intervention_history.append(v["intervention_type"])

            p = v.get("p_feasible")
            if force_close:
                early_exit_reason = "weak_critic_objection"
            elif p is not None and p <= 0.35:
                early_exit_reason = "confident_infeasible"
            elif p is not None and p >= 0.80:
                early_exit_reason = "confident_feasible"
            elif adv_stance == "PARTIAL_CONCEDE":
                early_exit_reason = "partial_concede"
            elif v.get("intervention_type") == "halt_speculation":
                early_exit_reason = "referee_halted"
            elif v.get("evidence_delta") in ("repetitive_or_speculative", "unresolved_empirical"):
                early_exit_reason = "no_new_evidence"
            elif v.get("decision") == "CLOSE":
                early_exit_reason = "referee_closed"
            elif v.get("intervention_type") in ("halt_speculation", "close_debate"):
                early_exit_reason = "referee_halted"
            elif r >= 2 and prev_p is not None and p is not None and abs(p - prev_p) < 0.08:
                early_exit_reason = "diminishing_returns"
            elif r >= max_rounds:
                early_exit_reason = "max_rounds"

            if early_exit_reason is not None:
                break

        result = dict(
            v,
            arm=f"debate_v5_r{rounds_used}",
            seed=seed,
            row_id=row_id,
            rounds_used=rounds_used,
            max_rounds=max_rounds,
            calls=calls,
            early_exit_reason=early_exit_reason,
            advocate_stance=adv_stance,
            critic_objection_strength=critic_strength,
            intervention_history=intervention_history,
            cache_hit=False,
            transcript=transcript,
        )
        if v["parse_ok"]:
            self._v5_cache_put(cache_k, result)
        return result

    def tiered_gate(self, row_id: str, equation: str, main_product: Optional[str] = None,
                       step_meta: Optional[Dict] = None, seed: int = 2026,
                       tier1_accept: float = 0.82, tier1_reject: float = 0.35,
                       join_threshold: float = 0.72, max_rounds: int = 2,
                       require_balanced: bool = False) -> Dict:
        """Tier 1 referee screen, and Tier 2 debate for the lines the screen is unsure about."""
        meta = step_meta or {}
        dossier_text = build_referee_dossier(
            meta, equation, pre_verifier=not require_balanced, main_product=main_product,
        )
        n_proposers_agree = int(meta.get("n_proposers_agree") or 1)

        scr = self.screen(
            row_id, equation, main_product=main_product, dossier_text=dossier_text,
            seed=seed, require_balanced=require_balanced,
        )
        p_screen = scr.get("p_feasible")
        v_screen = scr.get("verdict")

        if p_screen is not None and p_screen >= tier1_accept and v_screen == "feasible":
            return {
                "p_final": p_screen,
                "p_feasible": p_screen,
                "verdict": v_screen,
                "deciding_argument": scr.get("deciding_argument"),
                "failure_category": scr.get("failure_category"),
                "gate_tier": "screen_accept",
                "screen_p_feasible": p_screen,
                "debate_p_feasible": None,
                "passed": True,
                "early_exit_reason": "screen_auto_accept",
                "advocate_stance": None,
                "critic_objection_strength": None,
                "intervention_history": [],
                "rounds_used": 0,
                "calls": scr.get("calls", 0),
                "transcript": [],
                "referee_dossier_summary": dossier_text,
            }

        if p_screen is not None and p_screen <= tier1_reject and v_screen == "infeasible" and n_proposers_agree < 2:
            return {
                "p_final": p_screen,
                "p_feasible": p_screen,
                "verdict": v_screen,
                "deciding_argument": scr.get("deciding_argument"),
                "failure_category": scr.get("failure_category"),
                "gate_tier": "screen_reject",
                "screen_p_feasible": p_screen,
                "debate_p_feasible": None,
                "passed": False,
                "early_exit_reason": "screen_auto_reject",
                "advocate_stance": None,
                "critic_objection_strength": None,
                "intervention_history": [],
                "rounds_used": 0,
                "calls": scr.get("calls", 0),
                "transcript": [],
                "referee_dossier_summary": dossier_text,
            }

        deb = self.debate(
            row_id,
            equation,
            main_product=main_product,
            dossier_text=dossier_text,
            n_proposers_agree=n_proposers_agree,
            seed=seed,
            max_rounds=max_rounds,
            require_balanced=require_balanced,
        )
        p_final = deb.get("p_feasible")
        verdict = deb.get("verdict")
        early_exit_reason = deb.get("early_exit_reason")
        rounds_used = deb.get("rounds_used", 0)
        gate_tier = "advocate_conceded" if early_exit_reason == "advocate_conceded" else f"debate_r{rounds_used}"
        passed = bool(
            p_final is not None
            and p_final >= join_threshold
            and verdict != "infeasible"
            and early_exit_reason != "advocate_conceded"
        )
        return {
            "p_final": p_final,
            "p_feasible": p_final,
            "verdict": verdict,
            "deciding_argument": deb.get("deciding_argument"),
            "failure_category": deb.get("failure_category"),
            "gate_tier": gate_tier,
            "screen_p_feasible": p_screen,
            "debate_p_feasible": p_final,
            "passed": passed,
            "early_exit_reason": early_exit_reason,
            "advocate_stance": deb.get("advocate_stance"),
            "critic_objection_strength": deb.get("critic_objection_strength"),
            "intervention_history": deb.get("intervention_history", []),
            "rounds_used": rounds_used,
            "calls": scr.get("calls", 0) + deb.get("calls", 0),
            "transcript": deb.get("transcript", []),
            "referee_dossier_summary": dossier_text,
        }
