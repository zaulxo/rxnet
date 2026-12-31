"""Well-formedness and stoichiometry verifier for rxnet."""
from __future__ import annotations

import math
from collections import Counter
from functools import reduce
from typing import Any, Optional

import numpy as np
from rdkit import Chem, RDLogger
from scipy.optimize import Bounds, LinearConstraint, milp

from rxnet.chem import canon
from .reaction_types import classify

RDLogger.DisableLog("rdApp.*")

# Known canonical SMILES to common chemical names
KNOWN_NAMES = {
    canon("O"): "water",
    canon("[H][H]"): "hydrogen",
    canon("O=O"): "oxygen",
    canon("O=C=O"): "carbon dioxide",
    canon("[C-]#[O+]"): "carbon monoxide",
    canon("Cl"): "hydrogen chloride",
    canon("ClCl"): "chlorine",
    canon("CO"): "methanol",
    canon("CCO"): "ethanol",
    canon("CC(=O)O"): "acetic acid",
    canon("CC(C)=O"): "acetone",
    canon("N"): "ammonia",
    canon("[N-]=[N+]=O"): "nitrous oxide",
    canon("[Cl-].[Na+]"): "sodium chloride",
    canon("N#N"): "nitrogen",
    canon("OO"): "hydrogen peroxide",
}

OXIDANTS = {
    canon("O=O"),
    canon("OO"),
    canon("O=[N+]([O-])O"),
    canon("O[N+](=O)[O-]"),
}

COPRODUCTS_STRICT = {
    "water": canon("O"),
    "CO2": canon("O=C=O"),
    "H2": canon("[H][H]"),
    "N2O": canon("[N-]=[N+]=O"),
    "HCl": canon("Cl"),
    "NaCl": canon("[Cl-].[Na+]"),
    "methanol": canon("CO"),
    "ethanol": canon("CCO"),
    "acetic_acid": canon("CC(=O)O"),
    "acetone": canon("CC(C)=O"),
    "NH3": canon("N"),
}


def is_oxidant(smi: str) -> bool:
    c = canon(smi)
    if c in OXIDANTS:
        return True
    if "OO" in smi or "[O][O]" in smi:
        return True
    return False


def canon_salt(smi: str) -> Optional[str]:
    """Canonicalize a molecule or salt, sorting disconnected fragments canonically."""
    if not smi:
        return None
    c = canon(smi.strip())
    if c is not None and "." in c:
        frags = [canon(f.strip()) for f in c.split(".") if f.strip()]
        return ".".join(sorted(frags))
    return c


def pair_ions(species_list: list[str]) -> tuple[Optional[list[str]], Optional[str]]:
    """Pair cations and anions into neutral salt nodes."""
    neutrals = []
    pos = []
    neg = []
    for s in species_list:
        if not s:
            continue
        frags = s.split(".")
        for frag in frags:
            frag = frag.strip()
            if not frag:
                continue
            m = Chem.MolFromSmiles(frag)
            if m is None:
                return None, "smiles_unparsable"
            q = Chem.GetFormalCharge(m)
            c = canon(frag)
            if q == 0:
                neutrals.append(c)
            elif q > 0:
                pos.append((q, c))
            else:
                neg.append((-q, c))

    pos.sort(key=lambda x: x[1])
    neg.sort(key=lambda x: x[1])

    paired = []
    while pos and neg:
        cur_pos_frags = []
        cur_neg_frags = []
        q_pos_total = 0
        q_neg_total = 0
        while pos or neg:
            if q_pos_total <= q_neg_total and pos:
                qp, cp = pos.pop(0)
                cur_pos_frags.append(cp)
                q_pos_total += qp
            elif neg:
                qn, cn = neg.pop(0)
                cur_neg_frags.append(cn)
                q_neg_total += qn
            else:
                break
            if q_pos_total == q_neg_total and q_pos_total > 0:
                all_frags = cur_pos_frags + cur_neg_frags
                combined = canon_salt(".".join(all_frags))
                paired.append(combined)
                break
        else:
            if q_pos_total != q_neg_total:
                return None, "lone_ion"

    if pos or neg:
        return None, "lone_ion"
    return neutrals + paired, None


def formula(species: list[str]) -> Optional[Counter]:
    c = Counter()
    for s in species:
        m = Chem.MolFromSmiles(s)
        if m is None:
            return None
        m = Chem.AddHs(m)
        for a in m.GetAtoms():
            c[a.GetSymbol()] += 1
        c["__charge__"] += Chem.GetFormalCharge(m)
    return c


def get_ester_acetal_alkoxy_carbons(mol: Chem.Mol) -> set[int]:
    """Find carbon counts of alkoxy groups (-OR) leaving from ester or acetal reactants."""
    patt_ester = Chem.MolFromSmarts("[CX3](=O)[OX2][CX4]")
    patt_acetal = Chem.MolFromSmarts("[CX4]([OX2][CX4])[OX2][CX4]")
    alkoxy_c_counts = set()

    for match in mol.GetSubstructMatches(patt_ester):
        c_carbonyl, o_bridge, c_alkyl = match[0], match[2], match[3]
        visited = {c_carbonyl, o_bridge}
        queue = [c_alkyl]
        c_count = 0
        is_pure_alkyl = True
        while queue:
            curr = queue.pop(0)
            if curr in visited:
                continue
            visited.add(curr)
            a = mol.GetAtomWithIdx(curr)
            if a.GetSymbol() == "C":
                c_count += 1
            elif a.GetSymbol() != "H":
                is_pure_alkyl = False
            for nbr in a.GetNeighbors():
                if nbr.GetIdx() not in visited:
                    queue.append(nbr.GetIdx())
        if is_pure_alkyl and c_count > 0:
            alkoxy_c_counts.add(c_count)

    for match in mol.GetSubstructMatches(patt_acetal):
        for o_bridge, c_alkyl in [(match[1], match[2]), (match[3], match[4])]:
            visited = {match[0], o_bridge}
            queue = [c_alkyl]
            c_count = 0
            is_pure_alkyl = True
            while queue:
                curr = queue.pop(0)
                if curr in visited:
                    continue
                visited.add(curr)
                a = mol.GetAtomWithIdx(curr)
                if a.GetSymbol() == "C":
                    c_count += 1
                elif a.GetSymbol() != "H":
                    is_pure_alkyl = False
                for nbr in a.GetNeighbors():
                    if nbr.GetIdx() not in visited:
                        queue.append(nbr.GetIdx())
            if is_pure_alkyl and c_count > 0:
                alkoxy_c_counts.add(c_count)

    return alkoxy_c_counts


def has_acetyl_group(mol: Chem.Mol) -> bool:
    """Check if molecule contains an acetate, acetic anhydride, or acetyl chloride group."""
    patt = Chem.MolFromSmarts("CC(=O)[O,Cl]")
    return mol.HasSubstructMatch(patt)


def is_dimer_cracking(r_species: list[str], tgt_can: str) -> bool:
    """Check if transformation is explicit cracking of a dimer into its monomer (e.g. DCPD -> 2 CPD)."""
    if len(r_species) != 1:
        return False
    r_mol = Chem.MolFromSmiles(r_species[0])
    p_mol = Chem.MolFromSmiles(tgt_can)
    if not r_mol or not p_mol:
        return False
    r_mol = Chem.AddHs(r_mol)
    p_mol = Chem.AddHs(p_mol)
    r_counts: dict[str, int] = {}
    p_counts: dict[str, int] = {}
    for a in r_mol.GetAtoms():
        r_counts[a.GetSymbol()] = r_counts.get(a.GetSymbol(), 0) + 1
    for a in p_mol.GetAtoms():
        p_counts[a.GetSymbol()] = p_counts.get(a.GetSymbol(), 0) + 1
    if set(r_counts.keys()) != set(p_counts.keys()):
        return False
    return all(r_counts[k] == 2 * p_counts[k] for k in r_counts)


def is_kolbe_coupling(rxn_type: str, r_species: list[str], tgt_can: str, names: str = "", process: str = "") -> bool:
    """Check if reaction is Kolbe-type decarboxylative coupling (2 acid -> 1 product + 2 CO2 + H2)."""
    text = (names or "") + " " + (process or "")
    if rxn_type == "electrochemical" or "kolbe" in text.lower():
        return True
    if len(r_species) == 1:
        r_mol = Chem.MolFromSmiles(r_species[0])
        p_mol = Chem.MolFromSmiles(tgt_can)
        if r_mol and p_mol:
            patt_acid = Chem.MolFromSmarts("C(=O)[O;H,-]")
            if r_mol.HasSubstructMatch(patt_acid):
                r_c = sum(1 for a in r_mol.GetAtoms() if a.GetSymbol() == "C")
                p_c = sum(1 for a in p_mol.GetAtoms() if a.GetSymbol() == "C")
                if 2 * (r_c - 1) == p_c:
                    return True
    return False


def solve_balance_milp(
    reac_species: list[str],
    prod_species: list[str],
    target_smi: str,
    max_coef: int = 12,
    main_r_smi: Optional[str] = None,
    max_main_r_ratio: Optional[float] = None,
) -> Optional[tuple[list[int], list[int]]]:
    """Integer Diophantine balance: sum_r c_r * A_r == sum_p c_p * A_p."""
    forms_r = [formula([s]) for s in reac_species]
    forms_p = [formula([s]) for s in prod_species]
    if any(f is None for f in forms_r + forms_p):
        return None

    all_keys = sorted(set().union(*[f.keys() - {"__charge__"} for f in forms_r + forms_p]))
    nr, np_cnt = len(reac_species), len(prod_species)
    n_vars = nr + np_cnt

    A = []
    for k in all_keys:
        row = []
        for f in forms_r:
            row.append(f.get(k, 0))
        for f in forms_p:
            row.append(-f.get(k, 0))
        A.append(row)
    A = np.array(A, dtype=float)

    lb = np.ones(n_vars)
    ub = np.full(n_vars, float(max_coef))

    # Apply ratio constraint: c[main_r] - max_main_r_ratio * c[target] <= 0
    if main_r_smi and max_main_r_ratio is not None and target_smi:
        try:
            main_r_idx = reac_species.index(main_r_smi)
            tgt_idx = nr + prod_species.index(target_smi)
            ratio_row = np.zeros(n_vars)
            ratio_row[main_r_idx] = 1.0
            ratio_row[tgt_idx] = -float(max_main_r_ratio)
            A_all = np.vstack([A, ratio_row])
            lhs = np.concatenate([np.zeros(len(all_keys)), [-np.inf]])
            rhs = np.concatenate([np.zeros(len(all_keys)), [0.0]])
        except ValueError:
            A_all = A
            lhs = np.zeros(len(all_keys))
            rhs = np.zeros(len(all_keys))
    else:
        A_all = A
        lhs = np.zeros(len(all_keys))
        rhs = np.zeros(len(all_keys))

    c_obj = np.ones(n_vars)
    constraints = LinearConstraint(A_all, lhs, rhs)
    integrality = np.ones(n_vars)
    bounds = Bounds(lb, ub)

    res = milp(c=c_obj, integrality=integrality, constraints=constraints, bounds=bounds)
    if res.success:
        coeffs = [int(round(x)) for x in res.x]
        if np.all(A @ np.array(coeffs) == 0):
            rc, pc = coeffs[:nr], coeffs[nr:]
            g = reduce(math.gcd, rc + pc)
            rc_simp = [c // g for c in rc]
            pc_simp = [c // g for c in pc]
            return rc_simp, pc_simp
    return None


def format_equation(
    r_species: list[str],
    r_coeffs: list[int],
    p_species: list[str],
    p_coeffs: list[int],
    names_map: Optional[dict[str, str]] = None,
) -> str:
    """Format balanced chemical equation using SMILES or common chemical names."""
    names_dict = dict(KNOWN_NAMES)
    if names_map:
        names_dict.update(names_map)

    def side_str(species_list, coeff_list):
        terms = []
        for s, c in zip(species_list, coeff_list):
            nm = names_dict.get(s, s)
            terms.append(f"{c} {nm}" if c > 1 else nm)
        return " + ".join(terms)

    return f"{side_str(r_species, r_coeffs)} -> {side_str(p_species, p_coeffs)}"


def format_equation_smiles(
    r_species: list[str],
    r_coeffs: list[int],
    p_species: list[str],
    p_coeffs: list[int],
) -> str:
    """Format balanced chemical equation in SMILES."""
    left = " + ".join(f"{c} {s}" if c > 1 else s for s, c in zip(r_species, r_coeffs))
    right = " + ".join(f"{c} {s}" if c > 1 else s for s, c in zip(p_species, p_coeffs))
    return f"{left} >> {right}"




def solve_balance_strict(reac_species: list[str], prod_species: list[str], target_smi: str, max_coef: int = 8):
    """Integer Diophantine balance with target coefficient capped at <= 2 (used by thermo)."""
    forms_r = [formula([s]) for s in reac_species]
    forms_p = [formula([s]) for s in prod_species]
    if any(f is None for f in forms_r + forms_p):
        return None
    all_keys = sorted(set().union(*[f.keys() - {"__charge__"} for f in forms_r + forms_p]))
    nr, np_cnt = len(reac_species), len(prod_species)
    n_vars = nr + np_cnt
    A = []
    for k in all_keys:
        A.append([f.get(k, 0) for f in forms_r] + [-f.get(k, 0) for f in forms_p])
    A_arr = np.array(A, dtype=float)
    lb = np.ones(n_vars)
    ub = np.full(n_vars, float(max_coef))
    for j, p in enumerate(prod_species):
        if p == target_smi:
            ub[nr + j] = 2.0
    res = milp(c=np.ones(n_vars), integrality=np.ones(n_vars), constraints=LinearConstraint(A_arr, 0.0, 0.0), bounds=Bounds(lb, ub))
    if res.success:
        coeffs = [int(round(x)) for x in res.x]
        if np.all(A_arr @ np.array(coeffs) == 0):
            return coeffs[:nr], coeffs[nr:]
    return None


def check_formula_balance(smiles_list_r: list[str], smiles_list_p: list[str]) -> bool:
    """Independent atom and formal-charge conservation check for lists of SMILES as written."""
    fr = Counter()
    for s in smiles_list_r:
        m = Chem.MolFromSmiles(s)
        if m is None:
            return False
        fr["__charge__"] += sum(a.GetFormalCharge() for a in m.GetAtoms())
        m = Chem.AddHs(m)
        for a in m.GetAtoms():
            fr[a.GetSymbol()] += 1
    fp = Counter()
    for s in smiles_list_p:
        m = Chem.MolFromSmiles(s)
        if m is None:
            return False
        fp["__charge__"] += sum(a.GetFormalCharge() for a in m.GetAtoms())
        m = Chem.AddHs(m)
        for a in m.GetAtoms():
            fp[a.GetSymbol()] += 1
    return fr == fp


def check_atom_balance_coefficients(r_coef: dict[str, int], p_coef: dict[str, int]) -> bool:
    """Verify that stored stoichiometric coefficients balance all atoms (incl. H) and formal charge."""
    r_atoms = Counter()
    for s, c in r_coef.items():
        if c <= 0:
            return False
        m = Chem.MolFromSmiles(s)
        if m is None:
            return False
        r_atoms["__charge__"] += c * sum(a.GetFormalCharge() for a in m.GetAtoms())
        m = Chem.AddHs(m)
        for a in m.GetAtoms():
            r_atoms[a.GetSymbol()] += c
    p_atoms = Counter()
    for s, c in p_coef.items():
        if c <= 0:
            return False
        m = Chem.MolFromSmiles(s)
        if m is None:
            return False
        p_atoms["__charge__"] += c * sum(a.GetFormalCharge() for a in m.GetAtoms())
        m = Chem.AddHs(m)
        for a in m.GetAtoms():
            p_atoms[a.GetSymbol()] += c
    return r_atoms == p_atoms


def _pick_main_reactant(cur_base_r_init: list[str]) -> Optional[str]:
    small_canons = set(KNOWN_NAMES.keys()) | {canon("O=NO"), canon("O=[N+]([O-])O"), canon("O[N+](=O)[O-]")}
    non_small_r = [s for s in cur_base_r_init if s not in small_canons]
    if non_small_r:
        return max(
            non_small_r,
            key=lambda s: sum(1 for a in (Chem.MolFromSmiles(s) or Chem.Mol()).GetAtoms() if a.GetSymbol() == "C"),
        )
    carbon_r = [s for s in cur_base_r_init if sum(1 for a in (Chem.MolFromSmiles(s) or Chem.Mol()).GetAtoms() if a.GetSymbol() == "C") > 0]
    return carbon_r[0] if carbon_r else (cur_base_r_init[0] if cur_base_r_init else None)


def _cancel_multiset_spectators(
    orig_r: list[str], orig_p: list[str], tgt_can: str
) -> tuple[Counter, Counter, list[str], list[str]]:
    """Cancel identical non-target spectator occurrences across reactant and product multisets."""
    rc_all, pc_all = Counter(orig_r), Counter(orig_p)
    for s in list(set(rc_all) & set(pc_all)):
        if s == tgt_can:
            continue
        k = min(rc_all[s], pc_all[s])
        if k > 0:
            rc_all[s] -= k
            pc_all[s] -= k
            if rc_all[s] == 0:
                del rc_all[s]
            if pc_all[s] == 0:
                del pc_all[s]
    r_net = [s for s in dict.fromkeys(orig_r) if rc_all.get(s, 0) > 0]
    p_net = [s for s in dict.fromkeys(orig_p) if pc_all.get(s, 0) > 0]
    if not r_net:
        rc_all = Counter(orig_r)
        r_net = list(dict.fromkeys(orig_r))
    if not p_net:
        pc_all = Counter(orig_p)
        p_net = list(dict.fromkeys(orig_p))
    return rc_all, pc_all, r_net, p_net




# unbalanced: CompleteRXN completes only lines that do not balance as written or by rescaling;
# all: every line goes through CompleteRXN. None = read completerxn_scope from rxnet.yaml.
COMPLETERXN_SCOPE: Optional[str] = None


def completerxn_all() -> bool:
    global COMPLETERXN_SCOPE
    if COMPLETERXN_SCOPE is None:
        try:
            from rxnet.config import completerxn_scope
            COMPLETERXN_SCOPE = completerxn_scope()
        except Exception:
            COMPLETERXN_SCOPE = "unbalanced"
    return COMPLETERXN_SCOPE == "all"


def verify(
    reac: list[str],
    prod: list[str],
    target: Optional[str] = None,
    balance: str = "strict",
    coproduct_mode: str = "default",
    process: Optional[str] = None,
    names: Optional[str] = None,
    raw_rxn: Optional[str] = None,
    cache_only: bool = False,
) -> tuple[str, Optional[str], Optional[str], Optional[dict[str, Any]]]:
    """Run deterministic ion-pairing, redox sanity, atom balance, MILP rescaling, CompleteRXN, and chemical rules."""
    if not reac or not prod:
        return "rejected", None, "smiles_unparsable", None

    reac_paired, err_r = pair_ions(reac)
    if err_r:
        return "rejected", None, err_r, None
    prod_paired, err_p = pair_ions(prod)
    if err_p:
        return "rejected", None, err_p, None

    if target:
        tgt_m = Chem.MolFromSmiles(target)
        if tgt_m is None or Chem.GetFormalCharge(tgt_m) != 0:
            return "rejected", None, "lone_ion", None
        tgt_can = canon(target)
    else:
        tgt_can = prod_paired[0] if prod_paired else None

    if tgt_can not in prod_paired:
        return "rejected", None, "wrong_product", None

    base_r = list(dict.fromkeys(reac_paired))
    base_p = list(dict.fromkeys(prod_paired))
    orig_r = reac_paired
    orig_p = prod_paired

    has_o2_reac = canon("O=O") in base_r
    has_h2_reac = canon("[H][H]") in base_r
    has_oxidant_reac = any(is_oxidant(s) for s in base_r)

    if has_o2_reac and (has_h2_reac or canon("[H][H]") in base_p):
        return "rejected", None, "redox_sanity_violation:H2_with_O2", None
    if has_h2_reac and (canon("O=O") in base_p or has_oxidant_reac):
        return "rejected", None, "redox_sanity_violation:oxidant_with_H2", None
    if has_oxidant_reac and canon("N") in base_p:
        return "rejected", None, "redox_sanity_violation:NH3_with_oxidant", None

    type_info = classify(base_r, tgt_can, names=names, process=process)
    rxn_type = type_info["type"]
    type_conf = type_info["confidence"]
    compound_names_map = None

    rc_all, pc_all, net_r, net_p = _cancel_multiset_spectators(orig_r, orig_p, tgt_can)
    if tgt_can in rc_all:
        return "rejected", None, "target_among_reactants", {"coproduct_status": "rejected", "rxn_type": rxn_type}
    if rc_all == pc_all:
        return "rejected", None, "identity_reaction", {"coproduct_status": "rejected", "rxn_type": rxn_type}

    is_unverified_cand = (rxn_type == "other" or type_conf == "low")
    orig_eq_named = format_equation(base_r, [1] * len(base_r), base_p, [1] * len(base_p), compound_names_map)
    status: str = "rejected"
    repair_name: Optional[str] = None
    reason: Optional[str] = None
    details: dict[str, Any] = {
        "coproduct_status": "rejected",
        "rxn_type": rxn_type,
        "confidence": type_conf,
        "original_equation": orig_eq_named,
    }

    # 2. Exact as-written conservation (`balanced`)
    if check_formula_balance(orig_r, orig_p) and rc_all and pc_all:
        coefs_all = [rc_all[s] for s in net_r] + [pc_all[s] for s in net_p]
        g = reduce(math.gcd, coefs_all) if coefs_all else 1
        rc = [rc_all[s] // g for s in net_r]
        pc = [pc_all[s] // g for s in net_p]
        eq_smi = format_equation_smiles(net_r, rc, net_p, pc)
        eq_named = format_equation(net_r, rc, net_p, pc, compound_names_map)
        status = "balanced"
        reason = "type_unknown" if is_unverified_cand else None
        details.update({
            "coproduct_status": "as-written",
            "equation_complete": "as-written",
            "type_unknown": bool(is_unverified_cand),
            "eq": eq_smi,
            "equation": eq_named,
            "corrected_equation": eq_named,
            "original_equation": eq_named,
            "r_coef": dict(zip(net_r, rc)),
            "p_coef": dict(zip(net_p, pc)),
            "byproducts": [],
            "coreactants": [],
            "final_reactants": net_r,
            "reason": "type_unknown" if is_unverified_cand else "Reaction balances as written with stoichiometric integer coefficients",
        })

    # 3. Pure Ax = 0 integer scaling strictly on already-written species (`rebalanced`)
    if status == "rejected":
        sol_scaled = solve_balance_milp(net_r, net_p, tgt_can, max_coef=8)
        if sol_scaled is not None:
            rc, pc = sol_scaled
            # Rescaling allows whole-number stoichiometric coefficients up to the configured cap
            scaling_ok = all(c > 0 for c in rc) and all(c > 0 for c in pc)
            if scaling_ok:
                eq_smi = format_equation_smiles(net_r, rc, net_p, pc)
                eq_named = format_equation(net_r, rc, net_p, pc, compound_names_map)
                status = "rebalanced"
                reason = "Rebalanced with stoichiometric integer coefficients"
                details.update({
                    "coproduct_status": "rebalanced",
                    "equation_complete": "incomplete",
                    "eq": eq_smi,
                    "equation": eq_named,
                    "corrected_equation": eq_named,
                    "r_coef": dict(zip(net_r, rc)),
                    "p_coef": dict(zip(net_p, pc)),
                    "byproducts": [],
                    "coreactants": [],
                    "final_reactants": net_r,
                    "reason": reason,
                })

    from .chem_rules import chem_flags

    # 4. CompleteRXN suite (consensus or CRB admission). With completerxn_scope: all,
    #    balanced and rescaled lines go through it too: an admitted completion that differs replaces the line.
    crx_res: Optional[dict[str, Any]] = None
    if status == "rejected" or completerxn_all():
        from .completerxn import resolve_completerxn_for_verifier
        crx_res = resolve_completerxn_for_verifier(
            orig_r,
            orig_p,
            tgt_can,
            raw_rxn_input=raw_rxn,
            cache_only=cache_only,
            has_o2_reac=has_o2_reac,
            has_h2_reac=has_h2_reac,
            has_oxidant_reac=has_oxidant_reac,
            pair_ions_fn=pair_ions,
        )
        dec = crx_res["decision"]
        # Admission rule: consensus or CRB alone admit; RB-only / SynRBL-only are held back as unverified
        same = False
        if dec in ("admit_consensus", "admit_crb") and crx_res.get("info") and status != "rejected":
            info = crx_res["info"]
            r_sp, p_sp = info["r_species"], info["p_species"]
            crx_eq = format_equation_smiles(r_sp, [info["r_coef"][s] for s in r_sp],
                                            p_sp, [info["p_coef"][s] for s in p_sp])
            same = crx_eq == details.get("eq")
            details["completerxn_decision"] = dec
            details["completerxn_methods"] = list(crx_res["methods"])
            details["completerxn_agrees"] = same
        if dec in ("admit_consensus", "admit_crb") and crx_res.get("info") and not same:
            info = crx_res["info"]
            r_sp, p_sp = info["r_species"], info["p_species"]
            rc = [info["r_coef"][s] for s in r_sp]
            pc = [info["p_coef"][s] for s in p_sp]
            eq_smi = format_equation_smiles(r_sp, rc, p_sp, pc)
            eq_named = format_equation(r_sp, rc, p_sp, pc, compound_names_map)
            methods_str = "+".join(crx_res["methods"])
            status = "repaired"
            repair_name = f"completerxn ({methods_str})"
            reason = f"completed by CompleteRXN ({methods_str})"
            details.update({
                "coproduct_status": "repaired",
                "equation_complete": "completed",
                "eq": eq_smi,
                "equation": eq_named,
                "corrected_equation": eq_named,
                "r_coef": dict(info["r_coef"]),
                "p_coef": dict(info["p_coef"]),
                "byproducts": list(info["byproducts"]),
                "coreactants": list(info["coreactants"]),
                "final_reactants": list(r_sp),
                "completerxn_decision": dec,
                "completerxn_methods": list(crx_res["methods"]),
                "reason": reason,
            })

    # No heuristic completion fallback when CompleteRXN does not admit a completion

    # 4c. SynRBL-only / RB-only (not CRB/consensus): held back -> LLM repair turn
    if status == "rejected" and crx_res and crx_res.get("decision") in ("unverified_only", "admit_completerxn")             and crx_res.get("info"):
        info = crx_res["info"]
        r_sp, p_sp = info["r_species"], info["p_species"]
        rc = [info["r_coef"][s] for s in r_sp]
        pc = [info["p_coef"][s] for s in p_sp]
        cand_eq = format_equation_smiles(r_sp, rc, p_sp, pc)
        methods_str = "+".join(crx_res["methods"])
        status = "unverified"
        repair_name = None
        reason = f"completerxn {methods_str}-only completion requires verification"
        details.update({
            "coproduct_status": "unverified",
            "equation_complete": "incomplete",
            "candidate_eq": cand_eq,
            "completerxn_decision": crx_res.get("decision"),
            "completerxn_methods": list(crx_res["methods"]),
            "reason": reason,
        })

    # 4d. Still unsolved -> rejected with exact atom imbalance report
    if status == "rejected":
        fr, fp = formula(orig_r), formula(orig_p)
        unbal_str = ""
        if fr and fp:
            diff = {k: fr.get(k, 0) - fp.get(k, 0) for k in set(fr) | set(fp) if k != "__charge__" and fr.get(k, 0) != fp.get(k, 0)}
            if fr.get("__charge__", 0) != fp.get("__charge__", 0):
                diff["charge"] = fr.get("__charge__", 0) - fp.get("__charge__", 0)
            if diff:
                unbal_str = " Unbalanced:" + ",".join(f"{k}{v:+d}" for k, v in sorted(diff.items()))
        reason = f"No valid stoichiometry (CompleteRXN failed).{unbal_str}"
        details.update({
            "coproduct_status": "rejected",
            "equation_complete": "incomplete",
            "reason": reason,
        })

    # 5. Deterministic chemistry rule stack (R9-R12 + A2/A3/B2/B3/D5 RXNMapper)
    if status in ("balanced", "rebalanced", "repaired"):
        r_keys = list((details.get("r_coef") or {}).keys()) or list(net_r)
        p_raw_keys = list((details.get("p_coef") or {}).keys()) or list(net_p)
        p_keys = ([tgt_can] + [s for s in p_raw_keys if s != tgt_can]) if tgt_can in p_raw_keys else p_raw_keys
        fired = chem_flags(r_keys, p_keys, process=process)
        if fired:
            status = "unverified"
            repair_name = None
            reason = "flagged by chemistry rule: " + "; ".join(fired)
            details.update({
                "coproduct_status": "unverified",
                "equation_complete": "incomplete",
                "reason": reason,
            })

    # 6. Hard independent conservation check (atoms + formal charge) on any admitted step
    if status in ("balanced", "rebalanced", "repaired"):
        r_c = details.get("r_coef")
        p_c = details.get("p_coef")
        if not r_c or not p_c or not check_atom_balance_coefficients(r_c, p_c):
            status = "rejected"
            repair_name = None
            reason = "hard_balance_check_failed"
            details["coproduct_status"] = "rejected"
            details["reason"] = "Stored equation fails independent atom and charge balance"

    details.setdefault("exists_evidence", "not-checked")
    if details.get("eq") and "balanced_eq" not in details:
        details["balanced_eq"] = details["eq"]

    return status, repair_name, reason, details

