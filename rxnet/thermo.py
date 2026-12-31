"""Process-condition and 298 K reaction Gibbs energy module.

Provides:
1. Fast 298 K gas-phase lookup (`dgf`, `reaction_dg`, `close_balance`, `label`) for backward compatibility.
2. Multi-temperature and pressure process-condition thermodynamics (`reaction_thermo_profile`, `annotate`)
   using tabulated NIST/DIPPR/ATcT/TRC formation enthalpy (Hfg) and absolute entropy (S0g) via `chemicals`
   on the verifier's exact balanced stoichiometry (`r_coef`, `p_coef`), with Joback group-additivity
   (`thermo.group_contribution.Joback`) strictly as a secondary fallback when a neutral organic species
   lacks tabulated NIST/DIPPR data.

One thermodynamic scheme everywhere, from the best Gibbs energy over realistic process conditions
(dG_best_kJ: T in 298-1100 K, P in 0.2-30 bar). It is a label, never a rejection:
- `favourable`: dG_best <= +15 kJ/mol
- `equilibrium-limited`: +15 < dG_best <= +50 kJ/mol (product removal / recycle)
- `needs energy input`: dG_best > +50 kJ/mol (heat-driven equilibrium will not get there; electricity, light,
  plasma or coupling must supply the work)
- `unknown`: one or more species lack both tabulated formation data and Joback group-additivity coverage
The process name never changes the label, also not for electro-, photo-, plasma- or enzymatic processes.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

R_GAS = 8.314462618  # J / (mol * K)

# Gibbs-energy thresholds (kJ/mol) over realistic process conditions.
FAVOURABLE_MAX_KJ = 15.0
EQUILIBRIUM_MAX_KJ = 50.0
FAVOURABLE, EQUILIBRIUM_LIMITED, NEEDS_ENERGY_INPUT = "favourable", "equilibrium-limited", "needs energy input"


def energy_class(dg_kj: Optional[float]) -> Optional[str]:
    """favourable <= +15, equilibrium-limited +15..+50, needs energy input > +50 kJ/mol; None if unknown."""
    if dg_kj is None:
        return None
    d = float(dg_kj)
    if d <= FAVOURABLE_MAX_KJ:
        return FAVOURABLE
    if d <= EQUILIBRIUM_MAX_KJ:
        return EQUILIBRIUM_LIMITED
    return NEEDS_ENERGY_INPUT

_DGF_GAS = {
    "[H][H]": 0.0, "O=O": 0.0, "N#N": 0.0, "ClCl": 0.0,
    "O": -228.6, "[C-]#[O+]": -137.2, "O=C=O": -394.4, "N": -16.4, "Cl": -95.3, "OO": -105.6,
    "C#N": 124.7, "[N-]=[N+]=O": 104.2, "[N]=O": 86.6, "O=[N][O]": 51.3,
    "C": -50.5, "CO": -162.3,
}

# Standard molar entropies S0 (J/(mol*K)) at 298.15 K, 1 bar for elements in reference states
# (NIST/JANAF: C(graphite), 1/2 H2(g), 1/2 O2(g), 1/2 N2(g), 1/2 Cl2(g), 1/2 F2(g), 1/2 Br2(l), 1/2 I2(s), S(rhombic))
_ELEM_S0_298 = {
    "C": 5.740,
    "H": 130.680 / 2.0,
    "O": 205.152 / 2.0,
    "N": 191.609 / 2.0,
    "Cl": 223.081 / 2.0,
    "F": 202.791 / 2.0,
    "Br": 152.210 / 2.0,
    "I": 116.135 / 2.0,
    "S": 32.054,
}

# Fixed CAS lookup for common small molecules and industrial gases
_FIXED_CAS = {
    "O": "7732-18-5",
    "O=O": "7782-44-7",
    "[H][H]": "1333-74-0",
    "[C-]#[O+]": "630-08-0",
    "O=C=O": "124-38-9",
    "Cl": "7647-01-0",
    "ClCl": "7782-50-5",
    "N#N": "7727-37-9",
    "C": "74-82-8",
    "N": "7664-41-7",
    "CO": "67-56-1",
    "OO": "7722-84-1",
    "O=[N+]([O-])O": "7697-37-2",
    "[N-]=[N+]=O": "10024-97-2",
    "[N]=O": "10102-43-9",
    "C#N": "74-90-8",
    "O=S(=O)(O)O": "7664-93-9",
    "O=S=O": "7446-09-5",
    "S": "7783-06-4",
}

_HIGH_T_RE = re.compile(r"crack|pyroly|dehydrogenat|reform|syngas|calcin|steam|dehydrochlorin", re.IGNORECASE)


def canon(smi: str) -> Optional[str]:
    m = Chem.MolFromSmiles(smi) if smi else None
    return Chem.MolToSmiles(m, isomericSmiles=False) if m is not None else None


_TABLE = {canon(k): v for k, v in _DGF_GAS.items()}
_FIXED_CAS_CAN = {canon(k): v for k, v in _FIXED_CAS.items() if canon(k)}
_SPECIES_CACHE: Dict[str, Optional[Dict[str, Any]]] = {}


def dgf(smi: str) -> Optional[float]:
    c = canon(smi)
    if not c:
        return None
    if c in _TABLE:
        return _TABLE[c]
    info = get_species_hs(c)
    if info is None:
        return None
    atoms = _atoms(c)
    if not atoms or any(el not in _ELEM_S0_298 for el in atoms):
        return None
    s_elem = sum(cnt * _ELEM_S0_298[el] for el, cnt in atoms.items())
    df_s_jk = info["s_jk"] - s_elem
    df_g_kj = (info["h_j"] - 298.15 * df_s_jk) / 1000.0
    return round(df_g_kj, 1)


def get_species_hs(smi: str) -> Optional[Dict[str, Any]]:
    """Look up gas-phase standard formation enthalpy Hfg (J/mol) and absolute entropy S0g (J/(mol*K))
    at 298.15 K via `chemicals` (NIST/DIPPR/TRC, primary) with Joback group-additivity fallback
    (`thermo.group_contribution.Joback`) only when NIST/DIPPR returns None for a neutral single-component
    molecule whose elements are covered by `_ELEM_S0_298`. Cached in memory."""
    c = canon(smi)
    if not c:
        return None
    if c in _SPECIES_CACHE:
        return _SPECIES_CACHE[c]
    if "." in c:
        _SPECIES_CACHE[c] = None
        return None

    cas = _FIXED_CAS_CAN.get(c)
    try:
        from chemicals.identifiers import search_chemical
        from chemicals.reaction import Hfg, S0g
        from chemicals.phase_change import Tb
        if not cas:
            m = Chem.MolFromSmiles(c)
            if m is not None:
                inchi = Chem.MolToInchi(m)
                if inchi:
                    res = search_chemical("InChI=" + inchi[6:])
                    if res and getattr(res, "CASs", None):
                        cas = res.CASs
        if cas:
            h = Hfg(cas)
            s = S0g(cas)
            if h is not None and s is not None:
                tb = None
                try:
                    tb = Tb(cas)
                except Exception:
                    tb = None
                info = {
                    "cas": cas,
                    "h_j": float(h),
                    "s_jk": float(s),
                    "tb_k": float(tb) if tb else None,
                    "source": "nist",
                }
                _SPECIES_CACHE[c] = info
                return info
    except Exception:
        pass

    # Secondary fallback: Joback group-additivity for neutral single-component molecules
    try:
        m = Chem.MolFromSmiles(c)
        if m is not None and Chem.GetFormalCharge(m) == 0:
            atoms = _atoms(c)
            if atoms and all(el in _ELEM_S0_298 for el in atoms):
                from thermo.group_contribution import Joback
                j = Joback(m)
                est = j.estimate()
                hf_raw = est.get("Hf") if isinstance(est, dict) else None
                gf_raw = est.get("Gf") if isinstance(est, dict) else None
                if (
                    getattr(j, "success", False)
                    and hf_raw is not None
                    and gf_raw is not None
                    and math.isfinite(float(hf_raw))
                    and math.isfinite(float(gf_raw))
                ):
                    hf_j = float(hf_raw)
                    gf_j = float(gf_raw)
                    df_s_jk = (hf_j - gf_j) / 298.15
                    s_jk = df_s_jk + sum(cnt * _ELEM_S0_298[el] for el, cnt in atoms.items())
                    tb_raw = est.get("Tb")
                    tb_k = (
                        float(tb_raw)
                        if (tb_raw is not None and tb_raw and math.isfinite(float(tb_raw)))
                        else None
                    )
                    info = {
                        "cas": cas,
                        "h_j": hf_j,
                        "s_jk": float(s_jk),
                        "tb_k": tb_k,
                        "source": "joback",
                    }
                    _SPECIES_CACHE[c] = info
                    return info
    except Exception:
        pass

    _SPECIES_CACHE[c] = None
    return None


def reaction_dg(reactants: List[str], products: List[str]) -> Optional[float]:
    """dG of the reaction as written at 298 K (lists carry multiplicity), or None if a species is not tabulated."""
    tot = 0.0
    for sign, side in ((-1, reactants), (1, products)):
        for s in side or []:
            g = dgf(s)
            if g is None:
                return None
            tot += sign * g
    return round(tot, 1)


def label(dg_per_target: Optional[float]) -> Optional[str]:
    """Return the thermodynamic energy class label."""
    return energy_class(dg_per_target)


def _atoms(smi: str):
    m = Chem.MolFromSmiles(smi) if smi else None
    if m is None:
        return None
    m = Chem.AddHs(m)
    return Counter(a.GetSymbol() for a in m.GetAtoms())


def close_balance(reac: List[str], prod: List[str]):
    """the step as the verifier counts it: if only H and O are missing on one side (the model left out water,
    hydrogen or oxygen), add H2O first, then H2 / O2. Returns (reac, prod, added) or None if C/N/... is missing."""
    left, right = Counter(), Counter()
    for side, smis in ((left, reac), (right, prod)):
        for x in smis:
            a = _atoms(x)
            if a is None:
                return None
            side.update(a)
    diff = Counter(left)
    diff.subtract(right)
    if all(v == 0 for v in diff.values()):
        return list(reac), list(prod), []
    if any(v and el not in ("H", "O") for el, v in diff.items()):
        return None
    h, o = diff.get("H", 0), diff.get("O", 0)
    if (h >= 0) != (o >= 0) and h and o:
        return None
    sign = 1 if (h > 0 or o > 0) else -1          # +: products are missing atoms; -: reactants are
    h, o = abs(h), abs(o)
    w = min(o, h // 2)
    h, o = h - 2 * w, o - w
    if h % 2 or o % 2:
        return None
    add = ["O"] * w + ["[H][H]"] * (h // 2) + ["O=O"] * (o // 2)
    return (list(reac), list(prod) + add, add) if sign > 0 else (list(reac) + add, list(prod), add)


def _infer_balanced_coefs(
    reac: List[str],
    prod: List[str],
    target: str,
    r_coef: Optional[Dict[str, int]] = None,
    p_coef: Optional[Dict[str, int]] = None,
) -> Optional[Tuple[Dict[str, int], Dict[str, int]]]:
    """Return canonicalized balanced (r_coef, p_coef) dictionaries if available or inferable."""
    if r_coef and p_coef:
        rc = {canon(k): int(v) for k, v in r_coef.items() if canon(k) and v > 0}
        pc = {canon(k): int(v) for k, v in p_coef.items() if canon(k) and v > 0}
        if rc and pc:
            return rc, pc

    closed = close_balance(reac, prod)
    if closed is not None:
        r_list, p_list, _ = closed
        rc: Dict[str, int] = Counter(canon(x) for x in r_list if canon(x))
        pc: Dict[str, int] = Counter(canon(x) for x in p_list if canon(x))
        return dict(rc), dict(pc)

    # Try MILP / nullspace balance on as-written species
    try:
        from rxnet.verifier.balance import solve_balance_strict
        r_uniq = list(dict.fromkeys(canon(x) for x in reac if canon(x)))
        p_uniq = list(dict.fromkeys(canon(x) for x in prod if canon(x)))
        tgt_c = canon(target) or (p_uniq[0] if p_uniq else "")
        sol = solve_balance_strict(r_uniq, p_uniq, tgt_c, max_coef=8)
        if sol is not None:
            rc_l, pc_l = sol
            return dict(zip(r_uniq, rc_l)), dict(zip(p_uniq, pc_l))
    except Exception:
        pass
    return None


def _combine_sources(sources: set) -> Optional[str]:
    if not sources:
        return None
    if sources == {"nist"}:
        return "nist"
    if sources == {"joback"}:
        return "joback"
    if "nist" in sources and "joback" in sources:
        return "nist+joback"
    return "+".join(sorted(sources))


def reaction_thermo_profile(
    reac: List[str],
    prod: List[str],
    target: str,
    r_coef: Optional[Dict[str, int]] = None,
    p_coef: Optional[Dict[str, int]] = None,
    process: str = "",
) -> Dict[str, Any]:
    """Compute process-condition thermodynamics across realistic industrial (T, P) regimes.

    Returns dict with:
      - status: 'favourable' | 'equilibrium-limited' | 'needs energy input' | 'unknown'
      - thermo_source: 'nist' | 'joback' | 'nist+joback' | None
      - dH_298_kJ: standard reaction enthalpy at 298 K per mol target
      - dS_298_JK: standard reaction entropy at 298 K per mol target
      - dG_298_kJ: standard Gibbs energy at 298 K, 1 bar per mol target
      - dG_best_kJ: best Gibbs energy across applicable industrial (T, P) conditions
      - best_T_K: temperature (K) achieving dG_best_kJ
      - best_P_bar: pressure (bar) achieving dG_best_kJ
      - condition_note: short human-readable process condition summary
    """
    proc = process or ""

    coefs = _infer_balanced_coefs(reac, prod, target, r_coef=r_coef, p_coef=p_coef)
    if coefs is None:
        return {
            "status": "unknown",
            "thermo_source": None,
            "dH_298_kJ": None,
            "dS_298_JK": None,
            "dG_298_kJ": None,
            "dG_best_kJ": None,
            "best_T_K": None,
            "best_P_bar": None,
            "condition_note": "unbalanced equation",
        }

    rc, pc = coefs
    tgt_c = canon(target)
    n_tgt = pc.get(tgt_c, 1) if tgt_c else 1

    # Verify element conservation before using absolute entropies S0g
    el_r: Counter = Counter()
    el_p: Counter = Counter()
    for s, c in rc.items():
        a = _atoms(s)
        if not a:
            return {"status": "unknown", "thermo_source": None, "dH_298_kJ": None, "dS_298_JK": None, "dG_298_kJ": None,
                    "dG_best_kJ": None, "best_T_K": None, "best_P_bar": None, "condition_note": "invalid SMILES"}
        for k, v in a.items():
            el_r[k] += c * v
    for s, c in pc.items():
        a = _atoms(s)
        if not a:
            return {"status": "unknown", "thermo_source": None, "dH_298_kJ": None, "dS_298_JK": None, "dG_298_kJ": None,
                    "dG_best_kJ": None, "best_T_K": None, "best_P_bar": None, "condition_note": "invalid SMILES"}
        for k, v in a.items():
            el_p[k] += c * v

    if el_r != el_p:
        return {"status": "unknown", "thermo_source": None, "dH_298_kJ": None, "dS_298_JK": None, "dG_298_kJ": None,
                "dG_best_kJ": None, "best_T_K": None, "best_P_bar": None, "condition_note": "element mismatch"}

    dH_j = 0.0
    dS_jk = 0.0
    missing_hs = False
    sources = set()
    for s, c in rc.items():
        info = get_species_hs(s)
        if info is None:
            missing_hs = True
            break
        sources.add(info.get("source") or "nist")
        dH_j -= c * info["h_j"]
        dS_jk -= c * info["s_jk"]
    if not missing_hs:
        for s, c in pc.items():
            info = get_species_hs(s)
            if info is None:
                missing_hs = True
                break
            sources.add(info.get("source") or "nist")
            dH_j += c * info["h_j"]
            dS_jk += c * info["s_jk"]

    if missing_hs:
        # Fallback to fast 298 K table if all species are in _TABLE (or get_species_hs)
        r_expanded = [s for s, c in rc.items() for _ in range(c)]
        p_expanded = [s for s, c in pc.items() for _ in range(c)]
        dg298_fast = reaction_dg(r_expanded, p_expanded)
        if dg298_fast is not None:
            fast_sources = set()
            for s in list(rc.keys()) + list(pc.keys()):
                cs = canon(s)
                if cs in _TABLE:
                    fast_sources.add("nist")
                else:
                    info = get_species_hs(s)
                    if info is not None:
                        fast_sources.add(info.get("source") or "nist")
            dg_mol = round(dg298_fast / n_tgt, 1)
            st = energy_class(dg_mol)
            return {
                "status": st,
                "thermo_source": _combine_sources(fast_sources),
                "dH_298_kJ": None,
                "dS_298_JK": None,
                "dG_298_kJ": dg_mol,
                "dG_best_kJ": dg_mol,
                "best_T_K": 298,
                "best_P_bar": 1.0,
                "condition_note": f"298 K, 1 bar: dG = {dg_mol:+.1f} kJ/mol",
            }
        return {
            "status": "unknown",
            "thermo_source": None,
            "dH_298_kJ": None,
            "dS_298_JK": None,
            "dG_298_kJ": None,
            "dG_best_kJ": None,
            "best_T_K": None,
            "best_P_bar": None,
            "condition_note": "species not in NIST/DIPPR or Joback",
        }

    dH_mol_kj = (dH_j / n_tgt) / 1000.0
    dS_mol_jk = dS_jk / n_tgt
    dG_298_kj = dH_mol_kj - (298.15 * dS_mol_jk) / 1000.0

    # Net change in moles of gas per mole of target: d_nu = (sum_p c_p - sum_r c_r) / n_tgt
    d_nu_gas = (sum(pc.values()) - sum(rc.values())) / float(n_tgt)

    # Determine applicable industrial (T, P) operating grid
    # Standard catalytic window: 298 K to 800 K, 1 bar to 30 bar
    grid: List[Tuple[int, float]] = [
        (298, 1.0),
        (400, 1.0),
        (400, 30.0),
        (500, 1.0),
        (500, 30.0),
        (650, 1.0),
        (650, 20.0),
        (800, 1.0),
    ]

    # High-temperature cracking / dehydrogenation / reforming window (up to 1100 K, 0.2-1 bar)
    # Applicable when d_nu_gas > 0 (elimination/dehydrogenation/cracking), small C<=4 species, or explicit process keyword
    is_elimination_or_cracking = (
        d_nu_gas > 0
        or bool(_HIGH_T_RE.search(proc))
        or all(
            sum(1 for a in Chem.MolFromSmiles(s).GetAtoms() if a.GetAtomicNum() == 6) <= 4
            for s in list(rc.keys()) + list(pc.keys())
            if Chem.MolFromSmiles(s) is not None
        )
    )
    if is_elimination_or_cracking:
        grid.extend([
            (873, 0.2),
            (973, 1.0),
            (1073, 1.0),
        ])

    best_dg = dG_298_kj
    best_T = 298
    best_P = 1.0
    for T, P in grid:
        dg_tp = dH_mol_kj - (T * dS_mol_jk) / 1000.0 + d_nu_gas * (R_GAS * T / 1000.0) * math.log(P)
        if dg_tp < best_dg:
            best_dg = dg_tp
            best_T = T
            best_P = P

    # If 298 K, 1 bar is already favorable (<= -10 kJ/mol), report 298 K or moderate T if much better
    dH_r = round(dH_mol_kj, 1)
    dS_r = round(dS_mol_jk, 1)
    dG_298_r = round(dG_298_kj, 1)
    dG_best_r = round(best_dg, 1)

    status = energy_class(dG_best_r)

    thermo_source = _combine_sources(sources)
    note = f"dG(298K)={dG_298_r:+.1f} kJ/mol; best dG({best_T}K, {best_P:g} bar)={dG_best_r:+.1f} kJ/mol ({status})"
    return {
        "status": status,
        "thermo_source": thermo_source,
        "dH_298_kJ": dH_r,
        "dS_298_JK": dS_r,
        "dG_298_kJ": dG_298_r,
        "dG_best_kJ": dG_best_r,
        "best_T_K": best_T,
        "best_P_bar": best_P,
        "condition_note": note,
    }


def annotate(p: Dict, target: str) -> None:
    """Adds both 298 K Gibbs energy (`dG_kJ`, `thermo`) for backward compatibility AND
    process-condition thermodynamic profile (`thermo_profile`, `dG_best_kJ`, `best_T_K`, `best_P_bar`, `thermo_status`, `thermo_source`)."""
    reac, prod = p.get("reac") or p.get("reactants"), p.get("prod") or p.get("products")
    p.pop("dG_kJ", None)
    p.pop("thermo", None)
    if not reac or not prod:
        return

    # 1. Backward-compatible 298 K annotation
    closed = close_balance(reac, prod)
    if closed is not None:
        r_cl, p_cl, added = closed
        dg = reaction_dg(r_cl, p_cl)
        if dg is not None:
            if added:
                p["dG_note"] = "balanced with " + ", ".join(added)
            n = max(1, sum(1 for x in p_cl if canon(x) == canon(target)))
            p["dG_kJ"] = round(dg / n, 1)
            p["thermo"] = label(p["dG_kJ"])

    # 2. Process-condition multi-(T, P) profile using verifier's exact balanced stoichiometry when present
    prof = reaction_thermo_profile(
        reac=reac,
        prod=prod,
        target=target,
        r_coef=p.get("r_coef"),
        p_coef=p.get("p_coef"),
        process=p.get("process") or "",
    )
    p["thermo_profile"] = prof
    p["thermo_status"] = prof["status"]
    p["thermo_source"] = prof["thermo_source"]
    p["dG_best_kJ"] = prof["dG_best_kJ"]
    p["best_T_K"] = prof["best_T_K"]
    p["best_P_bar"] = prof["best_P_bar"]
    if p.get("dG_kJ") is None and prof["dG_298_kJ"] is not None:
        p["dG_kJ"] = prof["dG_298_kJ"]
        p["thermo"] = label(p["dG_kJ"])
