"""Reaction equation parsing, salt normalization, stoichiometric GCD reduction, and equivalence."""
from __future__ import annotations

import math
import re
import sys
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import List, Optional, Tuple

from rdkit import Chem

from rxnet.config import ROOT as _RXNET_ROOT

def _find_completerxn_src() -> Path:
    env = os.environ.get("RXNET_EXTERNAL_ROOT")
    cands = ([Path(env)] if env else []) + [Path(_RXNET_ROOT) / "external", Path(_RXNET_ROOT).parent / "external"]
    for base in cands:
        p = base / "CompleteRxn-Benchmarking" / "src"
        if p.is_dir():
            return p
    return Path(_RXNET_ROOT) / "external" / "CompleteRxn-Benchmarking" / "src"

import os
COMPLETERXN_SRC = _find_completerxn_src()
if str(COMPLETERXN_SRC) in sys.path:
    sys.path.remove(str(COMPLETERXN_SRC))
sys.path.insert(0, str(COMPLETERXN_SRC))
_ext_mod = sys.modules.get("completerxn")
if _ext_mod is not None and str(COMPLETERXN_SRC) not in str(getattr(_ext_mod, "__file__", "")):
    sys.modules.pop("completerxn", None)

from completerxn.equivalence import compare_reactions  # noqa: E402

_COEF_RE = re.compile(r"^(\d+)\s*(.+)$")
_ALKALI_METALS = frozenset({"Li", "Na", "K", "Rb", "Cs"})
_ANION_PARTNER_SYMBOLS = frozenset({"F", "Cl", "Br", "I", "O", "N", "S", "B", "P"})
_CHLOROFORMIC_CANON = "O=C(O)Cl"
_CHLOROFORMIC_EQUIV = ("O=C=O", "Cl")
_FORMIC_CANON = "O=CO"
_FORMIC_CO_H2O = ("[C-]#[O+]", "O")
_FORMIC_CO2_H2 = ("O=C=O", "[H][H]")


def _parse_side_tokens(side: str) -> Optional[List[str]]:
    """Parse one side of a reaction equation into a flat list of SMILES components."""
    text = (side or "").strip()
    if not text:
        return []
    tokens: List[str] = []
    if re.search(r"\s+\+\s+", text):
        raw_terms = [t.strip() for t in re.split(r"\s+\+\s+", text) if t.strip()]
        for term in raw_terms:
            m = _COEF_RE.match(term)
            if m:
                coef = int(m.group(1))
                body = m.group(2).strip()
            else:
                coef = 1
                body = term
            parts = [p.strip() for p in body.split(".") if p.strip()]
            for _ in range(coef):
                tokens.extend(parts)
    else:
        raw_terms = [t.strip() for t in text.split(".") if t.strip()]
        for term in raw_terms:
            m = _COEF_RE.match(term)
            if m:
                coef = int(m.group(1))
                body = m.group(2).strip()
            else:
                coef = 1
                body = term
            tokens.extend([body] * coef)
    return tokens


def parse_reaction_tokens(
    eq: str,
    *,
    include_agents: bool = False,
) -> Optional[Tuple[List[str], List[str]]]:
    """Parse reaction string ('r>>p', 'r>a>p', or '2 A + B >> C') into (reactants, products).

    By default mirrors CompleteRXN's reaction comparison/balance convention by ignoring the middle
    agents field ('r>a>p' -> reactants=r, products=p). Pass include_agents=True to merge agents
    into reactants when parsing CompleteRXN harmonized inputs.
    """
    if not eq or ">" not in eq:
        return None
    parts = re.split(r"(?<!-)>", eq.strip())
    if len(parts) != 3:
        return None
    left_s, agent_s, right_s = parts
    reac = _parse_side_tokens(left_s)
    agents = _parse_side_tokens(agent_s)
    prod = _parse_side_tokens(right_s)
    if reac is None or agents is None or prod is None:
        return None
    reac_all = (reac + agents) if include_agents else reac
    if not reac_all or not prod:
        return None
    return reac_all, prod


def expand_to_reaction_smiles(
    eq: str,
    *,
    canonicalize: bool = False,
    include_agents: bool = True,
) -> Optional[str]:
    """Expand coefficients and '+' notation into standard 'r1.r2>>p1.p2' SMILES."""
    parsed = parse_reaction_tokens(eq, include_agents=include_agents)
    if parsed is None:
        return None
    reac, prod = parsed
    if canonicalize:
        reac_c = []
        prod_c = []
        for s in reac:
            m = Chem.MolFromSmiles(s)
            if m is None:
                return None
            reac_c.append(Chem.MolToSmiles(m))
        for s in prod:
            m = Chem.MolFromSmiles(s)
            if m is None:
                return None
            prod_c.append(Chem.MolToSmiles(m))
        reac, prod = reac_c, prod_c
    return f"{'.'.join(reac)}>>{'.'.join(prod)}"


@lru_cache(maxsize=65536)
def normalise_salt_smiles(smi: str) -> List[str]:
    """Canonicalize SMILES (stereo-insensitive) and convert covalent Group-1 salts to ionic ions."""
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return [smi]
    rw = Chem.RWMol(mol)
    to_ionize: List[Tuple[int, int]] = []
    for atom in rw.GetAtoms():
        if (
            atom.GetSymbol() in _ALKALI_METALS
            and atom.GetFormalCharge() == 0
            and atom.GetDegree() == 1
            and atom.GetTotalNumHs() == 0
        ):
            nbr = atom.GetNeighbors()[0]
            bond = rw.GetBondBetweenAtoms(atom.GetIdx(), nbr.GetIdx())
            if bond is None or bond.GetBondType() != Chem.BondType.SINGLE:
                continue
            sym = nbr.GetSymbol()
            is_sp_carbon = sym == "C" and nbr.GetHybridization() == Chem.HybridizationType.SP
            if sym in _ANION_PARTNER_SYMBOLS or is_sp_carbon:
                to_ionize.append((atom.GetIdx(), nbr.GetIdx()))
    if to_ionize:
        for m_idx, a_idx in to_ionize:
            rw.RemoveBond(m_idx, a_idx)
            rw.GetAtomWithIdx(m_idx).SetFormalCharge(1)
            an = rw.GetAtomWithIdx(a_idx)
            an.SetFormalCharge(an.GetFormalCharge() - 1)
        try:
            mol_out = rw.GetMol()
            Chem.SanitizeMol(mol_out)
            canon_str = Chem.MolToSmiles(mol_out, isomericSmiles=False)
            return [frag for frag in canon_str.split(".") if frag]
        except Exception:
            pass
    canon_str = Chem.MolToSmiles(mol, isomericSmiles=False)
    return [frag for frag in canon_str.split(".") if frag]


def _cancel_side_spectators(
    l_cnt: Counter[str],
    r_cnt: Counter[str],
) -> Tuple[Counter[str], Counter[str]]:
    """Cancel identical spectator molecules appearing on both sides if neither side empties."""
    l_net = Counter(l_cnt)
    r_net = Counter(r_cnt)
    for mol_smi in list(l_net.keys() & r_net.keys()):
        common = min(l_net[mol_smi], r_net[mol_smi])
        l_net[mol_smi] -= common
        r_net[mol_smi] -= common
        if l_net[mol_smi] == 0:
            del l_net[mol_smi]
        if r_net[mol_smi] == 0:
            del r_net[mol_smi]
    if l_net and r_net:
        return l_net, r_net
    return Counter(l_cnt), Counter(r_cnt)


def _format_reduced_counts(
    l_cnt: Counter[str],
    r_cnt: Counter[str],
    *,
    divide_gcd: bool = True,
) -> str:
    """Optionally divide common stoichiometric GCD and format canonical 'lhs>>rhs' SMILES."""
    if divide_gcd:
        all_counts = list(l_cnt.values()) + list(r_cnt.values())
        g = math.gcd(*all_counts)
        if g > 1:
            l_cnt = Counter({k: v // g for k, v in l_cnt.items()})
            r_cnt = Counter({k: v // g for k, v in r_cnt.items()})
    lhs_list = sorted(s for s, k in l_cnt.items() for _ in range(k))
    rhs_list = sorted(s for s, k in r_cnt.items() for _ in range(k))
    return f"{'.'.join(lhs_list)}>>{'.'.join(rhs_list)}"


def _build_normalised_counts(
    rxn: str,
    *,
    normalise_salts: bool = True,
    cancel_spectators: bool = True,
    decompose_chloroformic: bool = True,
) -> Optional[Tuple[Counter[str], Counter[str]]]:
    """Parse reaction into canonical Counter(lhs), Counter(rhs) with salt and OC(=O)Cl normalisation."""
    parsed = parse_reaction_tokens(rxn, include_agents=False)
    if parsed is None:
        return None
    raw_lhs, raw_rhs = parsed

    def _expand_side(items: List[str]) -> Optional[Counter[str]]:
        cnt: Counter[str] = Counter()
        for item in items:
            if Chem.MolFromSmiles(item) is None:
                return None
            if normalise_salts:
                frags = normalise_salt_smiles(item)
            else:
                m = Chem.MolFromSmiles(item)
                frags = [f for f in Chem.MolToSmiles(m, isomericSmiles=False).split(".") if f]
            for frag in frags:
                if decompose_chloroformic and frag == _CHLOROFORMIC_CANON:
                    for eq_frag in _CHLOROFORMIC_EQUIV:
                        cnt[eq_frag] += 1
                else:
                    cnt[frag] += 1
        return cnt

    l_cnt = _expand_side(raw_lhs)
    r_cnt = _expand_side(raw_rhs)
    if not l_cnt or not r_cnt:
        return None
    if cancel_spectators:
        l_cnt, r_cnt = _cancel_side_spectators(l_cnt, r_cnt)
    return l_cnt, r_cnt


def reduce_common_coefficients(
    rxn: str,
    *,
    normalise_salts: bool = True,
    cancel_spectators: bool = True,
    divide_gcd: bool = True,
    decompose_chloroformic: bool = True,
) -> Optional[str]:
    """Normalise salt & OC(=O)Cl notation, cancel spectators, and divide out common GCD."""
    counts = _build_normalised_counts(
        rxn,
        normalise_salts=normalise_salts,
        cancel_spectators=cancel_spectators,
        decompose_chloroformic=decompose_chloroformic,
    )
    if counts is None:
        return None
    l_cnt, r_cnt = counts
    return _format_reduced_counts(l_cnt, r_cnt, divide_gcd=divide_gcd)


def _byproduct_formic_variants(
    rxn: str,
    *,
    normalise_salts: bool = True,
    reduce_gcd: bool = True,
) -> List[str]:
    """Return canonical reaction and atom-equivalent forms treating by-product HCOOH as CO+H2O or CO2+H2."""
    counts = _build_normalised_counts(
        rxn,
        normalise_salts=normalise_salts,
        cancel_spectators=True,
        decompose_chloroformic=True,
    )
    if counts is None:
        return []
    l_cnt, r_cnt = counts
    base = _format_reduced_counts(l_cnt, r_cnt, divide_gcd=reduce_gcd)
    variants = [base]

    n_fm = r_cnt.get(_FORMIC_CANON, 0)
    # Only expand O=CO when accompanied by at least one other product molecule (i.e. emitted as a by-product).
    if n_fm <= 0 or sum(r_cnt.values()) <= n_fm or n_fm > 4:
        return variants

    seen = {base}
    for n_co in range(n_fm + 1):
        for n_co2 in range(n_fm - n_co + 1):
            if n_co == 0 and n_co2 == 0:
                continue
            r_var = Counter(r_cnt)
            r_var[_FORMIC_CANON] -= (n_co + n_co2)
            if r_var[_FORMIC_CANON] == 0:
                del r_var[_FORMIC_CANON]
            for smi in _FORMIC_CO_H2O:
                if n_co:
                    r_var[smi] += n_co
            for smi in _FORMIC_CO2_H2:
                if n_co2:
                    r_var[smi] += n_co2
            l_net, r_net = _cancel_side_spectators(l_cnt, r_var)
            # Guard against spectator cancellation collapsing a net reaction into identity.
            if l_net and r_net and l_net != r_net:
                eq_str = _format_reduced_counts(l_net, r_net, divide_gcd=reduce_gcd)
                if eq_str not in seen:
                    seen.add(eq_str)
                    variants.append(eq_str)
    return variants


@lru_cache(maxsize=131072)
def reactions_equivalent(
    rxn_a: str,
    rxn_b: str,
    *,
    normalise_salts: bool = True,
    reduce_gcd: bool = True,
) -> bool:
    """Compare two reaction completions using CompleteRXN's equivalence metric after normalisation."""
    va = _byproduct_formic_variants(rxn_a, normalise_salts=normalise_salts, reduce_gcd=reduce_gcd)
    vb = _byproduct_formic_variants(rxn_b, normalise_salts=normalise_salts, reduce_gcd=reduce_gcd)
    if not va or not vb:
        return False
    try:
        if compare_reactions(va[0], vb[0], stereo=False).equivalent_match:
            return True
        if len(va) == 1 and len(vb) == 1:
            return False
        for ea in va:
            for eb in vb:
                if ea == va[0] and eb == vb[0]:
                    continue
                if compare_reactions(ea, eb, stereo=False).equivalent_match:
                    return True
        return False
    except Exception:
        return False
