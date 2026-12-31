"""Well-formedness check and reaction-class labeling for proposed steps."""
from __future__ import annotations

from typing import Dict, List, Optional

from rxnet.chem import REAGENTS, canon, core
from .classes import step_class

TRUSTED_STATUS = ("balanced", "rebalanced", "repaired")


def verify_step(reac: List[str], prod: List[str], target: str, process: str, name: str,
                raw_rxn: Optional[str] = None, cache_only: bool = False):
    from rxnet.verifier.balance import verify
    try:
        status, repair, reason, details = verify(
            reac, prod, target=target, balance="strict",
            process=process, names=name, raw_rxn=raw_rxn, cache_only=cache_only,
        )
    except Exception as e:
        return "rejected", None, f"verifier_error: {e!r}"[:200], None
    return status, repair, reason, details


def check_proposals(target: str, name: str, proposals: List[Dict], known_sets: List[List[str]]) -> List[Dict]:
    tgt = canon(target)
    known = [k for k in (frozenset(ks) - REAGENTS for ks in known_sets) if k]

    if proposals:
        from rxnet.verifier.balance import (
            _cancel_multiset_spectators,
            check_formula_balance,
            completerxn_all,
            pair_ions,
            solve_balance_milp,
        )
        from rxnet.verifier.completerxn import equation_to_reaction_smiles, prefetch_completerxn

        need_crx: List[str] = []
        for p in proposals:
            reac, prod = p.get("reac"), p.get("prod")
            if not (reac and prod) or any(x is None for x in reac + prod) or tgt not in prod:
                continue
            rp, er = pair_ions(reac)
            pp, ep = pair_ions(prod)
            if er or ep or not rp or not pp:
                continue
            _, _, nr, np_ = _cancel_multiset_spectators(rp, pp, tgt)
            if tgt in nr or nr == np_:
                continue
            if not completerxn_all() and (check_formula_balance(rp, pp)
                                          or solve_balance_milp(nr, np_, tgt, max_coef=8) is not None):
                continue
            raw_s = p.get("rxn_original") or p.get("rxn") or ""
            inp = equation_to_reaction_smiles(raw_s) if raw_s else f"{'.'.join(rp)}>>{'.'.join(pp)}"
            if inp:
                need_crx.append(inp)
        if need_crx:
            prefetch_completerxn(need_crx)

    for p in proposals:
        p.setdefault("source", "llm")
        reac, prod = p.get("reac"), p.get("prod")
        p["ok_parse"] = bool(reac) and bool(prod) and not any(x is None for x in (reac or []) + (prod or []))
        if not p["ok_parse"]:
            p.update(right_product=False, status="rejected", reason="smiles_unparsable", prec_key=None, known_hit=False, cls=None)
            continue
        p["right_product"] = tgt in prod
        if not p["right_product"]:
            p.update(status="rejected", reason="wrong_product", prec_key=None, known_hit=False, cls=None)
            continue
        p["rxn_original"] = p.get("rxn")
        status, repair, reason, details = verify_step(reac, prod, tgt, p.get("process", ""), name, raw_rxn=p.get("rxn_original"))
        p["status"], p["repair"], p["reason"] = status, repair, reason
        if isinstance(details, dict):
            if details.get("r_coef"):
                p["r_coef"] = details["r_coef"]
            if details.get("p_coef"):
                p["p_coef"] = details["p_coef"]
            if details.get("eq"):
                p["balanced_eq"] = details["eq"]
            if details.get("byproducts") is not None:
                p["byproducts"] = details["byproducts"]
            if details.get("coreactants") is not None:
                p["coreactants"] = details["coreactants"]
            if details.get("candidate_eq"):
                p["candidate_eq"] = details["candidate_eq"]
            if status == "rebalanced" and details.get("eq"):
                p["rxn"] = details["eq"]
            if status == "repaired" and details.get("coreactants") and details.get("final_reactants"):
                reac = list(details["final_reactants"])
                p["reac"] = reac
        prec = sorted(set(reac) - {tgt})
        p["prec_key"] = ".".join(sorted(core(prec))) or ".".join(prec)
        p["known_hit"] = any(core(prec) >= k for k in known)
        p["cls"] = step_class(reac, tgt, p.get("process"))
    return proposals
