"""Worker script executed inside the isolated CompleteRXN environment (.venv_completerxn).

Runs SynRBL on unique reaction SMILES, performs independent RDKit atom/charge
balance checks, and computes reaction equivalence using completerxn.equivalence.
"""
from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from typing import Any

from rdkit import Chem, RDLogger
RDLogger.DisableLog("rdApp.*")

from completerxn.balance import is_balanced_reaction
from completerxn.equivalence import compare_reactions
from synrbl import ReactionRebalancer, RebalanceConfig


def canon_mol(smi: str) -> str | None:
    if not smi or not smi.strip():
        return None
    m = Chem.MolFromSmiles(smi.strip())
    if m is None:
        return None
    for a in m.GetAtoms():
        a.SetAtomMapNum(0)
    Chem.RemoveStereochemistry(m)
    return Chem.MolToSmiles(m, canonical=True, isomericSmiles=True)


def parse_rxn_sides(rxn: str) -> tuple[list[str], list[str]] | None:
    if not rxn or ">>" not in rxn:
        # Handle >agents> if present
        parts = rxn.split(">") if rxn else []
        if len(parts) == 3:
            r_str, _, p_str = parts
        else:
            return None
    else:
        r_str, p_str = rxn.split(">>", 1)
    r_mols = [canon_mol(s) for s in r_str.split(".") if s.strip()]
    p_mols = [canon_mol(s) for s in p_str.split(".") if s.strip()]
    if any(x is None for x in r_mols) or any(x is None for x in p_mols):
        return None
    if not r_mols or not p_mols:
        return None
    return r_mols, p_mols


def canonicalize_rxn(rxn: str) -> str | None:
    parsed = parse_rxn_sides(rxn)
    if parsed is None:
        return None
    r_mols, p_mols = parsed
    return ".".join(sorted(r_mols)) + ">>" + ".".join(sorted(p_mols))


def check_rdkit_atom_charge_balance(rxn: str) -> tuple[bool, str]:
    parsed = parse_rxn_sides(rxn)
    if parsed is None:
        return False, "invalid_smiles"
    r_mols, p_mols = parsed

    def inventory(mols: list[str]) -> tuple[Counter, int]:
        atoms: Counter = Counter()
        charge = 0
        for s in mols:
            m = Chem.MolFromSmiles(s)
            m_h = Chem.AddHs(m)
            for a in m_h.GetAtoms():
                atoms[(a.GetAtomicNum(), a.GetIsotope())] += 1
            charge += sum(a.GetFormalCharge() for a in m.GetAtoms())
        return atoms, charge

    r_inv = inventory(r_mols)
    p_inv = inventory(p_mols)
    if r_inv[0] != p_inv[0]:
        return False, "atom_imbalance"
    if r_inv[1] != p_inv[1]:
        return False, "charge_imbalance"
    try:
        crxn_bal = is_balanced_reaction(rxn)
    except Exception:
        crxn_bal = False
    if not crxn_bal:
        return False, "completerxn_balance_false"
    return True, "ok"


def diff_species(orig_rxn: str, comp_rxn: str) -> dict[str, Any]:
    orig = parse_rxn_sides(orig_rxn)
    comp = parse_rxn_sides(comp_rxn)
    if orig is None or comp is None:
        return {"added_reactants": {}, "removed_reactants": {}, "added_products": {}, "removed_products": {}, "r_coef": {}, "p_coef": {}}
    or_c, op_c = Counter(orig[0]), Counter(orig[1])
    cr_c, cp_c = Counter(comp[0]), Counter(comp[1])
    return {
        "added_reactants": dict((cr_c - or_c)),
        "removed_reactants": dict((or_c - cr_c)),
        "added_products": dict((cp_c - op_c)),
        "removed_products": dict((op_c - cp_c)),
        "r_coef": dict(cr_c),
        "p_coef": dict(cp_c),
    }


def run_synrbl_unique(unique_rxns: list[str], n_jobs: int = 1) -> tuple[dict[str, dict[str, Any]], float]:
    config = RebalanceConfig(
        reaction_col="reaction",
        id_col="id",
        n_jobs=n_jobs,
        enable_logging=False,
        use_default_reduction=True,
    )
    model = ReactionRebalancer(config=config, user_logger=None)
    t0 = time.perf_counter()

    results: dict[str, dict[str, Any]] = {}
    # Run in chunks of 100; fall back to singletons if a chunk fails or drops IDs
    chunk_size = 100
    for start in range(0, len(unique_rxns), chunk_size):
        chunk = unique_rxns[start:start + chunk_size]
        payload = [{"id": i, "reaction": r} for i, r in enumerate(chunk)]
        try:
            rows = model.rebalance(payload, keep_extra=True)
            indexed = {int(row["id"]): row for row in rows}
            if len(indexed) != len(chunk):
                raise ValueError("Missing/duplicate IDs in chunk")
            for i, orig_r in enumerate(chunk):
                results[orig_r] = indexed[i]
        except Exception:
            for orig_r in chunk:
                try:
                    rows = model.rebalance([{"id": 0, "reaction": orig_r}], keep_extra=True)
                    if rows:
                        results[orig_r] = rows[0]
                    else:
                        results[orig_r] = {"solved": False, "issue": "empty_synrbl_output", "reaction": ""}
                except Exception as exc:
                    results[orig_r] = {"solved": False, "issue": f"exception:{type(exc).__name__}:{exc}", "reaction": ""}
    elapsed = time.perf_counter() - t0
    return results, elapsed


def safe_compare(rxn_a: str, rxn_b: str) -> dict[str, bool]:
    try:
        m_strict = compare_reactions(rxn_a, rxn_b, stereo=False, equivalence_lenient=False)
        m_lenient = compare_reactions(rxn_a, rxn_b, stereo=False, equivalence_lenient=True)
        return {
            "exact_match": bool(m_strict.exact_match),
            "equivalent_match": bool(m_strict.equivalent_match),
            "equivalent_lenient": bool(m_lenient.equivalent_match),
        }
    except Exception:
        return {"exact_match": False, "equivalent_match": False, "equivalent_lenient": False}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--n-jobs", type=int, default=1)
    args = parser.parse_args()

    with open(args.input, encoding="utf-8") as f:
        items = json.load(f)

    unique_rxns = sorted({it["reaction"] for it in items if it.get("reaction")})
    raw_synrbl, elapsed = run_synrbl_unique(unique_rxns, n_jobs=args.n_jobs)

    out_items = []
    for it in items:
        orig_rxn = it["reaction"]
        ours_rxn = it.get("ours_reaction")
        raw = raw_synrbl.get(orig_rxn, {"solved": False, "issue": "not_run", "reaction": ""})
        solved_flag = str(raw.get("solved", False)).lower() in ("true", "1")
        comp_rxn = raw.get("reaction", "") or ""
        can_comp = canonicalize_rxn(comp_rxn) if (solved_flag and comp_rxn) else None
        bal_ok, bal_reason = check_rdkit_atom_charge_balance(can_comp) if can_comp else (False, "unsolved_or_invalid")

        synrbl_entry = {
            "ok": bool(solved_flag and can_comp is not None and bal_ok),
            "solved": solved_flag,
            "solved_by": raw.get("solved_by"),
            "confidence": raw.get("confidence"),
            "canonical_reaction": can_comp,
            "raw_reaction": comp_rxn,
            "balanced_atom_charge": bal_ok,
            "balance_reason": bal_reason,
            "failure_reason": None if (solved_flag and can_comp and bal_ok) else (raw.get("issue") or bal_reason or "synrbl_unsolved"),
            "diff": diff_species(orig_rxn, can_comp) if can_comp else None,
        }

        cmp_synrbl_ours = None
        if synrbl_entry["ok"] and ours_rxn:
            cmp_synrbl_ours = safe_compare(synrbl_entry["canonical_reaction"], ours_rxn)

        out_items.append({
            "id": it.get("id"),
            "reaction": orig_rxn,
            "synrbl": synrbl_entry,
            "cmp_synrbl_ours": cmp_synrbl_ours,
        })

    with open(args.output, "w", encoding="utf-8") as f:
        json.dump({
            "elapsed_seconds": elapsed,
            "unique_reactions": len(unique_rxns),
            "items": out_items,
        }, f, indent=2)


if __name__ == "__main__":
    main()
