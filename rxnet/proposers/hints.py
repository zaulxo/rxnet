"""Rule hints: which DORAnet reaction rules can form a given target, grouped by reaction class.

No LLM is involved. For each of DORAnet's 386 retro operators we try the target in every
template slot, fill the other slots with small helper molecules (the co-products of the forward
reaction, e.g. H2O for a hydration) and run the operator with RDKit. Every operator that fires
gives a rule-derived disconnection (rule name, class, example precursors).

The result is used in two ways:
  - `hint_block()` turns it into a short text block for the LLM prompt (classes + 1-2 examples),
    so the LLM sees the relevant rule groups only, not all 386 rules;
  - `applicable_classes()` is logged next to the LLM output, so we can check later whether the
    LLM covered the classes the rules say are possible.

Note on independence: the rating's N1 novelty label ("known reaction type") also comes from
DORAnet rules. Proposals made with hints will get N1 more often by construction; report the
hinted and unhinted runs separately (a rule match never feeds the feasibility score).
"""
from __future__ import annotations

import hashlib
import itertools
import json
import os
import threading
from collections import Counter, defaultdict
from typing import Dict, List, Optional

from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem

RDLogger.DisableLog("rdApp.*")

from .classes import rule_class

# small molecules allowed in the non-target slots of a retro operator (forward co-products)
HELPERS = {
    "H2": "[H][H]", "H2O": "O", "O2": "O=O", "CO": "[C-]#[O+]", "CO2": "O=C=O",
    "HCl": "Cl", "HBr": "Br", "HI": "I", "NH3": "N", "N2": "N#N", "CH4": "C",
    "methanol": "CO", "ethanol": "CCO", "acetic acid": "CC(=O)O", "H2O2": "OO",
    "HCN": "C#N", "Cl2": "ClCl", "NO": "[N]=O", "H2S": "S", "SO2": "O=S=O",
}

DORANET_CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache", "doranet_retro.json")

_OPS = None
_OPS_LOCK = threading.Lock()
_DORANET_CACHE_LOCK = threading.Lock()
_RULE_ID_BY_NAME: Dict[str, str] = {}


def _load_ops():
    global _OPS
    if _OPS is not None:
        return _OPS
    with _OPS_LOCK:
        if _OPS is not None:
            return _OPS
        try:
            from doranet.modules.synthetic.Reaction_Smarts_Retro import op_retro_smarts
        except Exception as e:  # doranet not installed in this environment
            raise RuntimeError("DORAnet is not installed (pip install doranet==0.5.7a1)") from e
        ops = []
        for idx, op in enumerate(op_retro_smarts, 1):
            rid = f"R{idx:03d}"
            _RULE_ID_BY_NAME.setdefault(op.name, rid)
            try:
                rxn = AllChem.ReactionFromSmarts(op.smarts)
                rxn.Initialize()
            except Exception:
                continue
            ops.append({"id": rid, "name": op.name, "rxn": rxn, "kek": bool(getattr(op, "kekulize_flag", False)),
                        "cls": rule_class(op.name)})
        _OPS = ops
        return ops


def rule_ids_for_names(names: List[str]) -> List[str]:
    """Map human DORAnet rule names to deterministic rule IDs R001..R386 (zero process names)."""
    if not _RULE_ID_BY_NAME:
        try:
            _load_ops()
        except RuntimeError:
            pass
    out = []
    seen = set()
    for nm in names:
        rid = _RULE_ID_BY_NAME.get(nm)
        if rid is None:
            rid = "R_" + hashlib.sha1(str(nm).encode("utf-8")).hexdigest()[:6].upper()
        if rid not in seen:
            seen.add(rid)
            out.append(rid)
    return out


def _mol(smi, kek):
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return None
    if kek:
        try:
            Chem.Kekulize(m, clearAromaticFlags=True)
        except Exception:
            return None
    return m


def _canon_products(prods) -> Optional[List[str]]:
    out = []
    for p in prods:
        try:
            p = Chem.RWMol(p)
            Chem.SanitizeMol(p)
            s = Chem.MolToSmiles(Chem.RemoveHs(p))
        except Exception:
            return None
        if not s:
            return None
        for frag in s.split("."):
            c = Chem.MolToSmiles(Chem.MolFromSmiles(frag)) if Chem.MolFromSmiles(frag) else None
            if c is None:
                return None
            out.append(c)
    return sorted(out)


def retro_candidates(target: str, max_per_rule: int = 3) -> List[Dict]:
    """All rule-derived one-step disconnections of `target`: [{rule, cls, precursors, helpers}]."""
    tgt_can = Chem.MolToSmiles(Chem.MolFromSmiles(target))
    ops = _load_ops()
    helper_mols = {}
    out = []
    for op in ops:
        rxn = op["rxn"]
        n = rxn.GetNumReactantTemplates()
        tmol = _mol(tgt_can, op["kek"])
        if tmol is None:
            continue
        found = set()
        for slot in range(n):
            if not tmol.HasSubstructMatch(rxn.GetReactantTemplate(slot)):
                continue
            other = [i for i in range(n) if i != slot]
            # helpers that fit each other slot
            choices = []
            for i in other:
                fits = []
                for hname, hsmi in HELPERS.items():
                    key = (hsmi, op["kek"])
                    if key not in helper_mols:
                        helper_mols[key] = _mol(hsmi, op["kek"])
                    hm = helper_mols[key]
                    if hm is not None and hm.HasSubstructMatch(rxn.GetReactantTemplate(i)):
                        fits.append((hname, hm))
                choices.append(fits)
            if any(not c for c in choices):
                continue
            for combo in itertools.product(*choices) if choices else [()]:
                reactants = [None] * n
                reactants[slot] = tmol
                for i, (hname, hm) in zip(other, combo):
                    reactants[i] = hm
                try:
                    outcomes = rxn.RunReactants(tuple(reactants), 50)
                except Exception:
                    continue
                for prods in outcomes:
                    precs = _canon_products(prods)
                    if not precs or tgt_can in precs:
                        continue
                    key = tuple(precs)
                    if key in found:
                        continue
                    found.add(key)
                    out.append({"rule": op["name"], "cls": op["cls"], "precursors": list(key),
                                "helpers": [h for h, _ in combo]})
                    if len(found) >= max_per_rule:
                        break
                if len(found) >= max_per_rule:
                    break
            if len(found) >= max_per_rule:
                break
    return out


def _complexity(precs: List[str]) -> int:
    return sum(Chem.MolFromSmiles(p).GetNumHeavyAtoms() for p in precs if Chem.MolFromSmiles(p))


_EXOTIC = {"S", "Br", "I", "B", "Si", "P", "Sn", "Mg", "Li", "Zn", "Cu", "Pd", "Se", "F"}
_HELPER_CANON = {Chem.MolToSmiles(Chem.MolFromSmiles(s)) for s in HELPERS.values()}


def _elements(smis) -> set:
    out = set()
    for s in smis:
        m = Chem.MolFromSmiles(s)
        if m is not None:
            out |= {a.GetSymbol() for a in m.GetAtoms()}
    return out


def plausible(target: str, precs: List[str]) -> bool:
    """Drop rule outputs that bring in exotic elements the target does not contain (S, Br, B, metals ...)."""
    extra = _elements(precs) - _elements([target])
    return not (extra & _EXOTIC)


def _quality(precs: List[str], stock=None) -> float:
    """share of precursors that are feedstocks or helper molecules, minus a small size penalty."""
    ok = sum(1 for x in precs if x in _HELPER_CANON or (stock is not None and x in stock))
    return ok / max(1, len(precs)) - 0.01 * _complexity(precs)


def group_by_class(cands: List[Dict], stock=None, max_examples: int = 2, target: Optional[str] = None) -> Dict[str, Dict]:
    """class -> {rules, examples, best}; examples prefer feedstock/helper precursors, then small ones."""
    by = defaultdict(lambda: {"rules": [], "examples": [], "best": -9.0})
    for c in cands:
        if target and not plausible(target, c["precursors"]):
            continue
        g = by[c["cls"]]
        if c["rule"] not in g["rules"]:
            g["rules"].append(c["rule"])
        g["examples"].append(c["precursors"])
    for cls, g in by.items():
        uniq = []
        for p in sorted(g["examples"], key=lambda p: -_quality(p, stock)):
            if p not in uniq:
                uniq.append(p)
        g["best"] = round(_quality(uniq[0], stock), 3) if uniq else -9.0
        g["examples"] = uniq[:max_examples]
    return dict(by)


def applicable_classes(target: str) -> List[str]:
    return sorted({c["cls"] for c in retro_candidates(target)})


def hint_block(target: str, stock=None, max_classes: int = 8, max_examples: int = 2,
               cache_path: Optional[str] = None, clean: bool = True) -> str:
    """Text block for the prompt. Empty string if no rule fires.

    When clean=True (default), emits only reaction class + rule id (R001..R386) +
    rule-generated precursors, stripping process names and human rule descriptions.
    """
    cache = {}
    if cache_path and os.path.exists(cache_path):
        try:
            cache = json.load(open(cache_path, encoding="utf-8"))
        except Exception:
            cache = {}
    if target in cache:
        grouped = cache[target]
    else:
        grouped = group_by_class(retro_candidates(target), stock, max_examples, target=target)
        if cache_path:
            cache[target] = grouped
            os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
            json.dump(cache, open(cache_path, "w", encoding="utf-8"), indent=1)
    if not grouped:
        return ""
    # classes whose best example starts from feedstocks first, then classes with many rules
    items = sorted(grouped.items(), key=lambda kv: (-kv[1]["best"], -len(kv[1]["rules"])))[:max_classes]
    lines = ["Reaction classes that a curated rule library (DORAnet) says can form this target. "
             "They are hints to widen your search, not limits; the example precursors are "
             "mechanical rule outputs and may be poor choices industrially:"]
    for cls, g in items:
        ex = " | ".join(" + ".join(p) for p in g["examples"])
        if clean:
            rids = ", ".join(rule_ids_for_names(g["rules"][:3]))
            lines.append(f"- {cls}: rules: {rids}. precursors: {ex}")
        else:
            rules = "; ".join(g["rules"][:3])
            lines.append(f"- {cls}: rules: {rules}. e.g. {ex}")
    return "\n".join(lines)


_HELPER_BY_NAME = {
    k: Chem.MolToSmiles(Chem.MolFromSmiles(v), isomericSmiles=False)
    for k, v in HELPERS.items()
}
_RADICALS_OK_C = {
    Chem.MolToSmiles(Chem.MolFromSmiles(s), isomericSmiles=False)
    for s in ("[N]=O", "[O][N]=O", "O=[N][O]", "O=O")
}


def _flat_smi(smi: str) -> Optional[str]:
    m = Chem.MolFromSmiles(smi) if smi else None
    return Chem.MolToSmiles(m, isomericSmiles=False) if m is not None else None


def _heavy_atoms(smi: str) -> int:
    m = Chem.MolFromSmiles(smi) if smi else None
    return m.GetNumHeavyAtoms() if m is not None else 0


def _species_ok(smi: str) -> bool:
    """Same as rxnet.proposers.engine.species_problem(...) is None without circular import."""
    m = Chem.MolFromSmiles(smi) if smi else None
    if m is None:
        return False
    can = Chem.MolToSmiles(m, isomericSmiles=False)
    if can in _RADICALS_OK_C:
        return True
    if any(a.GetNumRadicalElectrons() for a in m.GetAtoms()):
        return False
    if (
        m.GetNumAtoms() == 1
        and m.GetAtomWithIdx(0).GetFormalCharge() == 0
        and m.GetAtomWithIdx(0).GetSymbol() not in ("C", "N", "O", "S", "Cl", "F", "Br", "I")
        and can not in ("O", "N", "S", "C")
    ):
        return False
    return True


def _atom_charge_signature(smis: List[str]) -> Optional[tuple]:
    atoms: Counter = Counter()
    charge = 0
    for s in smis:
        m = Chem.MolFromSmiles(s) if s else None
        if m is None:
            return None
        mh = Chem.AddHs(m)
        for a in mh.GetAtoms():
            atoms[a.GetSymbol()] += 1
            charge += a.GetFormalCharge()
    return frozenset(atoms.items()), charge


def _exact_balanced(precs: List[str], prod: List[str]) -> bool:
    lhs = _atom_charge_signature(precs)
    rhs = _atom_charge_signature(prod)
    return lhs is not None and rhs is not None and lhs == rhs


def _load_raw_doranet_cands(tgt_can: str, cache_path: Optional[str]) -> List[Dict]:
    """Load or compute raw `retro_candidates(tgt_can)` in `cache_path or DORANET_CACHE`."""
    cpath = cache_path or DORANET_CACHE
    with _DORANET_CACHE_LOCK:
        cache = {}
        if cpath and os.path.exists(cpath):
            try:
                with open(cpath, encoding="utf-8") as f:
                    loaded = json.load(f)
                if isinstance(loaded, dict):
                    cache = loaded
            except Exception:
                cache = {}
        cached = cache.get(tgt_can)
        if isinstance(cached, list):
            return cached

    cands = retro_candidates(tgt_can)

    if cpath and os.path.basename(cpath) != "rule_hints.json":
        with _DORANET_CACHE_LOCK:
            cache = {}
            if os.path.exists(cpath):
                try:
                    with open(cpath, encoding="utf-8") as f:
                        loaded = json.load(f)
                    if isinstance(loaded, dict):
                        cache = loaded
                except Exception:
                    cache = {}
            if not isinstance(cache.get(tgt_can), dict):
                cache[tgt_can] = cands
                os.makedirs(os.path.dirname(cpath) or ".", exist_ok=True)
                tmp = f"{cpath}.tmp.{os.getpid()}.{threading.get_ident()}"
                with open(tmp, "w", encoding="utf-8") as f:
                    json.dump(cache, f, indent=1)
                os.replace(tmp, cpath)
    return cands


def propose_doranet(
    target: str,
    stock=None,
    max_per_class: int = 2,
    k: Optional[int] = 10,
    cache_path: Optional[str] = None,
    clean: bool = True,
) -> List[Dict]:
    """Emit DORAnet rule-derived disconnections as first-class independent proposals (`source='doranet'`)."""
    tgt_can = _flat_smi(target)
    if not tgt_can:
        return []
    tgt_heavy = _heavy_atoms(tgt_can)

    try:
        raw_cands = _load_raw_doranet_cands(tgt_can, cache_path)
    except Exception:
        return []
    if not raw_cands:
        return []

    if not _RULE_ID_BY_NAME:
        try:
            _load_ops()
        except RuntimeError:
            pass

    by_cls: Dict[str, List[Dict]] = defaultdict(list)
    for c in raw_cands:
        precs_raw = c.get("precursors") or []
        precs: List[str] = []
        valid = True
        for p in precs_raw:
            cp = _flat_smi(p)
            if not cp:
                valid = False
                break
            precs.append(cp)
        if not valid or not precs or tgt_can in precs:
            continue
        if not plausible(tgt_can, precs):
            continue
        if not all(_species_ok(p) for p in precs):
            continue
        oversized = max(_heavy_atoms(p) for p in precs) > 2 * tgt_heavy + 8

        helper_smis = [_HELPER_BY_NAME[h] for h in (c.get("helpers") or []) if h in _HELPER_BY_NAME]
        prod = [tgt_can] + helper_smis
        balanced = _exact_balanced(precs, prod)
        prox = sum(1 for x in precs if x in _HELPER_CANON or (stock is not None and x in stock)) / max(1, len(precs))
        total_heavy = sum(_heavy_atoms(p) for p in precs)
        rule_name = str(c.get("rule") or "")
        rule_id = rule_ids_for_names([rule_name])[0] if rule_name else "R000"
        cls = str(c.get("cls") or "other")
        by_cls[cls].append({
            "precs": sorted(precs),
            "prod": prod,
            "rule_id": rule_id,
            "rule_name": rule_name,
            "cls": cls,
            "oversized": oversized,
            "sort_key": (int(oversized), -int(balanced), -prox, total_heavy, rule_id),
        })

    if not by_cls:
        return []

    dedup_cls: Dict[str, List[Dict]] = {}
    for cls, items in by_cls.items():
        items.sort(key=lambda d: d["sort_key"])
        seen_cls = set()
        uniq = []
        for item in items:
            key = tuple(item["precs"])
            if key in seen_cls:
                continue
            seen_cls.add(key)
            uniq.append(item)
        if uniq:
            dedup_cls[cls] = uniq

    ordered_classes = sorted(dedup_cls, key=lambda cl: (dedup_cls[cl][0]["sort_key"], cl))
    cursors = {cl: 0 for cl in ordered_classes}
    picked_per_cls = {cl: 0 for cl in ordered_classes}
    seen_global = set()
    selected: List[Dict] = []

    while True:
        progressed = False
        for cl in ordered_classes:
            if max_per_class is not None and picked_per_cls[cl] >= max_per_class:
                continue
            items = dedup_cls[cl]
            idx = cursors[cl]
            while idx < len(items) and tuple(items[idx]["precs"]) in seen_global:
                idx += 1
            cursors[cl] = idx
            if idx >= len(items):
                continue
            chosen = items[idx]
            cursors[cl] = idx + 1
            seen_global.add(tuple(chosen["precs"]))
            picked_per_cls[cl] += 1
            selected.append(chosen)
            progressed = True
            if k is not None and len(selected) >= k:
                break
        if not progressed or (k is not None and len(selected) >= k):
            break

    out: List[Dict] = []
    for rank, item in enumerate(selected, 1):
        is_over = bool(item.get("oversized"))
        row = {
            "rxn": ".".join(item["precs"]) + ">>" + ".".join(item["prod"]),
            "reac": list(item["precs"]),
            "prod": list(item["prod"]),
            "process": f"DORAnet ({item['rule_id']})",
            "proposal_id": f"DN.{rank}",
            "rationale": f"DORAnet class: {item['cls']}",
            "rank": rank,
            "source": "doranet",
            "doranet_rule_id": item["rule_id"],
            "doranet_rule_name": item["rule_name"],
            "doranet_cls": item["cls"],
            "oversized": is_over,
            "skip_debate": is_over,
        }
        if is_over:
            row["skip_debate_reason"] = "heavy_precursor"
        out.append(row)
    return out
