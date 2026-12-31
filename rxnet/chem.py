import csv
from rdkit import Chem, RDLogger
RDLogger.DisableLog("rdApp.*")

# co-reagents ignored when comparing precursor sets to known routes
REAGENTS = {"O", "[H][H]", "O=O"}

def canon(smi):
    m = Chem.MolFromSmiles(smi.strip()) if smi else None
    return Chem.MolToSmiles(m) if m else None

def canon_set(parts):
    out = []
    for p in parts:
        for frag in p.split("."):
            c = canon(frag)
            if c is None:
                return None
            out.append(c)
    return sorted(set(out))

def core(precursors):
    """precursor set without small co-reagents; splits dot-separated fragments so ion-pair salt nodes match key"""
    frags = set()
    for p in precursors:
        for frag in p.split("."):
            c = canon(frag)
            if c and c not in REAGENTS:
                frags.add(c)
    return frozenset(frags)

def heavy_atoms(smi):
    m = Chem.MolFromSmiles(smi)
    return m.GetNumHeavyAtoms() if m else 0

class Stock:
    def __init__(self, path=None, smiles=()):
        self.items = {}
        if path:
            with open(path, newline="") as f:
                for row in csv.DictReader(f):
                    c = canon(row["smiles"])
                    if c:
                        self.items[c] = row.get("name", c)
        for s in smiles:
            c = canon(s)
            if c:
                self.items[c] = c
        self.name = path or "inline"

    def __contains__(self, smi):
        return smi in self.items

    def __len__(self):
        return len(self.items)


# ----------------------------------------------------------------------------- shared equation & hashing helpers

import hashlib
import re
from collections import Counter
from typing import Dict, List, Optional, Tuple

ADMITTED = ("balanced", "rebalanced", "repaired")
_COEF = re.compile(r"^\s*(\d+)\s*(.*\S)\s*$")


def sha256_text_normalised(path: str) -> str:
    """SHA-256 of a text file with CRLF folded to LF."""
    data = open(path, "rb").read().replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def parse_side(side: str) -> List[Tuple[int, str]]:
    side = side.strip()
    if not side:
        return []
    if " + " in side:
        parts = side.split(" + ")
    elif re.fullmatch(r"\d+\s+\S+", side):
        parts = [side]
    else:
        parts = re.sub(r"\s+", "", side).split(".")
    out = []
    for part in parts:
        part = part.strip()
        if not part:
            continue
        m = _COEF.match(part)
        if m:
            out.append((int(m.group(1)), m.group(2)))
        else:
            out.append((1, part))
    return out


def parse_equation(eq: str) -> Optional[Tuple[List[Tuple[int, str]], List[Tuple[int, str]]]]:
    if not eq or ">>" not in eq:
        return None
    lhs, rhs = eq.split(">>", 1)
    return parse_side(lhs), parse_side(rhs)


def count_atoms(side: List[Tuple[int, str]]) -> Optional[Tuple[Counter, int]]:
    c, q = Counter(), 0
    for coef, smi in side:
        m = Chem.MolFromSmiles(smi)
        if m is None:
            return None
        m = Chem.AddHs(m)
        for a in m.GetAtoms():
            c[a.GetSymbol()] += coef
            q += coef * a.GetFormalCharge()
    return c, q


def balance_check(eq: str) -> Dict:
    """Independent RDKit recount of a stored equation."""
    parsed = parse_equation(eq)
    if parsed is None:
        return {"ok": False, "problem": "no '>>' in equation"}
    lhs, rhs = parsed
    if not lhs or not rhs:
        return {"ok": False, "problem": "empty side"}
    a, b = count_atoms(lhs), count_atoms(rhs)
    if a is None or b is None:
        return {"ok": False, "problem": "SMILES does not parse"}
    if a[0] != b[0]:
        diff = {
            el: b[0].get(el, 0) - a[0].get(el, 0)
            for el in sorted(set(a[0]) | set(b[0]))
            if b[0].get(el, 0) != a[0].get(el, 0)
        }
        return {
            "ok": False,
            "problem": "atoms differ (products minus reactants): "
            + ", ".join(f"{k}{v:+d}" for k, v in diff.items()),
        }
    if a[1] != b[1]:
        return {"ok": False, "problem": f"charge differs: {a[1]} vs {b[1]}"}
    return {"ok": True, "problem": None}


def final_equation(row: Dict) -> Optional[str]:
    return row.get("balanced_eq") or row.get("rxn") or None
