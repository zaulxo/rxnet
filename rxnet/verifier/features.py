"""Chemistry checks beyond mass balance, computed offline (no API calls).

For each reaction (balanced equation as the network states it) we compute:
  - reaction centre from RXNMapper atom maps: bonds formed, broken, changed in order; C-C bonds formed/broken
  - gas-phase thermochemistry from tabulated data (chemicals package: ATcT / CRC / TRC):
    dH_r, dS_r and dG_r at 298, 700 and 1100 K (Ulich approximation, dH and dS constant)
  - unstable-species SMARTS (Erlenmeyer rule and textbook unstable groups)
"""
import re, math
import sympy
from rdkit import Chem, RDLogger
RDLogger.DisableLog("rdApp.*")

NAME2SMI = {
    "water": "O", "h2o": "O", "h2": "[H][H]", "hydrogen": "[H][H]", "o2": "O=O", "oxygen": "O=O",
    "co2": "O=C=O", "carbon dioxide": "O=C=O", "co": "[C-]#[O+]", "carbon monoxide": "[C-]#[O+]",
    "hcl": "Cl", "hydrogen chloride": "Cl", "nacl": "[Na+].[Cl-]", "methanol": "CO", "ch3oh": "CO",
    "ethanol": "CCO", "c2h5oh": "CCO", "acetic_acid": "CC(=O)O", "acetic acid": "CC(=O)O",
    "acetone": "CC(C)=O", "nh3": "N", "ammonia": "N", "n2": "N#N", "nitrogen": "N#N",
    "methane": "C", "ch4": "C",
}

def canon(s):
    m = Chem.MolFromSmiles(s)
    return Chem.MolToSmiles(m) if m else None

def formula_counts(smi):
    m = Chem.AddHs(Chem.MolFromSmiles(smi))
    c = {}
    for a in m.GetAtoms():
        c[a.GetSymbol()] = c.get(a.GetSymbol(), 0) + 1
    return c

def balance(reactants, products):
    """smallest positive integer coefficients, or None"""
    species = reactants + products
    elems = sorted({e for s in species for e in formula_counts(s)})
    M = sympy.Matrix([[formula_counts(s).get(e, 0) * (1 if i < len(reactants) else -1)
                       for i, s in enumerate(species)] for e in elems])
    ns = M.nullspace()
    if len(ns) == 0:
        return None
    if len(ns) > 1:
        import itertools
        if len(species) > 8:
            return None
        best = None
        for v in itertools.product(range(1, 4), repeat=len(species)):
            if all(x == 0 for x in (M * sympy.Matrix(v))):
                if best is None or sum(v) < sum(best):
                    best = v
        return list(best) if best else None
    v = ns[0]
    lcm = sympy.ilcm(*[x.q for x in v])
    v = [int(x * lcm) for x in v]
    if all(x < 0 for x in v):
        v = [-x for x in v]
    if any(x <= 0 for x in v):
        return None
    g = math.gcd(*v)
    return [x // g for x in v]

def parse_coproducts(repair):
    """repair strings of the kept tier -> list of coproduct SMILES (with multiplicity ignored)"""
    if not isinstance(repair, str) or not repair.strip():
        return []
    r = repair.strip()
    r = re.sub(r"^safe coproducts:\s*", "", r)
    r = re.sub(r"^added co-product\s*", "", r)
    out = []
    for part in re.split(r"[,;]", r):
        p = re.sub(r"^\d+\s*", "", part.strip()).lower()
        if not p:
            continue
        out.append(NAME2SMI.get(p, p) if Chem.MolFromSmiles(p) is None or p in NAME2SMI else p)
    return out

def parse_equation(eq):
    """'a + 2 b >> c + d' or '->' with SMILES -> (reactants, products, coefs)"""
    left, right = re.split(r"\s*>>\s*|\s+->\s+", eq, maxsplit=1)
    def side(t):
        sp, co = [], []
        for term in t.split(" + "):
            term = term.strip()
            mm = re.match(r"^(\d+)\s+(\S+)$", term)
            if mm:
                co.append(int(mm.group(1))); sp.append(mm.group(2))
            else:
                co.append(1); sp.append(term)
        return sp, co
    r, rc = side(left); p, pc = side(right)
    def fix(x):
        return x if Chem.MolFromSmiles(x) is not None else NAME2SMI.get(x.lower(), x)
    r = [fix(x) for x in r]; p = [fix(x) for x in p]
    return r, p, rc + pc

# ---------------- reaction centre ----------------
_mapper = None
def mapper():
    global _mapper
    if _mapper is None:
        from rxnmapper import RXNMapper
        _mapper = RXNMapper()
    return _mapper

def bond_table(side_smiles):
    bonds = {}
    for s in side_smiles.split("."):
        m = Chem.MolFromSmiles(s)
        if m is None:
            continue
        for b in m.GetBonds():
            a, c = b.GetBeginAtom(), b.GetEndAtom()
            ma, mc = a.GetAtomMapNum(), c.GetAtomMapNum()
            if ma and mc:
                key = tuple(sorted((ma, mc)))
                bonds[key] = (b.GetBondTypeAsDouble(), a.GetSymbol(), c.GetSymbol())
    return bonds

def reaction_centre(reactants, products):
    rxn = ".".join(reactants) + ">>" + ".".join(products)
    try:
        res = mapper().get_attention_guided_atom_maps([rxn])[0]
    except Exception:
        return {"rc_ok": False}
    lhs, rhs = res["mapped_rxn"].split(">>")
    br, bp = bond_table(lhs), bond_table(rhs)
    formed = [k for k in bp if k not in br]
    broken = [k for k in br if k not in bp]
    changed = [k for k in br if k in bp and br[k][0] != bp[k][0]]
    def cc(keys, tab):
        return sum(1 for k in keys if tab[k][1] == "C" and tab[k][2] == "C")
    return {"rc_ok": True, "rc_conf": res["confidence"], "rc_formed": len(formed), "rc_broken": len(broken),
            "rc_changed": len(changed), "rc_total": len(formed) + len(broken) + len(changed),
            "cc_formed": cc(formed, bp), "cc_broken": cc(broken, br), "mapped": res["mapped_rxn"]}

# ---------------- thermochemistry ----------------
_cas = {}
def cas_of(smi):
    if smi in _cas:
        return _cas[smi]
    from chemicals.identifiers import search_chemical
    FIXED = {"O": "7732-18-5", "O=O": "7782-44-7", "[H][H]": "1333-74-0", "[C-]#[O+]": "630-08-0",
             "O=C=O": "124-38-9", "Cl": "7647-01-0", "N#N": "7727-37-9", "C": "74-82-8", "N": "7664-41-7",
             "CO": "67-56-1"}
    if smi in FIXED:
        _cas[smi] = FIXED[smi]; return FIXED[smi]
    c = None
    try:
        c = search_chemical("InChI=" + Chem.MolToInchi(Chem.MolFromSmiles(smi))[6:]).CASs
    except Exception:
        c = None
    _cas[smi] = c
    return c

def thermo(reactants, products, coefs):
    from chemicals.reaction import Hfg, S0g
    dH = dS = 0.0
    nr = len(reactants)
    for i, s in enumerate(reactants + products):
        sign = -1 if i < nr else 1
        if "." in s:            # salts: no gas-phase data
            return {"th_ok": False}
        cas = cas_of(canon(s) or s)
        if not cas:
            return {"th_ok": False}
        h, sv = Hfg(cas), S0g(cas)
        if h is None or sv is None:
            return {"th_ok": False}
        dH += sign * coefs[i] * h
        dS += sign * coefs[i] * sv
    # per mole of the (first) product
    n = coefs[nr]
    out = {"th_ok": True, "dH": dH / n / 1000, "dS": dS / n}
    for T in (298, 700, 1100):
        out[f"dG{T}"] = (dH - T * dS) / n / 1000
    out["dGmin"] = min(out["dG298"], out["dG700"], out["dG1100"])
    return out

# ---------------- unstable species ----------------
UNSTABLE = {
    "enol (Erlenmeyer)": "[CX3]=[CX3][OX2H1]",
    "gem-diol": "[CX4]([OX2H1])[OX2H1]",
    "carbonic/carbamic acid": "[OX2H1,NX3][CX3](=O)[OX2H1]",
    "ynol": "[CX2]#[CX2][OX2H1]",
    "enamine NH (tautomerises)": "[CX3]=[CX3][NX3H2]",
}
_pat = {k: Chem.MolFromSmarts(v) for k, v in UNSTABLE.items()}
def unstable(products):
    hits = []
    for s in products:
        m = Chem.MolFromSmiles(s)
        if m is None:
            continue
        for k, p in _pat.items():
            if m.HasSubstructMatch(p):
                hits.append(k)
    return sorted(set(hits))

def all_features(reactants, products, coefs):
    f = {}
    f.update(reaction_centre(reactants, products))
    f.update(thermo(reactants, products, coefs))
    f["unstable"] = ";".join(unstable(products[:1]))   # target only
    return f
