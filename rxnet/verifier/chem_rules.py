"""Deterministic chemical well-formedness & regioselectivity rules."""
"""Fundamental chemistry rules applied after mass balance.

Each rule is a textbook constraint that a balanced equation can still violate.
Input: balanced equation as reactant / product SMILES lists (coproducts included).
Output: list of rule names that fire (a fired rule moves the reaction to the flagged tier).
"""
from rdkit import Chem

def M(s):
    return Chem.MolFromSmiles(s)

P = {k: Chem.MolFromSmarts(v) for k, v in {
    # R9 unstable species (Erlenmeyer rule and textbook unstable groups)
    "enol": "[CX3]=[CX3][OX2H1]",
    "gem_diol": "[CX4]([OX2H1])[OX2H1,OX2][#6,#1]",
    "gem_diol_strict": "[CX4;!R]([OX2H1])[OX2H1]",
    "hydroxy_epoxide": "[OX2H1][CX4;r3]1[CX4;r3][OX2;r3]1",
    "cyclic_hemiacetal_small": "[OX2H1][CX4;r4,r3][OX2;r4,r3]",
    "carbonic_acid": "[OX2H1,NX3][CX3](=O)[OX2H1]",
    # R10 acyl halide from acid + HX
    "acyl_chloride": "[CX3](=O)[Cl,Br]",
    "cooh": "[CX3](=O)[OX2H1]",
    # R11 ester formation
    "ester": "[#6][CX3](=O)[OX2][#6;!$([CX3]=O)]",
    "anhydride": "[CX3](=O)[OX2][CX3](=O)",
    "alcohol": "[CX4][OX2H1]",
    # R12 reverse neutralisation
    "hydroxide": "[OX1H1-]",
}.items()}

def has(mol, key):
    return mol is not None and mol.HasSubstructMatch(P[key])

def count(mol, key):
    return 0 if mol is None else len(mol.GetSubstructMatches(P[key]))

STRONG_ACIDS = {Chem.MolToSmiles(M(s)) for s in ["Cl", "Br", "OS(=O)(=O)O", "O=[N+]([O-])O"]}

def rules(reactants, products):
    fired = []
    R = [M(s) for s in reactants]
    Pm = [M(s) for s in products]
    can_p = {Chem.MolToSmiles(m) for m in Pm if m is not None}
    can_r = {Chem.MolToSmiles(m) for m in R if m is not None}

    # R9 unstable species: any species on either side
    for m in R + Pm:
        if m is None:
            continue
        if has(m, "enol") or has(m, "gem_diol_strict") or has(m, "hydroxy_epoxide") \
           or has(m, "cyclic_hemiacetal_small") or has(m, "carbonic_acid"):
            fired.append("R9 unstable species")
            break

    # R10 acid + HX -> acyl halide + water (hydrolysis runs the other way)
    if any(has(m, "acyl_chloride") for m in Pm) and "O" in can_p \
       and any(has(m, "cooh") for m in R) and (can_r & STRONG_ACIDS):
        fired.append("R10 acyl halide from acid + HX")

    # R11 ester formed with water as coproduct but no free acid among reactants
    #     (transesterification releases an alcohol, anhydride acylation releases an acid;
    #      oxidative esterification aldehyde + alcohol + O2 is allowed)
    new_ester = sum(count(m, "ester") for m in Pm) > sum(count(m, "ester") for m in R)
    if new_ester and "O" in can_p and not any(has(m, "cooh") for m in R):
        oxidative = ("O=O" in can_r and any(has(m, "alcohol") for m in R)) or ("OO" in can_r)
        if not oxidative:
            fired.append("R11 ester with wrong coproduct")

    # R12 reverse neutralisation: strong acid and hydroxide on the same product side
    if (can_p & STRONG_ACIDS) and any(has(m, "hydroxide") for m in Pm):
        fired.append("R12 acid and base co-produced")

    return fired

legacy_rules = rules

"""Layered stack of fundamental chemistry rules applied to a balanced equation.

Each rule is deterministic, cites a textbook or literature basis, and returns a short reason when it fires.
Rules are grouped in layers; a fired rule moves a step to the flagged tier (it is never deleted).

Layer A  Conservation      A1 atoms (MILP verifier, upstream)   A2 charge   A3 valence (RDKit sanitisation)
Layer B  Species stability B1 Erlenmeyer / unstable groups      B2 Bredt's rule   B3 strained small rings
Layer C  Thermodynamics    C1 reaction Gibbs energy, tabulated data else Joback group contribution
Layer D  Mechanism         D1 leaving-group coproducts (acyl transfer)   D2 acyl halide from acid + HX
                           D3 reverse neutralisation   D4 unrecognised disproportionation
                           D5 regiochemistry of additions (Markovnikov / conjugate addition)
Layer E  Precedent         literature stamp (label only, computed elsewhere)
"""
from rdkit import Chem, RDLogger
RDLogger.DisableLog("rdApp.*")


EN = {"O", "N", "S", "F", "Cl", "Br", "I", "P"}

def _M_unsanitized(s):
    return Chem.MolFromSmiles(s, sanitize=False)

# ---------------- Layer A ----------------
def a2_charge(R, P, co):
    def q(smi):
        m = Chem.MolFromSmiles(smi)
        return sum(a.GetFormalCharge() for a in m.GetAtoms()) if m else 0
    nr = len(R)
    tot = sum(co[i] * q(s) for i, s in enumerate(R)) - sum(co[nr + j] * q(s) for j, s in enumerate(P))
    return ["A2 charge not conserved"] if tot != 0 else []

def a3_valence(R, P):
    bad = []
    for s in R + P:
        m = Chem.MolFromSmiles(s, sanitize=False)
        try:
            Chem.SanitizeMol(m)
        except Exception:
            bad.append(s)
    return [f"A3 invalid valence in {', '.join(bad)}"] if bad else []

# ---------------- Layer B ----------------
def b2_bredt(P):
    """double bond at a bridgehead of a bicyclic system with both rings < 8 atoms (Bredt 1924; Wiseman 1967)"""
    for s in P:
        m = Chem.MolFromSmiles(s)
        if m is None:
            continue
        ri = m.GetRingInfo()
        for b in m.GetBonds():
            if b.GetBondType() != Chem.BondType.DOUBLE or b.GetIsAromatic():
                continue
            for a in (b.GetBeginAtom(), b.GetEndAtom()):
                rings = [r for r in ri.AtomRings() if a.GetIdx() in r]
                if len(rings) >= 2 and a.GetDegree() >= 3:
                    small = [r for r in rings if len(r) < 8]
                    # fused (shared bond) systems are allowed; bridged = the two rings share >2 atoms
                    for i in range(len(small)):
                        for j in range(i + 1, len(small)):
                            if len(set(small[i]) & set(small[j])) > 2:
                                return ["B2 Bredt's rule: bridgehead double bond in a small bicycle"]
    return []

STRAIN = [Chem.MolFromSmarts(x) for x in ("[#6;r3]#[#6]", "[#6;r4]#[#6]", "[#6;r5]#[#6]", "[#6;r6]#[#6]",
                                          "[C;r3]=[C;r3]=[C]")]
def b3_strain(P):
    for s in P:
        m = Chem.MolFromSmiles(s)
        if m is not None and any(m.HasSubstructMatch(p) for p in STRAIN):
            return ["B3 alkyne or cumulene in a ring of < 7 atoms"]
    return []

# ---------------- Layer C ----------------
_GF = {}
def gf_hf(smi):
    """(Hf, Gf) gas phase, J/mol, 298 K: tabulated (ATcT/CRC/TRC via chemicals) else Joback (1987)"""
    if smi in _GF:
        return _GF[smi]
    out = None
    try:
        from .features import cas_of
        from chemicals.reaction import Hfg, S0g
        cas = cas_of(smi)
        if cas and Hfg(cas) is not None and S0g(cas) is not None:
            out = ("tab", Hfg(cas), S0g(cas))
    except Exception:
        pass
    if out is None:
        try:
            from thermo.group_contribution.joback import Joback
            m = Chem.MolFromSmiles(smi)
            if m is not None and m.GetNumHeavyAtoms() > 1:
                e = Joback(m).estimate()
                if e.get("Hf") is not None and e.get("Gf") is not None:
                    out = ("job", e["Hf"], e["Gf"])
        except Exception:
            pass
    _GF[smi] = out
    return out

ELEM_S0 = None
def c1_thermo(R, P, co, threshold_kj=80.0, process=""):
    """flag when dG_r > threshold at every T in 298-1000 K, per mol of target.
    threshold 80 kJ/mol corresponds to K < 1e-4 at 1000 K; a priori, not fitted.
    Electrochemical, photochemical and plasma processes are exempt (work input)."""
    if any(w in (process or "").lower() for w in ("electro", "photo", "plasma", "chlor-alkali", "chloralkali")):
        return [], None
    # convert everything to (dH, dG298) per species; tabulated S0 is absolute, Joback gives Gf of formation
    data = [gf_hf(Chem.MolToSmiles(Chem.MolFromSmiles(s))) for s in R + P]
    if any(d is None for d in data):
        return [], None
    nr = len(R)
    sgn = [-1] * nr + [1] * len(P)
    if all(d[0] == "tab" for d in data):
        dH = sum(sgn[i] * co[i] * d[1] for i, d in enumerate(data))
        dS = sum(sgn[i] * co[i] * d[2] for i, d in enumerate(data))
    else:
        # need Gf for tabulated species too: compute from elements is not available; use Joback for all
        try:
            from thermo.group_contribution.joback import Joback
            hg = []
            for s in R + P:
                m = Chem.MolFromSmiles(s)
                small = {"O": (-241826, -228582), "[H][H]": (0, 0), "O=O": (0, 0), "O=C=O": (-393510, -394359),
                         "[C-]#[O+]": (-110530, -137168), "Cl": (-92310, -95300), "N": (-45900, -16400),
                         "N#N": (0, 0), "C": (-74870, -50500), "ClCl": (0, 0)}
                cs = Chem.MolToSmiles(m)
                if cs in small:
                    hg.append(small[cs]); continue
                e = Joback(m).estimate()
                if e.get("Hf") is None or e.get("Gf") is None:
                    return [], None
                hg.append((e["Hf"], e["Gf"]))
        except Exception:
            return [], None
        dH = sum(sgn[i] * co[i] * h for i, (h, g) in enumerate(hg))
        dG = sum(sgn[i] * co[i] * g for i, (h, g) in enumerate(hg))
        dS = (dH - dG) / 298.15
    n = co[nr]
    dGmin = min((dH - T * dS) / n / 1000 for T in (298.15, 500, 700, 1000))
    if dGmin > threshold_kj:
        return [f"C1 thermodynamically uphill at 298-1000 K (dG >= {dGmin:.0f} kJ/mol)"], dGmin
    return [], dGmin

# ---------------- Layer D ----------------
def ox_state_C(m):
    """mean oxidation state of carbon atoms (bond-counting convention)"""
    vals = []
    for a in m.GetAtoms():
        if a.GetSymbol() != "C":
            continue
        ox = a.GetFormalCharge()
        ox -= a.GetTotalNumHs()
        for b in a.GetBonds():
            o = b.GetOtherAtom(a)
            if o.GetSymbol() in EN:
                ox += int(round(b.GetBondTypeAsDouble()))
        vals.append(ox)
    return (sum(vals) / len(vals), len(vals)) if vals else (None, 0)

AROM_ALD = Chem.MolFromSmarts("[CX3H1](=O)")
SUGAR = Chem.MolFromSmarts("[CX4]([OX2H1])[CX4]([OX2H1])[CX4]([OX2H1])")
COOH = Chem.MolFromSmarts("[CX3](=O)[OX2H1]")
def d4_disproportionation(R, P, process=""):
    """one carbon-containing reactant giving one more-reduced and one more-oxidised carbon product.
    Recognised classes are exempt: decarboxylation (product + CO2 = reactant), Cannizzaro / Tishchenko
    (aldehydes), fermentation of sugars, and processes labelled as such."""
    Rc = [s for s in R if s not in ("O", "[H][H]", "O=O")]
    if len(Rc) != 1:
        return []
    r = Chem.MolFromSmiles(Rc[0])
    if r is None:
        return []
    oxr, nr = ox_state_C(r)
    if nr == 0:
        return []
    ps = [(s, Chem.MolFromSmiles(s)) for s in P]
    ox = [(s,) + ox_state_C(m) for s, m in ps if m is not None]
    ox = [o for o in ox if o[2] > 0]
    if len(ox) < 2:
        return []
    lo = min(o[1] for o in ox); hi = max(o[1] for o in ox)
    if not (lo < oxr - 1e-9 and hi > oxr + 1e-9):
        return []
    p = (process or "").lower()
    if any(w in p for w in ("ferment", "cannizzaro", "tishchenko", "disproportion", "decarboxyl")):
        return []
    if r.HasSubstructMatch(AROM_ALD) or r.HasSubstructMatch(SUGAR):
        return []
    # exact decarboxylation: reactant formula = product + CO2
    if "O=C=O" in [Chem.MolToSmiles(m) for _, m in ps if m is not None] and r.HasSubstructMatch(COOH):
        others = [m for s, m in ps if m is not None and Chem.MolToSmiles(m) != "O=C=O"]
        if len(others) == 1:
            from collections import Counter
            def f(m):
                mh = Chem.AddHs(m); return Counter(a.GetSymbol() for a in mh.GetAtoms())
            if f(others[0]) + Counter({"C": 1, "O": 2}) == f(r):
                return []
    return ["D4 unrecognised disproportionation of a single reactant"]

ALKENE = Chem.MolFromSmarts("[CX3;!a]=[CX3;!a]")
MICHAEL = Chem.MolFromSmarts("[CX3;!a]=[CX3;!a][CX3,CX2]=,#[O,N]")
def d5_regiochemistry(R, P, process="", mapper=None):
    """acid-catalysed addition of H2O / HX / ROH to a C=C follows Markovnikov (1870);
    to an alpha,beta-unsaturated carbonyl or nitrile it is a conjugate (beta) addition.
    Uses RXNMapper atom maps; peroxide, hydroboration and anti-Markovnikov processes are exempt."""
    p = (process or "").lower()
    if any(w in p for w in ("hydrobor", "anti-markov", "peroxide", "radical", "hydroformyl", "enzymat")):
        return []
    alk = [s for s in R if Chem.MolFromSmiles(s) is not None and Chem.MolFromSmiles(s).HasSubstructMatch(ALKENE)]
    adds = [s for s in R if s in ("O", "Cl", "Br", "CO", "CCO", "N")]
    if len(alk) != 1 or len(adds) != 1 or len(R) != 2 or len(P) != 1:
        return []
    if mapper is None:
        return []
    n_alk_r = sum(len(Chem.MolFromSmiles(s).GetSubstructMatches(ALKENE)) for s in R)
    n_alk_p = sum(len(Chem.MolFromSmiles(s).GetSubstructMatches(ALKENE)) for s in P)
    if n_alk_p >= n_alk_r:      # the C=C survives: not an addition across it
        return []
    try:
        res = mapper.get_attention_guided_atom_maps([".".join(R) + ">>" + P[0]])[0]["mapped_rxn"]
    except Exception:
        return []
    lhs, rhs = res.split(">>")
    lm = [Chem.MolFromSmiles(x) for x in lhs.split(".")]
    pm = Chem.MolFromSmiles(rhs)
    if pm is None:
        return []
    amap_p = {a.GetAtomMapNum(): a for a in pm.GetAtoms()}
    for m in lm:
        if m is None or not m.HasSubstructMatch(ALKENE):
            continue
        is_michael = m.HasSubstructMatch(MICHAEL)
        for i, j in m.GetSubstructMatches(ALKENE):
            ai, aj = m.GetAtomWithIdx(i), m.GetAtomWithIdx(j)
            ni, nj = ai.GetAtomMapNum(), aj.GetAtomMapNum()
            if ni not in amap_p or nj not in amap_p:
                continue
            # which carbon gained the heteroatom from the addend?
            def gained(num, react_atom):
                pa = amap_p[num]
                het_p = sum(1 for nb in pa.GetNeighbors() if nb.GetSymbol() in EN)
                het_r = sum(1 for nb in react_atom.GetNeighbors() if nb.GetSymbol() in EN)
                return het_p > het_r
            gi, gj = gained(ni, ai), gained(nj, aj)
            if not gi and not gj:
                # did the addend's heteroatom end up on some other carbon?
                het_gain = any(sum(1 for nb in pa.GetNeighbors() if nb.GetSymbol() in EN) >
                               sum(1 for nb in ra.GetNeighbors() if nb.GetSymbol() in EN)
                               for ra in m.GetAtoms() if ra.GetSymbol() == "C" and ra.GetAtomMapNum() in amap_p
                               for pa in [amap_p[ra.GetAtomMapNum()]])
                if het_gain:
                    return ["D5 addend attached to a carbon that is not part of the double bond"]
                continue
            if gi == gj:
                continue
            got, other = (ai, aj) if gi else (aj, ai)
            if is_michael:
                # heteroatom must go to the beta carbon (the one not bonded to the carbonyl carbon)
                def next_to_carbonyl(a):
                    return any(nb.GetSymbol() == "C" and any(b.GetBondTypeAsDouble() >= 2 and b.GetOtherAtom(nb).GetSymbol() in ("O", "N")
                                                            for b in nb.GetBonds()) for nb in a.GetNeighbors() if nb.GetIdx() not in (ai.GetIdx(), aj.GetIdx()))
                if next_to_carbonyl(got) and not next_to_carbonyl(other):
                    return ["D5 conjugate addition at the alpha instead of the beta carbon"]
            else:
                if got.GetTotalNumHs() > other.GetTotalNumHs():
                    return ["D5 anti-Markovnikov addition without a radical or hydroboration process"]
    return []

# ---------------- stack ----------------
def stack(R, P, co, process="", mapper=None, use_thermo=True):
    """returns (flags, warnings, dG): flags move a step to the flagged tier; warnings are reported only"""
    if any(Chem.MolFromSmiles(s) is None for s in R + P):
        return ["unparsed"], [], None
    fired = []
    warn = []
    fired += a2_charge(R, P, co)
    fired += a3_valence(R, P)
    fired += [{"R9 unstable species": "B1 unstable species (Erlenmeyer rule and textbook groups)",
               "R10 acyl halide from acid + HX": "D2 acyl halide from acid + HX",
               "R11 ester with wrong coproduct": "D1 ester with wrong leaving-group coproduct",
               "R12 acid and base co-produced": "D3 reverse neutralisation"}[x] for x in legacy_rules(R, P)]
    fired += b2_bredt(P)
    fired += b3_strain(P)
    fired += d5_regiochemistry(R, P, process, mapper)
    warn += d4_disproportionation(R, P, process)
    dg = None
    if use_thermo and not any("." in s or "+" in s or "-]" in s for s in R + P):
        f, dg = c1_thermo(R, P, co, process=process)
        warn += f
    return fired, warn, dg

ORTHO_DIAMINE = Chem.MolFromSmarts("c1([NX3H2])c([NX3H2])cccc1")
ORTHO_DIHALO = Chem.MolFromSmarts("c1([Cl,Br,I,F])c([Cl,Br,I,F])cccc1")
UNPROT_ANILINE = Chem.MolFromSmarts("[c]([NX3H2])")
ORTHO_NITRO_ANILINE = Chem.MolFromSmarts("c1([NX3H2])c([$([NX3](=O)=O),$([NX3+](=O)[O-])])cccc1")
HNO3_CAN = {Chem.MolToSmiles(Chem.MolFromSmiles(s)) for s in ("O=[N+]([O-])O", "O[N+](=O)[O-]") if Chem.MolFromSmiles(s)}

# D6 is an optional single-case check kept outside the default rule stack.
def d6_aromatic_trap(R, P, process=""):
    """Catch textbook intramolecular traps and unprotected aniline strong-acid nitration:
    1. o-phenylenediamine under diazotisation/Sandmeyer conditions cyclises to benzotriazole instead of double substitution.
    2. Direct HNO3 ortho-nitration of unprotected aniline undergoes protonation (meta-directing anilinium) and tar oxidation."""
    rmols = [Chem.MolFromSmiles(s) for s in R if Chem.MolFromSmiles(s) is not None]
    pmols = [Chem.MolFromSmiles(s) for s in P if Chem.MolFromSmiles(s) is not None]
    rcan = {Chem.MolToSmiles(m) for m in rmols}
    pcan = {Chem.MolToSmiles(m) for m in pmols}
    if any(m.HasSubstructMatch(ORTHO_DIAMINE) for m in rmols):
        if any(m.HasSubstructMatch(ORTHO_DIHALO) for m in pmols) or "N#N" in pcan:
            return ["D6 o-phenylenediamine diazotisation cyclises to benzotriazole instead of double Sandmeyer"]
    if (rcan & HNO3_CAN) and any(m.HasSubstructMatch(UNPROT_ANILINE) for m in rmols):
        if any(m.HasSubstructMatch(ORTHO_NITRO_ANILINE) for m in pmols):
            return ["D6 direct HNO3 ortho-nitration of unprotected aniline (requires N-acyl protection)"]
    return []

# D7 is an optional single-case check kept outside the default rule stack.
def d7_pox_misbalance(R, P, co=None, process=""):
    """Guard against MILP rebalancing of alkane partial oxidation (CH4 + O2 -> CO) into steam-producing
    partial combustion (2 CH4 + 3 O2 -> 2 CO + 4 H2O) with zero H2 produced."""
    rcan = [Chem.MolToSmiles(Chem.MolFromSmiles(s)) for s in R if Chem.MolFromSmiles(s) is not None]
    pcan = [Chem.MolToSmiles(Chem.MolFromSmiles(s)) for s in P if Chem.MolFromSmiles(s) is not None]
    if "C" in rcan and "O=O" in rcan and "[C-]#[O+]" in pcan and "O" in pcan and "[H][H]" not in pcan:
        if len(pcan) == 2:
            return ["D7 methane partial oxidation to CO balanced by oxidising all H to H2O instead of H2"]
    return []


_MAPPER = None
MAPPER_STATUS = "not loaded"


def _mapper():
    global _MAPPER, MAPPER_STATUS
    if _MAPPER is None and MAPPER_STATUS == "not loaded":
        try:
            from rxnmapper import RXNMapper
            _MAPPER = RXNMapper()
            MAPPER_STATUS = "ok"
        except Exception as e:
            MAPPER_STATUS = f"unavailable ({type(e).__name__}); D5 skipped"
            print(f"[VERIFIER WARNING] RXNMapper unavailable ({type(e).__name__}: {e}); D5 skipped.", flush=True)
    return _MAPPER


def chem_flags(reactants, products, process=""):
    R, P_list = list(reactants), list(products)
    fired = list(rules(R, P_list))
    fired += a3_valence(R, P_list) + b2_bredt(P_list) + b3_strain(P_list)
    try:
        from .features import balance as sym_balance
        co = sym_balance(R, P_list)
    except Exception:
        co = None
    if co:
        fired += a2_charge(R, P_list, co)
    m = _mapper()
    if m is not None:
        try:
            fired += d5_regiochemistry(R, P_list, process, m)
        except Exception:
            pass
    return fired
