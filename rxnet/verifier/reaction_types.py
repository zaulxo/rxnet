"""Reaction-type-specific coproduct and co-reactant rules for the verifier.

Specifies for each reaction type:
- allowed_coproducts: byproducts chemically plausible for this transformation
- allowed_coreactants: reagents that may be added to the reactant side (e.g. H2, O2, H2O, Cl2, CO)
- max_main_reactant_coefficient: coefficient cap (default 1 for unimolecular; >1 only for dimerisation/coupling)
- forbidden_coproducts: byproducts explicitly forbidden unless produced by specific pathways
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Optional

from rdkit import Chem, RDLogger
from rxnet.chem import canon

RDLogger.DisableLog("rdApp.*")

COPRODUCTS_SMARTS_CANON = {
    "water": canon("O"),
    "CO2": canon("O=C=O"),
    "H2": canon("[H][H]"),
    "O2": canon("O=O"),
    "HCl": canon("Cl"),
    "NaCl": canon("[Cl-].[Na+]"),
    "methanol": canon("CO"),
    "ethanol": canon("CCO"),
    "acetic_acid": canon("CC(=O)O"),
    "acetone": canon("CC(C)=O"),
    "NH3": canon("N"),
    "N2O": canon("[N-]=[N+]=O"),
    "N2": canon("N#N"),
    "CO": canon("[C-]#[O+]"),
    "H2O2": canon("OO"),
}

# Master rule table per reaction type
TYPE_RULES: dict[str, dict[str, Any]] = {
    "hydrogenation/reduction": {
        "allowed_coproducts": ["water", "methanol", "ethanol", "NH3", "HCl", "NaCl"],
        "allowed_coreactants": ["H2"],
        "max_main_reactant_coefficient": 1,
        "forbidden_coproducts": ["H2", "O2", "acetone", "acetic_acid", "CO2"],
        "description": "Hydrogenation/reduction consumes H2 and may eliminate water/alcohols; never produces H2, O2, or oxidized fragments.",
    },
    "dehydrogenation": {
        "allowed_coproducts": ["H2", "water"],
        "allowed_coreactants": [],
        "max_main_reactant_coefficient": 1,
        "forbidden_coproducts": ["acetone", "acetic_acid", "CO2", "HCl"],
        "description": "Dehydrogenation releases H2 (or water in oxidative dehydrogenation); does not release acetone or acetic acid.",
    },
    "oxidation (partial)": {
        "allowed_coproducts": ["water"],
        "allowed_coreactants": ["O2"],
        "max_main_reactant_coefficient": 1,
        "forbidden_coproducts": ["H2", "CO2", "acetone", "acetic_acid"],
        "description": "Partial oxidation uses O2 and releases water; never releases H2 or cleaves into CO2/acetone.",
    },
    "oxidation (with C-C cleavage)": {
        "allowed_coproducts": ["water", "CO2"],
        "allowed_coreactants": ["O2"],
        "max_main_reactant_coefficient": 2,
        "forbidden_coproducts": ["H2", "acetone", "acetic_acid"],
        "description": "Oxidative cleavage (e.g. naphthalene to phthalic anhydride) uses O2 and releases water + CO2; never releases H2 or acetic acid.",
    },
    "epoxidation": {
        "allowed_coproducts": ["water", "acetic_acid"],
        "allowed_coreactants": ["O2"],
        "max_main_reactant_coefficient": 1,
        "forbidden_coproducts": ["H2", "CO2", "acetone"],
        "description": "Epoxidation with O2/peracid releases water or coproduct acid; never releases H2 or CO2.",
    },
    "hydration": {
        "allowed_coproducts": [],
        "allowed_coreactants": ["water"],
        "max_main_reactant_coefficient": 1,
        "forbidden_coproducts": ["H2", "O2", "CO2", "acetone", "acetic_acid", "water"],
        "description": "Hydration consumes water across a double bond without coproducts; never releases H2.",
    },
    "hydrolysis": {
        "allowed_coproducts": ["methanol", "ethanol", "acetic_acid", "water", "NH3", "NaCl", "HCl", "CO2"],
        "allowed_coreactants": ["water"],
        "max_main_reactant_coefficient": 1,
        "forbidden_coproducts": ["H2", "O2", "acetone"],
        "description": "Hydrolytic cleavage consumes water to liberate carboxylic acids, alcohols, CO2 (from carbonates), or amines; never produces H2 or acetone.",
    },
    "dehydration/condensation": {
        "allowed_coproducts": ["water", "methanol", "ethanol"],
        "allowed_coreactants": [],
        "max_main_reactant_coefficient": 2,
        "forbidden_coproducts": ["H2", "O2", "CO2", "acetone", "acetic_acid"],
        "description": "Dehydration/condensation forms an ether, ester, or olefin with water (or alcohol) elimination.",
    },
    "esterification/transesterification": {
        "allowed_coproducts": ["water", "methanol", "ethanol", "acetic_acid", "HCl", "NaCl", "H2"],
        "allowed_coreactants": [],
        "max_main_reactant_coefficient": 2,
        "forbidden_coproducts": ["O2", "CO2", "acetone"],
        "description": "Esterification forms an ester releasing water, alcohol, HCl (from acyl chlorides), or H2 (dehydrogenative esterification).",
    },
    "chlorination": {
        "allowed_coproducts": ["HCl", "water", "NaCl", "CO2", "CO", "H2"],
        "allowed_coreactants": ["Cl2"],
        "max_main_reactant_coefficient": 2,
        "forbidden_coproducts": ["O2", "acetone", "acetic_acid"],
        "description": "Chlorination substitution with Cl2 releases HCl; carboxylic acid chlorination with phosgene/oxalyl chloride releases HCl, CO2, CO, H2.",
    },
    "hydrochlorination/addition of Cl2": {
        "allowed_coproducts": [],
        "allowed_coreactants": ["HCl", "Cl2"],
        "max_main_reactant_coefficient": 1,
        "forbidden_coproducts": ["H2", "O2", "CO2", "acetone", "acetic_acid", "HCl"],
        "description": "Electrophilic addition of HCl or Cl2 across unsaturated bonds without coproducts.",
    },
    "substitution/halide hydrolysis": {
        "allowed_coproducts": ["HCl", "NaCl", "water", "methanol", "ethanol"],
        "allowed_coreactants": ["water"],
        "max_main_reactant_coefficient": 1,
        "forbidden_coproducts": ["H2", "O2", "CO2", "acetone", "acetic_acid"],
        "description": "Nucleophilic substitution or hydrolysis of halides releasing HCl, NaCl, or water.",
    },
    "diazotization/hydrolysis": {
        "allowed_coproducts": ["N2", "water", "NaCl", "HCl"],
        "allowed_coreactants": ["water"],
        "max_main_reactant_coefficient": 1,
        "forbidden_coproducts": ["H2", "O2", "CO2", "acetone", "acetic_acid"],
        "description": "Diazotization of primary aromatic amines with HNO2 followed by hydrolysis to form phenols, releasing N2 and water.",
    },
    "ammoxidation": {
        "allowed_coproducts": ["water"],
        "allowed_coreactants": ["NH3", "O2"],
        "max_main_reactant_coefficient": 1,
        "forbidden_coproducts": ["H2", "CO2", "acetone", "acetic_acid", "HCl"],
        "description": "Ammoxidation of olefins or alkylarenes with NH3 and O2 releasing water.",
    },
    "transfer hydrogenation": {
        "allowed_coproducts": ["acetone", "water"],
        "allowed_coreactants": [],
        "max_main_reactant_coefficient": 1,
        "forbidden_coproducts": ["H2", "O2", "CO2", "acetic_acid", "HCl"],
        "description": "Transfer hydrogenation with isopropanol yielding acetone coproduct.",
    },
    "nitric-acid oxidation": {
        "allowed_coproducts": ["water", "N2O", "CO2"],
        "allowed_coreactants": [],
        "max_main_reactant_coefficient": 1,
        "forbidden_coproducts": ["H2", "acetone", "acetic_acid"],
        "description": "Nitric acid oxidation releasing water, N2O, and/or CO2.",
    },
    "carbonylation": {
        "allowed_coproducts": ["water", "methanol", "ethanol", "HCl", "acetic_acid"],
        "allowed_coreactants": ["CO", "water", "methanol"],
        "max_main_reactant_coefficient": 1,
        "forbidden_coproducts": ["H2", "O2", "CO2", "acetone"],
        "description": "Carbonylation incorporates CO (e.g. methanol to acetic acid); does not release H2 or CO2.",
    },
    "hydroformylation": {
        "allowed_coproducts": [],
        "allowed_coreactants": ["CO", "H2"],
        "max_main_reactant_coefficient": 1,
        "forbidden_coproducts": ["O2", "CO2", "acetone", "acetic_acid", "HCl"],
        "description": "Hydroformylation adds CO + H2 to an olefin to produce an aldehyde.",
    },
    "decarboxylation": {
        "allowed_coproducts": ["CO2", "water", "acetone"],
        "allowed_coreactants": [],
        "max_main_reactant_coefficient": 2,
        "forbidden_coproducts": ["O2", "HCl"],
        "description": "Decarboxylation loses CO2; ketonic decarboxylation of two acids may eliminate CO2 + H2O (+ acetone if acetic acid).",
    },
    "alkylation/transalkylation": {
        "allowed_coproducts": ["water", "HCl", "methanol"],
        "allowed_coreactants": [],
        "max_main_reactant_coefficient": 1,
        "forbidden_coproducts": ["H2", "O2", "CO2", "acetone"],
        "description": "Friedel-Crafts or catalytic alkylation may eliminate water (from alcohols) or HCl (from alkyl chlorides).",
    },
    "rearrangement/isomerisation": {
        "allowed_coproducts": [],
        "allowed_coreactants": [],
        "max_main_reactant_coefficient": 1,
        "forbidden_coproducts": ["H2", "O2", "CO2", "water", "acetone", "acetic_acid", "HCl"],
        "description": "Isomerization or intramolecular rearrangement has zero coproducts.",
    },
    "cracking/retro-Diels-Alder": {
        "allowed_coproducts": ["H2", "water", "CO2"],
        "allowed_coreactants": [],
        "max_main_reactant_coefficient": 1,
        "forbidden_coproducts": ["acetone", "acetic_acid"],
        "description": "Thermal cracking or retro-Diels-Alder cleaves a larger hydrocarbon/ring.",
    },
    "electrochemical": {
        "allowed_coproducts": ["CO2", "H2", "water", "O2"],
        "allowed_coreactants": [],
        "max_main_reactant_coefficient": 2,
        "forbidden_coproducts": ["acetone", "acetic_acid"],
        "description": "Kolbe electrolysis or electrochemical coupling (e.g. glycolic acid to ethylene glycol) releases CO2 + H2 at electrodes.",
    },
    "fermentation/biochemical": {
        "allowed_coproducts": ["CO2", "water", "ethanol", "H2"],
        "allowed_coreactants": ["water", "O2"],
        "max_main_reactant_coefficient": 6,
        "forbidden_coproducts": ["HCl", "NaCl"],
        "description": "Biochemical fermentation pathways (including C1 syngas fermentation) may release CO2, water, or ethanol.",
    },
    "other": {
        # Permissive fallback for unclassified reactions
        "allowed_coproducts": ["water", "CO2", "H2", "N2O", "HCl", "NaCl", "methanol", "ethanol", "acetic_acid", "acetone", "NH3"],
        "allowed_coreactants": ["O2", "H2"],
        "max_main_reactant_coefficient": 8,
        "forbidden_coproducts": [],
        "description": "Unclassified / other reaction type; fallback to general MILP balancing.",
    },
}


def get_rules_for_type(rxn_type: str) -> dict[str, Any]:
    """Retrieve coproduct rule set for a reaction type."""
    if rxn_type in TYPE_RULES:
        return TYPE_RULES[rxn_type]
    return TYPE_RULES["other"]

# --- reaction type classifier ---


# Common SMARTS functional group definitions
SMARTS_PATTERNS = {
    "alcohol": Chem.MolFromSmarts("[OX2H][CX4]"),
    "phenol": Chem.MolFromSmarts("[OX2H]c"),
    "aldehyde": Chem.MolFromSmarts("[CX3H1](=O)[#6,#1]"),
    "ketone": Chem.MolFromSmarts("[#6][CX3](=O)[#6]"),
    "carboxylic_acid": Chem.MolFromSmarts("[CX3](=O)[OX2H1]"),
    "ester": Chem.MolFromSmarts("[#6][CX3](=O)[OX2H0][#6]"),
    "anhydride": Chem.MolFromSmarts("[CX3](=O)[OX2][CX3](=O)"),
    "epoxide": Chem.MolFromSmarts("[OX2]1[CX4][CX4]1"),
    "alkene": Chem.MolFromSmarts("[CX3]=[CX3]"),
    "alkyne": Chem.MolFromSmarts("[CX2]#[CX2]"),
    "nitrile": Chem.MolFromSmarts("[NX1]#[CX2]"),
    "primary_amide": Chem.MolFromSmarts("[CX3](=O)[NX3H2]"),
    "secondary_amide": Chem.MolFromSmarts("[CX3](=O)[NX3H1][#6]"),
    "tertiary_amide": Chem.MolFromSmarts("[CX3](=O)[NX3H0]([#6])[#6]"),
    "amine_primary": Chem.MolFromSmarts("[NX3H2][#6]"),
    "amine_secondary": Chem.MolFromSmarts("[NX3H1]([#6])[#6]"),
    "amine_tertiary": Chem.MolFromSmarts("[NX3H0]([#6])([#6])[#6]"),
    "alkyl_chloride": Chem.MolFromSmarts("[Cl][CX4]"),
    "aryl_chloride": Chem.MolFromSmarts("[Cl]c"),
    "acyl_chloride": Chem.MolFromSmarts("[CX3](=O)[Cl]"),
    "ether": Chem.MolFromSmarts("[OD2]([#6])[#6]"),
    "nitro": Chem.MolFromSmarts("[$([NX3](=O)=O),$([NX3+](=O)[O-])]"),
}

# Small reagents to ignore when picking main reactants
SMALL_REAGENTS = {
    canon("O"),               # H2O
    canon("[H][H]"),          # H2
    canon("O=O"),             # O2
    canon("OO"),              # H2O2
    canon("[C-]#[O+]"),       # CO
    canon("O=C=O"),           # CO2
    canon("Cl"),              # HCl
    canon("ClCl"),            # Cl2
    canon("N"),               # NH3
    canon("[Na+].[OH-]"),     # NaOH
    canon("[Cl-].[Na+]"),     # NaCl
    canon("[N-]=[N+]=O"),     # N2O
    canon("O=S(=O)(O)O"),     # H2SO4
    canon("O=[N+]([O-])O"),   # HNO3
    canon("O[N+](=O)[O-]"),   # HNO3
    canon("O=NO"),            # HNO2
}


def _get_atom_counts(mol: Chem.Mol) -> Counter:
    c = Counter()
    if mol is None:
        return c
    m = Chem.AddHs(mol)
    for a in m.GetAtoms():
        c[a.GetSymbol()] += 1
    c["__charge__"] += Chem.GetFormalCharge(m)
    return c


def count_functional_groups(mol: Chem.Mol) -> dict[str, int]:
    counts = {}
    if mol is None:
        return counts
    for name, patt in SMARTS_PATTERNS.items():
        if patt is not None:
            counts[name] = len(mol.GetSubstructMatches(patt))
        else:
            counts[name] = 0
    return counts


def classify(
    reactant_smiles: list[str],
    product_smiles: str,
    names: Optional[str] = None,
    process: Optional[str] = None,
) -> dict[str, Any]:
    """Deterministically classify reaction type.

    Returns dict with keys:
        - "type": specific reaction type string
        - "evidence": explanation of the evidence triggering the classification
        - "confidence": "high", "medium", or "low"
    """
    text_context = f"{names or ''} {process or ''}".lower()

    # 1. Textual explicit indicators (high confidence overrides)
    if "kolbe" in text_context or "electrochemical" in text_context or "electrolysis" in text_context:
        # Check if decarboxylation or coupling
        return {
            "type": "electrochemical",
            "evidence": f"Process/name explicitly indicates electrochemical/Kolbe transformation: {names or process}",
            "confidence": "high",
        }

    if "fermentation" in text_context or "biochemical" in text_context or "enzymatic" in text_context or "yeast" in text_context:
        return {
            "type": "fermentation/biochemical",
            "evidence": f"Process/name explicitly indicates biochemical/fermentation route: {names or process}",
            "confidence": "high",
        }

    # Parse product
    p_mol = Chem.MolFromSmiles(product_smiles) if product_smiles else None
    if p_mol is None:
        return {"type": "other", "evidence": "Unparsable product SMILES", "confidence": "low"}
    p_atoms = _get_atom_counts(p_mol)
    p_fg = count_functional_groups(p_mol)

    # Parse reactants
    r_mols = []
    r_canons = []
    main_r_mols = []
    for s in reactant_smiles:
        m = Chem.MolFromSmiles(s)
        if m is not None:
            c = Chem.MolToSmiles(m)
            r_mols.append(m)
            r_canons.append(c)
            if c not in SMALL_REAGENTS:
                main_r_mols.append(m)

    if not main_r_mols and r_mols:
        # All reactants are small reagents
        main_r_mols = r_mols

    # Identify primary main reactant (largest heavy atom count)
    main_r_mol = max(main_r_mols, key=lambda m: m.GetNumHeavyAtoms()) if main_r_mols else None
    r_atoms = _get_atom_counts(main_r_mol) if main_r_mol else Counter()
    r_fg = count_functional_groups(main_r_mol) if main_r_mol else {}

    # Check co-reactants present in reactant list
    has_o2 = any(c == canon("O=O") for c in r_canons)
    has_h2 = any(c == canon("[H][H]") for c in r_canons)
    has_water = any(c == canon("O") for c in r_canons)
    has_co = any(c == canon("[C-]#[O+]") for c in r_canons)
    has_cl2 = any(c == canon("ClCl") for c in r_canons)
    has_hcl = any(c == canon("Cl") for c in r_canons)
    has_h2o2 = any(c in (canon("OO"), canon("O=[O+][O-]")) for c in r_canons)
    has_peracid = any("C(=O)OO" in s for s in reactant_smiles)
    has_nh3 = any(c == canon("N") for c in r_canons)
    has_hno3 = any(c in (canon("O=[N+]([O-])O"), canon("O[N+](=O)[O-]")) for c in r_canons)
    has_hno2 = any(c == canon("O=NO") for c in r_canons)

    # Calculate atom deltas between main reactant and product
    dh = p_atoms.get("H", 0) - r_atoms.get("H", 0)
    do = p_atoms.get("O", 0) - r_atoms.get("O", 0)
    dc = p_atoms.get("C", 0) - r_atoms.get("C", 0)
    dcl = p_atoms.get("Cl", 0) - r_atoms.get("Cl", 0)
    dn = p_atoms.get("N", 0) - r_atoms.get("N", 0)

    # Check Kolbe decarboxylative coupling (e.g. 2 glycolic acid -> ethylene glycol + 2 CO2 + H2)
    if main_r_mol is not None and p_mol is not None and len(main_r_mols) == 1:
        if r_fg.get("carboxylic_acid", 0) == 1 and p_fg.get("carboxylic_acid", 0) == 0:
            r_c_cnt = r_atoms.get("C", 0)
            p_c_cnt = p_atoms.get("C", 0)
            r_non_acid_o = r_atoms.get("O", 0) - 2
            p_o_cnt = p_atoms.get("O", 0)
            if p_c_cnt == 2 * (r_c_cnt - 1) and p_o_cnt == 2 * r_non_acid_o and r_non_acid_o >= 0:
                return {
                    "type": "electrochemical",
                    "evidence": f"Kolbe decarboxylative coupling: 2 R-COOH -> R-R + 2 CO2 + H2 (r_C={r_c_cnt}, p_C={p_c_cnt})",
                    "confidence": "high",
                }

    # Specific reaction classes:

    # 1. Epoxidation
    if p_fg.get("epoxide", 0) > r_fg.get("epoxide", 0) and r_fg.get("alkene", 0) > 0:
        evidence = f"Epoxide ring formed from alkene (alkene {r_fg.get('alkene')} -> {p_fg.get('alkene')}, epoxide +1)"
        if has_peracid or has_h2o2 or has_o2 or "epoxidation" in text_context:
            evidence += "; oxidant present"
        return {"type": "epoxidation", "evidence": evidence, "confidence": "high"}

    # 1.1 Diazotization / Diazonium hydrolysis (Ar-NH2 + HNO2 -> Ar-OH + N2 + H2O)
    if (has_hno2 or "diazot" in text_context) and (r_fg.get("amine_primary", 0) > 0 or "toluidine" in text_context or "aniline" in text_context):
        return {
            "type": "diazotization/hydrolysis",
            "evidence": "Diazotization / diazonium hydrolysis with HNO2 to form phenol/alcohol",
            "confidence": "high",
        }

    # 1.2 Ammoxidation (olefin/alkylarene + NH3 + O2 -> nitrile + H2O)
    if has_nh3 and has_o2 and p_fg.get("nitrile", 0) > r_fg.get("nitrile", 0):
        return {
            "type": "ammoxidation",
            "evidence": f"Ammoxidation with NH3 + O2 forming nitrile (nitrile: {r_fg.get('nitrile')} -> {p_fg.get('nitrile')})",
            "confidence": "high",
        }
    if "ammoxidation" in text_context:
        return {
            "type": "ammoxidation",
            "evidence": f"Ammoxidation indicated by context: {names or process}",
            "confidence": "high",
        }

    # 1.3 Transfer hydrogenation (ketone/aldehyde + isopropanol -> alcohol + acetone)
    has_isopropanol = any(c == canon("CC(C)O") for c in r_canons)
    if has_isopropanol and (p_fg.get("alcohol", 0) > r_fg.get("alcohol", 0) or "transfer hydrogenation" in text_context):
        return {
            "type": "transfer hydrogenation",
            "evidence": "Transfer hydrogenation using isopropanol as hydrogen donor",
            "confidence": "high",
        }

    # 1.4 Nitric acid oxidation (HNO3 as oxidant)
    if has_hno3 or "nitric" in text_context or "hno3" in text_context:
        return {
            "type": "nitric-acid oxidation",
            "evidence": "Nitric acid oxidation (HNO3 present or in context)",
            "confidence": "high",
        }

    # 1.5 Chlorination to acyl chloride from carboxylic acid (e.g. using SOCl2, (COCl)2, COCl2)
    has_acid_react = any(count_functional_groups(m).get("carboxylic_acid", 0) > 0 for m in r_mols)
    if has_acid_react and p_fg.get("acyl_chloride", 0) > 0:
        return {
            "type": "chlorination",
            "evidence": "Carboxylic acid converted to acyl chloride",
            "confidence": "high",
        }

    # 1.6 Substitution of halides / Halide hydrolysis (C-Cl replaced by C-O, C-N, C-OR, or cyclization)
    r_halide_cnt = sum(
        count_functional_groups(m).get("alkyl_chloride", 0)
        + count_functional_groups(m).get("aryl_chloride", 0)
        + count_functional_groups(m).get("acyl_chloride", 0)
        for m in r_mols
    )
    p_halide_cnt = p_fg.get("alkyl_chloride", 0) + p_fg.get("aryl_chloride", 0) + p_fg.get("acyl_chloride", 0)
    if r_halide_cnt > p_halide_cnt and (dc == 0 or len(main_r_mols) >= 2):
        return {
            "type": "substitution/halide hydrolysis",
            "evidence": f"Nucleophilic substitution / halide hydrolysis (halide {r_halide_cnt} -> {p_halide_cnt})",
            "confidence": "high",
        }

    # 2. Chlorination (substitution) vs Hydrochlorination / addition
    if dcl > 0 or p_fg.get("acyl_chloride", 0) > r_fg.get("acyl_chloride", 0) or p_fg.get("aryl_chloride", 0) > r_fg.get("aryl_chloride", 0) or p_fg.get("alkyl_chloride", 0) > r_fg.get("alkyl_chloride", 0):
        # Acyl chloride from carboxylic acid
        if r_fg.get("carboxylic_acid", 0) > 0 and p_fg.get("acyl_chloride", 0) > 0:
            return {
                "type": "chlorination",
                "evidence": f"Carboxylic acid converted to acyl chloride (acid -> acyl chloride, Cl added: {dcl})",
                "confidence": "high",
            }
        # Addition across double bond (dcl=2 and alkene lost, or dcl=1 and dh=1 with no H lost)
        if has_hcl and dc == 0 and dh == 1 and dcl == 1:
            return {
                "type": "hydrochlorination/addition of Cl2",
                "evidence": "HCl addition across double bond (+H, +Cl)",
                "confidence": "high",
            }
        if has_cl2 and dc == 0 and dh == 0 and dcl == 2:
            return {
                "type": "hydrochlorination/addition of Cl2",
                "evidence": "Cl2 addition across double bond (+2 Cl)",
                "confidence": "high",
            }
        # Aromatic or alkyl substitution (H replaced by Cl: dh = -1 per Cl)
        return {
            "type": "chlorination",
            "evidence": f"Chlorine substitution on hydrocarbon/ring (dCl={dcl}, dH={dh})",
            "confidence": "high",
        }

    # 2.5 Oxidative cleavage (O2 present or oxidation, with C lost: dc < 0)
    if (has_o2 or "oxidation" in text_context) and (dc < 0 or do > 0):
        if dc < 0:
            return {
                "type": "oxidation (with C-C cleavage)",
                "evidence": f"Oxidation with carbon cleavage (O2 present/oxidation, dC={dc}, dO={do})",
                "confidence": "high",
            }

    # 3. Esterification / Transesterification (excluding anhydrides)
    if (p_fg.get("ester", 0) > r_fg.get("ester", 0) or "transesterification" in text_context or "esterification" in text_context or (p_fg.get("ester", 0) > 0 and r_fg.get("ester", 0) > 0 and dc != 0)) and p_fg.get("anhydride", 0) == 0:
        if r_fg.get("carboxylic_acid", 0) > 0 or any("alcohol" in str(f) for f in [r_fg]) or r_fg.get("ester", 0) > 0 or r_fg.get("acyl_chloride", 0) > 0:
            return {
                "type": "esterification/transesterification",
                "evidence": f"Esterification / transesterification (ester: {r_fg.get('ester')} -> {p_fg.get('ester')})",
                "confidence": "high",
            }
        if dc > 0 and do > 0:
            return {
                "type": "esterification/transesterification",
                "evidence": f"Ester formation (+{dc} C, +{do} O)",
                "confidence": "high",
            }

    # 4. Hydrolysis
    # Ester -> acid + alcohol, anhydride -> acid, nitrile -> amide/acid, chloralkane -> alcohol
    if has_water or "hydrolysis" in text_context:
        if r_fg.get("ester", 0) > p_fg.get("ester", 0) or r_fg.get("anhydride", 0) > p_fg.get("anhydride", 0) or r_fg.get("nitrile", 0) > p_fg.get("nitrile", 0) or (dc == -1 and do == -1):
            return {
                "type": "hydrolysis",
                "evidence": "Hydrolytic cleavage in presence of water (ester/anhydride/nitrile lost)",
                "confidence": "high",
            }

    # 5. Hydration (addition of H2O across double/triple bond: dc=0, do=1, dh=2)
    if dc == 0 and do == 1 and dh == 2:
        return {
            "type": "hydration",
            "evidence": "Hydration of alkene/alkyne to alcohol/carbonyl (+H2O, dC=0, dO=1, dH=2)",
            "confidence": "high",
        }
    if "hydration" in text_context and has_water:
        return {
            "type": "hydration",
            "evidence": f"Addition of water across multiple bond indicated by context: {names or process}",
            "confidence": "high",
        }

    # 6. Dehydration / Condensation (loss of H2O: dc=0, do=-1, dh=-2, or multiple molecules condensing)
    if dc == 0 and do == -1 and dh == -2:
        return {
            "type": "dehydration/condensation",
            "evidence": "Intramolecular dehydration (-H2O, dC=0, dO=-1, dH=-2)",
            "confidence": "high",
        }
    if r_fg.get("alcohol", 0) > 0 and p_fg.get("ether", 0) > 0 and dc >= 0:
        return {
            "type": "dehydration/condensation",
            "evidence": "Intermolecular alcohol dehydration to ether",
            "confidence": "high",
        }
    if len(main_r_mols) >= 2 and do <= 0 and (r_fg.get("alcohol", 0) > 0 or r_fg.get("carboxylic_acid", 0) > 0):
        # Condensation between two molecules releasing water
        return {
            "type": "dehydration/condensation",
            "evidence": "Intermolecular condensation between reactants",
            "confidence": "medium",
        }

    # 7. Carbonylation / Hydroformylation
    if has_co or "carbonylation" in text_context or "hydroformylation" in text_context:
        if p_fg.get("aldehyde", 0) > r_fg.get("aldehyde", 0) or "hydroformylation" in text_context:
            return {
                "type": "hydroformylation",
                "evidence": "Addition of CO and H2 to form aldehyde (CO + H2 insertion)",
                "confidence": "high",
            }
        return {
            "type": "carbonylation",
            "evidence": f"Carbonylation with CO (+CO, dC={dc}, dO={do})",
            "confidence": "high",
        }
    if dc == 1 and do == 1:
        return {
            "type": "carbonylation",
            "evidence": "Addition of C=O unit (+1 C, +1 O)",
            "confidence": "medium",
        }

    # 8. Decarboxylation
    if dc == -1 and do == -2 and dh >= 0:
        return {
            "type": "decarboxylation",
            "evidence": "Loss of CO2 unit (-1 C, -2 O)",
            "confidence": "high",
        }
    if "decarboxylation" in text_context or "ketonization" in text_context:
        return {
            "type": "decarboxylation",
            "evidence": f"Decarboxylative transformation indicated by context: {names or process}",
            "confidence": "high",
        }

    # 9. Cracking / retro-Diels-Alder
    if "cracking" in text_context or "pyrolysis" in text_context or "retro-diels-alder" in text_context:
        return {
            "type": "cracking/retro-Diels-Alder",
            "evidence": f"Thermal cleavage/cracking indicated by context: {names or process}",
            "confidence": "high",
        }
    if dc < 0 and do == 0 and dh <= 0:
        return {
            "type": "cracking/retro-Diels-Alder",
            "evidence": f"Carbon-carbon bond cleavage/cracking (dC={dc})",
            "confidence": "medium",
        }

    # 10. Rearrangement / Isomerization
    if dc == 0 and do == 0 and dh == 0 and dn == 0 and dcl == 0:
        return {
            "type": "rearrangement/isomerisation",
            "evidence": "Isomerization/rearrangement with identical molecular formula",
            "confidence": "high",
        }
    if "rearrangement" in text_context or "isomerization" in text_context or "beckmann" in text_context:
        return {
            "type": "rearrangement/isomerisation",
            "evidence": f"Rearrangement indicated by context: {names or process}",
            "confidence": "high",
        }

    # 11. Alkylation / Transalkylation
    if dc > 0 and do == 0 and dcl == 0:
        return {
            "type": "alkylation/transalkylation",
            "evidence": f"Addition of alkyl group to hydrocarbon/ring (+{dc} C)",
            "confidence": "high",
        }

    # 12. Hydrogenation / Reduction
    # Gain of H2 (dh > 0) with no extra C, or loss of O (reduction), or ester reduction to alcohol (hydrogenolysis)
    if r_fg.get("ester", 0) > 0 and p_fg.get("alcohol", 0) > r_fg.get("alcohol", 0) and dc <= 0:
        return {
            "type": "hydrogenation/reduction",
            "evidence": f"Ester hydrogenolysis to alcohol (ester -> alcohol, dC={dc}, dO={do})",
            "confidence": "high",
        }
    if (has_h2 or "hydrogenation" in text_context or "reduction" in text_context) and (dh > 0 or do < 0):
        return {
            "type": "hydrogenation/reduction",
            "evidence": f"Reduction/hydrogenation (+H or -O: dH={dh}, dO={do})",
            "confidence": "high",
        }
    if dc == 0 and do == 0 and dh > 0:
        return {
            "type": "hydrogenation/reduction",
            "evidence": f"Hydrogenation of unsaturated bond (+{dh} H)",
            "confidence": "high",
        }
    if dc == 0 and do < 0:
        return {
            "type": "hydrogenation/reduction",
            "evidence": f"Oxygen removal / reduction (dO={do})",
            "confidence": "high",
        }

    # 13. Dehydrogenation (only when O2 is not reactant and not an oxidation)
    if dc == 0 and do == 0 and dh < 0 and not has_o2 and "oxidation" not in text_context:
        return {
            "type": "dehydrogenation",
            "evidence": f"Dehydrogenation with release of H2 (-{-dh} H)",
            "confidence": "high",
        }
    if "dehydrogenation" in text_context and not has_o2:
        return {
            "type": "dehydrogenation",
            "evidence": f"Dehydrogenation indicated by context: {names or process}",
            "confidence": "high",
        }

    # 14. Oxidation (partial vs with C-C cleavage)
    if do > 0 or has_o2 or "oxidation" in text_context:
        if dc < 0:
            return {
                "type": "oxidation (with C-C cleavage)",
                "evidence": f"Oxidation with carbon cleavage (+{do} O, {dc} C)",
                "confidence": "high",
            }
        return {
            "type": "oxidation (partial)",
            "evidence": f"Partial oxidation (+{do} O, {dh} H)",
            "confidence": "high",
        }

    # Fallback to general classes if process contains hints
    for k in [
        "hydrogenation", "dehydrogenation", "oxidation", "epoxidation", "hydration",
        "hydrolysis", "dehydration", "esterification", "chlorination", "carbonylation",
        "alkylation", "cracking", "isomerization",
    ]:
        if k in text_context:
            mapped_type = {
                "hydrogenation": "hydrogenation/reduction",
                "dehydrogenation": "dehydrogenation",
                "oxidation": "oxidation (partial)",
                "epoxidation": "epoxidation",
                "hydration": "hydration",
                "hydrolysis": "hydrolysis",
                "dehydration": "dehydration/condensation",
                "esterification": "esterification/transesterification",
                "chlorination": "chlorination",
                "carbonylation": "carbonylation",
                "alkylation": "alkylation/transalkylation",
                "cracking": "cracking/retro-Diels-Alder",
                "isomerization": "rearrangement/isomerisation",
            }.get(k, k)
            return {
                "type": mapped_type,
                "evidence": f"Keyword '{k}' detected in process/names text",
                "confidence": "medium",
            }

    return {
        "type": "other",
        "evidence": f"Unmatched transformation (dC={dc}, dH={dh}, dO={do}, dCl={dcl})",
        "confidence": "low",
    }
