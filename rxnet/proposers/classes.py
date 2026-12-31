"""One list of reaction classes, used in three places:

1. labelling the DORAnet rules (so only the relevant groups are shown to the LLM),
2. labelling every proposal (LLM and AiZynthFinder),
3. the diversity term of the depth-1 score.

The classes follow the verifier's reaction types (rxnet/verifier/reaction_types.py), merged into groups that a
process chemist would recognise. Rule names are mapped by keyword (first match wins, order
matters); typer types are mapped by a fixed table.
"""
from __future__ import annotations

from typing import Optional

CLASSES = [
    "C1 / syngas / carbonylation",
    "hydroformylation",
    "hydrogenation / reduction",
    "dehydrogenation",
    "partial oxidation / epoxidation",
    "oxidative cleavage",
    "ammoxidation / nitrogen chemistry",
    "hydration / addition to C=C",
    "dehydration / condensation / elimination",
    "esterification / acylation / amidation",
    "hydrolysis",
    "halogenation / substitution",
    "C-C coupling / alkylation",
    "cracking / isomerisation / rearrangement",
    "decarboxylation / ketonization",
    "ether / acetal chemistry",
    "sulfur chemistry",
    "fermentation / biochemical",
    "electrochemical",
    "other",
]

# (keyword, class) in priority order; matched case-insensitively against the DORAnet rule name.
_RULE_KEYWORDS = [
    # names that contain a misleading substring of a later keyword come first
    ("dehydration", "dehydration / condensation / elimination"),
    ("dehydrohalogenation", "dehydration / condensation / elimination"),
    ("cycloaddition", "C-C coupling / alkylation"),
    ("acetylide", "C-C coupling / alkylation"),
    ("wurtz", "C-C coupling / alkylation"),
    ("suzuki", "C-C coupling / alkylation"),
    ("acetoxylation", "partial oxidation / epoxidation"),
    ("transimination", "ammoxidation / nitrogen chemistry"),
    ("diazo", "esterification / acylation / amidation"),
    ("nitroso", "ammoxidation / nitrogen chemistry"),
    ("hydrolysis of nitriles", "ammoxidation / nitrogen chemistry"),
    ("partial hydrolysis of nitriles", "ammoxidation / nitrogen chemistry"),
    ("hydrolysis", "hydrolysis"),
    ("decarboxylation", "decarboxylation / ketonization"),
    ("decarbonylation", "decarboxylation / ketonization"),
    ("hydroformylation", "hydroformylation"),
    ("syngas", "C1 / syngas / carbonylation"),
    ("carbonylation", "C1 / syngas / carbonylation"),
    ("hydrocarboxylation", "C1 / syngas / carbonylation"),
    ("cativa", "C1 / syngas / carbonylation"),
    ("reppe", "C1 / syngas / carbonylation"),
    ("tennessee", "C1 / syngas / carbonylation"),
    ("phosgene", "C1 / syngas / carbonylation"),
    ("carboxylation", "C1 / syngas / carbonylation"),
    ("ammoxidation", "ammoxidation / nitrogen chemistry"),
    ("andrussow", "ammoxidation / nitrogen chemistry"),
    ("sulf", "sulfur chemistry"),
    ("thio", "sulfur chemistry"),
    ("thiol", "sulfur chemistry"),
    ("reed reaction", "sulfur chemistry"),
    ("oxidative cleavage", "oxidative cleavage"),
    ("glycol cleavage", "oxidative cleavage"),
    ("ring-opening", "oxidative cleavage"),
    ("dehydrogenation", "dehydrogenation"),
    ("hydrogenolysis", "hydrogenation / reduction"),
    ("hydrodeoxygenation", "hydrogenation / reduction"),
    ("hydrogenation", "hydrogenation / reduction"),
    ("reduction", "hydrogenation / reduction"),
    ("wolff", "hydrogenation / reduction"),
    ("ketonization", "decarboxylation / ketonization"),
    ("decarboxylation", "decarboxylation / ketonization"),
    ("decarbonylation", "decarboxylation / ketonization"),
    ("epoxidation", "partial oxidation / epoxidation"),
    ("hock", "partial oxidation / epoxidation"),
    ("baeyer", "partial oxidation / epoxidation"),
    ("oxychlorination", "halogenation / substitution"),
    ("oxidation", "partial oxidation / epoxidation"),
    ("oxidative", "partial oxidation / epoxidation"),
    ("nitr", "ammoxidation / nitrogen chemistry"),
    ("amin", "ammoxidation / nitrogen chemistry"),
    ("amide", "esterification / acylation / amidation"),
    ("imine", "ammoxidation / nitrogen chemistry"),
    ("oxime", "ammoxidation / nitrogen chemistry"),
    ("beckmann", "ammoxidation / nitrogen chemistry"),
    ("hofmann", "ammoxidation / nitrogen chemistry"),
    ("azide", "ammoxidation / nitrogen chemistry"),
    ("isocyanate", "ammoxidation / nitrogen chemistry"),
    ("curtius", "ammoxidation / nitrogen chemistry"),
    ("bucherer", "ammoxidation / nitrogen chemistry"),
    ("cyan", "ammoxidation / nitrogen chemistry"),
    ("strecker", "ammoxidation / nitrogen chemistry"),
    ("semmler", "ammoxidation / nitrogen chemistry"),
    ("henry", "ammoxidation / nitrogen chemistry"),
    ("hemiaminal", "ammoxidation / nitrogen chemistry"),
    ("transesterification", "esterification / acylation / amidation"),
    ("esterification", "esterification / acylation / amidation"),
    ("anhydride", "esterification / acylation / amidation"),
    ("acylation", "esterification / acylation / amidation"),
    ("hydrolysis", "hydrolysis"),
    ("acetal", "ether / acetal chemistry"),
    ("ether", "ether / acetal chemistry"),
    ("epoxides ring opening", "ether / acetal chemistry"),
    ("oxiranes", "ether / acetal chemistry"),
    ("hydration", "hydration / addition to C=C"),
    ("addition", "hydration / addition to C=C"),
    ("halohydrin", "hydration / addition to C=C"),
    ("michael", "hydration / addition to C=C"),
    ("diol formation", "hydration / addition to C=C"),
    ("dehydration", "dehydration / condensation / elimination"),
    ("condensation", "dehydration / condensation / elimination"),
    ("elimination", "dehydration / condensation / elimination"),
    ("dehydrohalogenation", "dehydration / condensation / elimination"),
    ("annulation", "C-C coupling / alkylation"),
    ("halogenation", "halogenation / substitution"),
    ("halide", "halogenation / substitution"),
    ("haloalkane", "halogenation / substitution"),
    ("williamson", "ether / acetal chemistry"),
    ("friedel", "C-C coupling / alkylation"),
    ("alkylation", "C-C coupling / alkylation"),
    ("coupling", "C-C coupling / alkylation"),
    ("heck", "C-C coupling / alkylation"),
    ("suzuki", "C-C coupling / alkylation"),
    ("sonogashira", "C-C coupling / alkylation"),
    ("wurtz", "C-C coupling / alkylation"),
    ("grignard", "C-C coupling / alkylation"),
    ("wittig", "C-C coupling / alkylation"),
    ("mcmurry", "C-C coupling / alkylation"),
    ("metathesis", "C-C coupling / alkylation"),
    ("diels-alder", "C-C coupling / alkylation"),
    ("cycloaddition", "C-C coupling / alkylation"),
    ("tsuji", "C-C coupling / alkylation"),
    ("simmons", "C-C coupling / alkylation"),
    ("dichlorocarbene", "C-C coupling / alkylation"),
    ("acetylide", "C-C coupling / alkylation"),
    ("alkynes to", "C-C coupling / alkylation"),
    ("quinones addition", "C-C coupling / alkylation"),
    ("hydroxyalkylation", "C-C coupling / alkylation"),
    ("cracking", "cracking / isomerisation / rearrangement"),
    ("reforming", "cracking / isomerisation / rearrangement"),
    ("isomerization", "cracking / isomerisation / rearrangement"),
    ("rearrangement", "cracking / isomerisation / rearrangement"),
    ("tautomerization", "cracking / isomerisation / rearrangement"),
    ("fragmentation", "cracking / isomerisation / rearrangement"),
    ("hemiacetal", "ether / acetal chemistry"),
    ("enol ethers", "ether / acetal chemistry"),
    ("substitution", "halogenation / substitution"),
    ("sandmeyer", "halogenation / substitution"),
]

# verifier reaction type -> class
_TYPER_MAP = {
    "carbonylation": "C1 / syngas / carbonylation",
    "hydroformylation": "hydroformylation",
    "hydrogenation/reduction": "hydrogenation / reduction",
    "transfer hydrogenation": "hydrogenation / reduction",
    "dehydrogenation": "dehydrogenation",
    "oxidation (partial)": "partial oxidation / epoxidation",
    "epoxidation": "partial oxidation / epoxidation",
    "nitric-acid oxidation": "partial oxidation / epoxidation",
    "oxidation (with C-C cleavage)": "oxidative cleavage",
    "ammoxidation": "ammoxidation / nitrogen chemistry",
    "diazotization/hydrolysis": "ammoxidation / nitrogen chemistry",
    "hydration": "hydration / addition to C=C",
    "hydrochlorination/addition of Cl2": "hydration / addition to C=C",
    "dehydration/condensation": "dehydration / condensation / elimination",
    "esterification/transesterification": "esterification / acylation / amidation",
    "hydrolysis": "hydrolysis",
    "chlorination": "halogenation / substitution",
    "substitution/halide hydrolysis": "halogenation / substitution",
    "alkylation/transalkylation": "C-C coupling / alkylation",
    "cracking/retro-Diels-Alder": "cracking / isomerisation / rearrangement",
    "rearrangement/isomerisation": "cracking / isomerisation / rearrangement",
    "decarboxylation": "decarboxylation / ketonization",
    "fermentation/biochemical": "fermentation / biochemical",
    "electrochemical": "electrochemical",
    "other": "other",
}

# process-name keywords that override an 'other' typer result
_PROCESS_KEYWORDS = [k for k in _RULE_KEYWORDS] + [
    ("ferment", "fermentation / biochemical"),
    ("enzym", "fermentation / biochemical"),
    ("biocatal", "fermentation / biochemical"),
    ("electro", "electrochemical"),
]


def rule_class(rule_name: str) -> str:
    """Class of a DORAnet rule, from its name."""
    n = (rule_name or "").lower()
    for kw, cls in _RULE_KEYWORDS:
        if kw in n:
            return cls
    return "other"


def typer_class(typer_type: str) -> str:
    return _TYPER_MAP.get(typer_type or "other", "other")


def step_class(reactants: list[str], product: str, process: Optional[str] = None) -> str:
    """Class of one proposed step: reaction type first, the process name only if the typer says 'other'."""
    try:
        from rxnet.verifier.reaction_types import classify
        t = classify(list(reactants), product, process=process).get("type", "other")
    except Exception:
        t = "other"
    cls = typer_class(t)
    if cls == "other" and process:
        p = process.lower()
        for kw, c in _PROCESS_KEYWORDS:
            if kw in p:
                return c
    return cls
