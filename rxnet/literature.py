"""Deterministic Literature Source Stamp for Chemical Reactions.

Queries public APIs (PubChem PUG-REST, Europe PMC, Crossref) to evaluate literature
provenance of chemical reactions without LLMs or invented references.
Enforces strict on-disk caching, rate limiting (<= 3 req/s), exponential backoff,
and DOI verification via Crossref.
"""

from __future__ import annotations

import datetime
import hashlib
import json
import os
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Dict, List, Optional

# Base user-agent naming the project
USER_AGENT = "rxnet/1.0"

# Cache directory configuration
DEFAULT_CACHE_DIR = os.path.abspath(
    os.environ.get("SOURCE_STAMP_CACHE_DIR", os.path.join(os.getcwd(), "cache", "source_stamp"))
)

# Common trivial reagents to skip as primary search terms
TRIVIAL_SMILES = {
    "O",          # water
    "[H][H]",     # hydrogen
    "O=O",        # oxygen
    "O=C=O",      # carbon dioxide
    "Cl", "[Cl-]",# HCl / chloride
    "[N-]#[N+]", "N#N", # nitrogen
    "[Na+].[OH-]", "[OH-]", # NaOH / hydroxide
    "[NH4+]",     # ammonium
    "OS(=O)(=O)O", # sulfuric acid
}

TRIVIAL_NAMES = {
    "water", "h2o", "hydrogen", "h2", "oxygen", "o2", "carbon dioxide", "co2",
    "nitrogen", "n2", "hydrochloric acid", "hydrogen chloride", "hcl",
    "sodium hydroxide", "naoh", "ammonia", "nh3", "sulfuric acid", "h2so4",
    "air", "ozone", "o3",
}

# Known transformation keywords mapped to patterns
TRANSFORMATION_KEYWORDS: dict[str, list[str]] = {
    "hydration": ["hydration", "hydrate", "hydrated", "hydrating", "hydrolysis", "hydrolyze", "hydrolyzed"],
    "hydrolysis": ["hydrolysis", "hydrolyze", "hydrolyzed", "hydrolyzing", "hydrolytic", "hydration", "hydrate"],
    "carbonylation": ["carbonylation", "carbonylating", "carbonylated", "hydroformylation", "hydrocarboxylation"],
    "oxidation": ["oxidation", "oxidize", "oxidized", "oxidizing", "epoxidation", "ammoxidation"],
    "hydrogenation": ["hydrogenation", "hydrogenate", "hydrogenated", "hydrogenating", "reduction", "reduce", "reduced", "hydrodeoxygenation"],
    "reduction": ["reduction", "reduce", "reduced", "reducing", "hydrogenation", "hydrogenate"],
    "dehydrogenation": ["dehydrogenation", "dehydrogenate", "dehydrogenated", "dehydrogenating"],
    "esterification": ["esterification", "esterify", "esterified", "transesterification", "acetylation", "acylation"],
    "acetylation": ["acetylation", "acetylate", "acetylated", "esterification", "acylation"],
    "alkylation": ["alkylation", "alkylate", "alkylated", "hydroxyalkylation", "methylation"],
    "chlorination": ["chlorination", "chlorinate", "chlorinated", "oxychlorination", "halogenation", "hydrochlorination"],
    "carboxylation": ["carboxylation", "carboxylate", "carboxylated"],
    "condensation": ["condensation", "condensing", "aldol condensation", "cross-aldol"],
    "dehydration": ["dehydration", "dehydrating", "dehydrated", "cyclodehydration"],
    "isomerization": ["isomerization", "isomerize", "rearrangement", "Beckmann rearrangement"],
    "rearrangement": ["rearrangement", "rearrange", "isomerization", "Beckmann rearrangement"],
    "amination": ["amination", "aminate", "reductive amination", "ammonolysis"],
    "cracking": ["cracking", "pyrolysis", "steam cracking", "depolymerization"],
    "fermentation": ["fermentation", "fermentative", "biocatalytic", "enzymatic"],
    "epoxidation": ["epoxidation", "epoxidize", "oxidation"],
    "ozonolysis": ["ozonolysis"],
    "ketonization": ["ketonization", "decarboxylation"],
}

# Transformation class to compatible root words for consistency check
TRANS_CLASS_VERBS: dict[str, list[str]] = {
    "hydrogenation": ["hydrogenat", "reduc"],
    "reduction": ["hydrogenat", "reduc"],
    "dehydrogenation": ["dehydrogenat"],
    "oxidation": ["oxid", "epoxid"],
    "epoxidation": ["oxid", "epoxid"],
    "hydration": ["hydrat", "hydroly"],
    "hydrolysis": ["hydrat", "hydroly"],
    "dehydration": ["dehydrat", "condens"],
    "condensation": ["condens", "dehydrat"],
    "carbonylation": ["carbonylat", "hydroformylat", "hydrocarboxylat"],
    "chlorination": ["chlorinat"],
    "alkylation": ["alkylat", "methylat"],
    "cracking": ["crack", "pyroly", "depolymeriz"],
    "isomerization": ["isomeriz", "rearrang", "beckmann"],
    "rearrangement": ["isomeriz", "rearrang", "beckmann"],
}

FORWARD_ACTION_VERBS = [
    r"converted", r"convert", r"converting", r"conversion",
    r"oxidized", r"oxidise", r"oxidised", r"oxidizing", r"oxidation",
    r"hydrogenated", r"hydrogenating", r"hydrogenation",
    r"reduced", r"reducing", r"reduction",
    r"hydrolysed", r"hydrolyzed", r"hydrolyzing", r"hydrolysis",
    r"hydrated", r"hydrating", r"hydration",
    r"dehydrogenated", r"dehydrogenating", r"dehydrogenation",
    r"carbonylated", r"carbonylating", r"carbonylation",
    r"hydrocarboxylated", r"hydrocarboxylating", r"hydrocarboxylation",
    r"alkylated", r"alkylating", r"alkylation",
    r"chlorinated", r"chlorinating", r"chlorination",
    r"dehydrated", r"dehydrating", r"dehydration",
    r"isomerized", r"isomerizing", r"isomerization",
    r"rearranged", r"rearranging", r"rearrangement",
    r"condensed", r"condensing", r"condensation",
    r"epoxidized", r"epoxidizing", r"epoxidation",
    r"cracked", r"cracking", r"pyrolyzed", r"pyrolyzing", r"pyrolysis",
    r"reaction", r"reactions", r"transformation", r"transformations",
    r"transfer", r"coupling",
]
FORWARD_VERBS_REGEX = "|".join(FORWARD_ACTION_VERBS)

SYNTHESIS_VERBS = [
    r"produced", r"producing", r"production",
    r"prepared", r"preparing", r"preparation",
    r"obtained", r"obtaining",
    r"synthesized", r"synthesised", r"synthesizing", r"synthesis",
    r"formed", r"forming", r"formation",
    r"made", r"making",
    r"generated", r"generating", r"generation",
]
SYNTH_VERBS_REGEX = "|".join(SYNTHESIS_VERBS)

# Generic compound classes for TYPE match
COMPOUND_CLASSES = [
    "alcohol", "alcohols", "diol", "diols", "glycol", "glycols", "polyol", "polyols",
    "carboxylic acid", "carboxylic acids", "acid", "acids",
    "ester", "esters", "lactone", "lactones",
    "ether", "ethers", "epoxide", "epoxides", "oxirane",
    "aldehyde", "aldehydes",
    "ketone", "ketones",
    "amine", "amines", "amide", "amides", "lactam", "lactams",
    "alkene", "alkenes", "olefin", "olefins",
    "alkyne", "alkynes",
    "phenol", "phenols", "aromatic", "arene",
    "nitrile", "nitriles",
    "anhydride", "anhydrides",
    "halide", "halides", "chloride", "chlorides",
]


class RateLimiter:
    """Thread-safe rate limiter enforcing <= 3 requests/sec per service host."""

    def __init__(self, min_interval_seconds: float = 0.35) -> None:
        self.min_interval = min_interval_seconds
        self.last_call: dict[str, float] = {}
        self.lock = threading.Lock()

    def wait(self, service: str) -> None:
        with self.lock:
            now = time.time()
            last = self.last_call.get(service, 0.0)
            elapsed = now - last
            if elapsed < self.min_interval:
                time.sleep(self.min_interval - elapsed)
            self.last_call[service] = time.time()


class Telemetry:
    """Run log and metrics tracker."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.reset()

    def reset(self) -> None:
        with self.lock:
            self.api_calls = {"pubchem": 0, "europepmc": 0, "crossref": 0}
            self.cache_hits = 0

    def record_call(self, service: str) -> None:
        with self.lock:
            if service in self.api_calls:
                self.api_calls[service] += 1
            else:
                self.api_calls[service] = 1

    def record_cache_hit(self) -> None:
        with self.lock:
            self.cache_hits += 1

    def get_stats(self) -> dict[str, Any]:
        with self.lock:
            return {
                "api_calls": dict(self.api_calls),
                "cache_hits": self.cache_hits,
            }


_RATE_LIMITER = RateLimiter(min_interval_seconds=0.35)
_TELEMETRY = Telemetry()


def get_stats() -> dict[str, Any]:
    """Return current API call counts and cache hits."""
    return _TELEMETRY.get_stats()


def reset_stats() -> None:
    """Reset telemetry counters."""
    _TELEMETRY.reset()


def _ensure_cache_dir(cache_dir: str = DEFAULT_CACHE_DIR) -> str:
    os.makedirs(cache_dir, exist_ok=True)
    return cache_dir


def _cache_key(url: str) -> str:
    return hashlib.sha256(url.encode("utf-8")).hexdigest()


def http_get_json(
    url: str,
    service: str,
    cache_dir: str = DEFAULT_CACHE_DIR,
    max_retries: int = 3,
    timeout: float = 15.0,
) -> tuple[int, Any]:
    """Execute cached HTTP GET with rate limiting and exponential backoff.

    Returns (status_code, parsed_json_or_text).
    """
    _ensure_cache_dir(cache_dir)
    key = _cache_key(url)
    cache_path = os.path.join(cache_dir, f"{key}.json")

    # Check cache
    if os.path.exists(cache_path):
        try:
            with open(cache_path, "r", encoding="utf-8") as f:
                cached = json.load(f)
                _TELEMETRY.record_cache_hit()
                return cached["status_code"], cached.get("data")
        except Exception:
            pass  # corrupt cache, re-fetch

    # Live request with rate limit and backoff
    retries = 0
    backoff = 1.0

    while True:
        _RATE_LIMITER.wait(service)
        _TELEMETRY.record_call(service)

        req = urllib.request.Request(
            url,
            headers={
                "User-Agent": USER_AGENT,
                "Accept": "application/json, text/plain, */*",
            },
        )

        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                status_code = resp.status
                body_bytes = resp.read()
                try:
                    data = json.loads(body_bytes.decode("utf-8"))
                except Exception:
                    data = body_bytes.decode("utf-8", errors="replace")

                # Cache successful response
                try:
                    with open(cache_path, "w", encoding="utf-8") as f:
                        json.dump(
                            {
                                "url": url,
                                "status_code": status_code,
                                "data": data,
                                "cached_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                            },
                            f,
                        )
                except Exception:
                    pass

                return status_code, data

        except urllib.error.HTTPError as e:
            status_code = e.code
            if status_code in (429, 500, 502, 503, 504) and retries < max_retries:
                retries += 1
                time.sleep(backoff)
                backoff *= 2.0
                continue

            # Cache 404 so we don't spam Crossref or PubChem for unresolvable IDs
            if status_code == 404:
                try:
                    with open(cache_path, "w", encoding="utf-8") as f:
                        json.dump(
                            {
                                "url": url,
                                "status_code": 404,
                                "data": None,
                                "cached_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                            },
                            f,
                        )
                except Exception:
                    pass

            return status_code, None

        except (urllib.error.URLError, TimeoutError) as e:
            if retries < max_retries:
                retries += 1
                time.sleep(backoff)
                backoff *= 2.0
                continue
            return 599, str(e)


def is_trivial_reagent(smiles: str = "", name: str = "") -> bool:
    """Check if molecule is a trivial reagent (water, hydrogen, O2, HCl, etc.)."""
    s = smiles.strip()
    if s in TRIVIAL_SMILES:
        return True
    n = name.strip().lower()
    if n in TRIVIAL_NAMES:
        return True
    return False


def is_smiles_string(text: str) -> bool:
    """Strictly identify raw SMILES strings to prevent querying literature with SMILES."""
    if not text or len(text) < 2:
        return False
    t = text.strip()
    # Obvious chemical syntax characters in SMILES
    if any(c in t for c in (">>", "(=", "[", "]", "@@", "##", "==", "#", "%")):
        return True
    # If string consists exclusively of SMILES atom symbols, bonds, parentheses, ring numbers
    if re.search(r"C[0-9]C", t) or re.search(r"^[CcOoNnSsPpFfClBrI1-9=\#\(\)\/\\\-\+]+$", t):
        if not re.search(r"[a-z]{3,}", t) and not any(
            kw in t.lower() for kw in ("acid", "ene", "ol", "ane", "ide", "ate", "one", "ine", "al")
        ):
            return True
    return False


def _clean_chemical_name(name: str) -> bool:
    """Filter out CAS, catalog numbers, raw SMILES, and excessively long codes."""
    if not name or len(name) < 2 or len(name) > 60:
        return False
    if is_smiles_string(name):
        return False
    # CAS number regex
    if re.match(r"^\d{2,7}-\d{2}-\d$", name):
        return False
    # Registry / catalog codes
    if re.match(r"^(NSC|CHEMBL|UNII|EINECS|EC |DTXSID|BRN|CID|MLS|NCGC|ST|SR-|CHEBI|RefChem)\b", name, re.IGNORECASE):
        return False
    # Molecular formula e.g. C2H6O, C10H14N2
    if re.match(r"^[A-Z0-9]{2,12}$", name):
        return False
    # Avoid names with too many brackets/slashes
    if name.count("(") + name.count("[") > 4:
        return False
    return True


def get_pubchem_names(smiles: str, provided_name: Optional[str] = None) -> dict[str, Any]:
    """Query PubChem PUG-REST for preferred name + top synonyms.

    Falls back to property/IUPACName,Title if synonyms are missing or invalid.
    Strictly excludes SMILES strings from names.
    """
    clean_smiles = smiles.strip()
    synonyms: list[str] = []

    if provided_name and _clean_chemical_name(provided_name):
        synonyms.append(provided_name.strip())

    if is_trivial_reagent(smiles=clean_smiles, name=provided_name or ""):
        return {
            "is_trivial": True,
            "preferred_name": provided_name or clean_smiles,
            "synonyms": synonyms or [provided_name or clean_smiles],
        }

    seen_lower: set[str] = {s.lower() for s in synonyms}

    if clean_smiles:
        enc = urllib.parse.quote(clean_smiles, safe="")
        # 1. Try synonyms endpoint
        url_syn = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/smiles/{enc}/synonyms/JSON"
        status, data = http_get_json(url_syn, service="pubchem")

        if status == 200 and isinstance(data, dict):
            info_list = data.get("InformationList", {}).get("Information", [])
            if info_list:
                raw_syns = info_list[0].get("Synonym", [])
                for raw in raw_syns:
                    r_clean = raw.strip()
                    if _clean_chemical_name(r_clean) and r_clean.lower() not in seen_lower:
                        synonyms.append(r_clean)
                        seen_lower.add(r_clean.lower())
                    if len(synonyms) >= 12:
                        break

        # 2. If no valid chemical name found, fallback to property/IUPACName,Title endpoint
        if not synonyms:
            url_prop = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/smiles/{enc}/property/IUPACName,Title/JSON"
            p_status, p_data = http_get_json(url_prop, service="pubchem")
            if p_status == 200 and isinstance(p_data, dict):
                props_list = p_data.get("PropertyTable", {}).get("Properties", [])
                if props_list:
                    p_info = props_list[0]
                    cand_title = p_info.get("Title")
                    cand_iupac = p_info.get("IUPACName")
                    for cand in (cand_title, cand_iupac):
                        if cand and _clean_chemical_name(cand) and cand.lower() not in seen_lower:
                            synonyms.append(cand.strip())
                            seen_lower.add(cand.strip().lower())

    # Filter out any lingering SMILES strings
    valid_synonyms = [s for s in synonyms if not is_smiles_string(s)]
    pref = valid_synonyms[0] if valid_synonyms else None

    return {
        "is_trivial": False,
        "preferred_name": pref,
        "synonyms": valid_synonyms,
    }


def _get_atom_counts(smiles: str) -> dict[str, int]:
    """Calculate explicit atom counts for SMILES using RDKit."""
    if not smiles:
        return {}
    try:
        from rdkit import Chem
        mol = Chem.MolFromSmiles(smiles)
        if not mol:
            return {}
        mol = Chem.AddHs(mol)
        counts: dict[str, int] = {}
        for atom in mol.GetAtoms():
            sym = atom.GetSymbol()
            counts[sym] = counts.get(sym, 0) + 1
        return counts
    except Exception:
        return {}


def derive_reaction_class(r_smiles: str, p_smiles: str, process: str = "") -> str:
    """Derive expected reaction class from atom count changes or process name."""
    proc = process.lower() if process else ""
    for k in [
        "hydration", "hydrolysis", "carbonylation", "oxidation", "hydrogenation",
        "dehydrogenation", "esterification", "alkylation", "chlorination",
        "condensation", "dehydration", "isomerization", "rearrangement",
        "cracking", "epoxidation",
    ]:
        if k in proc:
            return k

    p_c = _get_atom_counts(p_smiles)
    r_c = _get_atom_counts(r_smiles)
    if not p_c or not r_c:
        return "unknown"

    dh = p_c.get("H", 0) - r_c.get("H", 0)
    do = p_c.get("O", 0) - r_c.get("O", 0)
    dc = p_c.get("C", 0) - r_c.get("C", 0)
    dcl = p_c.get("Cl", 0) - r_c.get("Cl", 0)

    # 1. Gain of H2O: +H2O = hydration / hydrolysis
    if dc == 0 and do == 1 and dh == 2:
        return "hydration"
    # 2. Loss of H2O: -H2O = dehydration / condensation
    if dc == 0 and do == -1 and dh == -2:
        return "dehydration"
    # 3. +CO = carbonylation
    if dc == 1 and do == 1:
        return "carbonylation"
    # 4. +Cl with HCl = chlorination
    if dcl > 0:
        return "chlorination"
    # 5. Isomerization / rearrangement
    if dc == 0 and do == 0 and dh == 0:
        return "isomerization"
    # 6. Gain of H2 = reduction / hydrogenation
    if dc == 0 and do <= 0 and dh > 0:
        return "hydrogenation"
    # 7. Loss of H2 = dehydrogenation
    if dc == 0 and do == 0 and dh < 0:
        return "dehydrogenation"
    # 8. Gain of O = oxidation
    if do > 0:
        return "oxidation"
    # 9. Loss of O = reduction
    if do < 0:
        return "reduction"
    # 10. Gain of C = alkylation
    if dc > 0:
        return "alkylation"
    # 11. Loss of C = cracking
    if dc < 0:
        return "cracking"

    return "unknown"


def detect_transformation_keywords(
    process: str = "",
    product_name: str = "",
    reactant_names: list[str] | None = None,
    product_smiles: str = "",
    reactant_smiles: list[str] | None = None,
) -> list[str]:
    """Detect plausible transformation keywords for reaction."""
    keywords: list[str] = []
    text_to_check = f"{process} {' '.join(reactant_names or [])} {product_name}".lower()

    # 1. Match from explicit process/names
    for group, terms in TRANSFORMATION_KEYWORDS.items():
        if any(term in text_to_check for term in terms):
            for t in terms:
                if t not in keywords:
                    keywords.append(t)

    # 2. Heuristics from SMILES / reactants
    r_smiles = set(reactant_smiles or [])
    if "O" in r_smiles or "water" in text_to_check:
        for t in ["hydration", "hydrate", "hydrolysis", "hydrolyze"]:
            if t not in keywords:
                keywords.append(t)
    if "[C-]#[O+]" in r_smiles or "carbon monoxide" in text_to_check:
        for t in ["carbonylation", "carbonylating", "hydroformylation", "hydrocarboxylation"]:
            if t not in keywords:
                keywords.append(t)
    if "[H][H]" in r_smiles or "hydrogen" in text_to_check:
        for t in ["hydrogenation", "hydrogenate", "reduction", "reduce"]:
            if t not in keywords:
                keywords.append(t)
    if "O=O" in r_smiles or "oxygen" in text_to_check or "ozone" in text_to_check:
        for t in ["oxidation", "oxidize", "epoxidation"]:
            if t not in keywords:
                keywords.append(t)

    return keywords


def _clean_html_tags(text: str) -> str:
    """Remove HTML formatting tags without stripping math inequalities like <4 nm."""
    clean = re.sub(
        r"<\/?(?:sub|sup|i|b|em|strong|p|span|div|a|title|br|h\d)[^>]*>",
        "",
        text,
        flags=re.IGNORECASE,
    )
    clean = clean.replace("&lt;", "<").replace("&gt;", ">").replace("&amp;", "&").replace("&quot;", '"')
    clean = re.sub(r"\s+", " ", clean).strip()
    return clean


def _extract_sentences(text: str) -> list[str]:
    """Split text into sentences cleanly."""
    clean = _clean_html_tags(text)
    if not clean:
        return []
    raw_sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", clean)
    sentences = [s.strip() for s in raw_sentences if len(s.strip()) > 5]
    return sentences or [clean]


def _match_term(term: str, text: str) -> bool:
    """Case-insensitive token/phrase match with boundary sensitivity."""
    t = term.strip().lower()
    if not t or len(t) < 2:
        return False
    # Avoid overly broad short matches like "CO" or "in"
    if len(t) == 2 and t in ("co", "in", "to", "or", "an", "at", "by", "on", "as", "if"):
        return False
    pattern = r"\b" + re.escape(t).replace(r"\ ", r"[\s\-]") + r"\b"
    return bool(re.search(pattern, text, re.IGNORECASE))


def check_sentence_direction(
    sentence: str,
    reactant_syns: list[str],
    product_syns: list[str],
) -> tuple[bool, str, str]:
    """Check if single sentence contains directional transformation R -> P.

    Returns (is_forward_match, pattern_type, matched_substring).
    If a reverse pattern (P -> R) is detected, returns (False, 'REVERSE', matched_substring).
    """
    s = sentence.lower()
    for r in reactant_syns:
        r_clean = r.strip()
        if not r_clean or is_smiles_string(r_clean):
            continue
        r_esc = re.escape(r_clean.lower())

        for p in product_syns:
            p_clean = p.strip()
            if not p_clean or is_smiles_string(p_clean):
                continue
            p_esc = re.escape(p_clean.lower())

            # 1. Reverse check: if P is starting material and R is product, reject as reverse
            # e.g. P converted to R
            p_rev1 = rf"\b{p_esc}\b(?:[^\.\;]{{0,60}})\s+(?:{FORWARD_VERBS_REGEX})\s+(?:to|into|affording|yielding)\s+\b{r_esc}\b"
            m_rev1 = re.search(p_rev1, s)
            if m_rev1:
                return False, "REVERSE", m_rev1.group(0)

            # (verb) of P to R
            p_rev2 = rf"\b(?:{FORWARD_VERBS_REGEX})\s+of\s+\b{p_esc}\b(?:[^\.\;]{{0,60}})\s+(?:to|into)\s+\b{r_esc}\b"
            m_rev2 = re.search(p_rev2, s)
            if m_rev2:
                return False, "REVERSE", m_rev2.group(0)

            # R produced from P
            p_rev3 = rf"\b{r_esc}\b(?:[^\.\;]{{0,60}})\s+(?:{SYNTH_VERBS_REGEX})\s+(?:from|via|by(?:\s+\w+){{0,3}}\s+of)\s+(?:[\w\(\)\-\,\.]+\s+){{0,5}}\b{p_esc}\b"
            m_rev3 = re.search(p_rev3, s)
            if m_rev3:
                return False, "REVERSE", m_rev3.group(0)

            # (production) of R from P
            p_rev4 = rf"\b(?:{SYNTH_VERBS_REGEX})\s+of\s+\b{r_esc}\b(?:[^\.\;]{{0,60}})\s+(?:from|via|by(?:\s+\w+){{0,3}}\s+of)\s+(?:[\w\(\)\-\,\.]+\s+){{0,5}}\b{p_esc}\b"
            m_rev4 = re.search(p_rev4, s)
            if m_rev4:
                return False, "REVERSE", m_rev4.group(0)

            # P-to-R or P -> R
            p_rev5 = rf"\b{p_esc}[\s\-]*(?:to|->|→)[\s\-]*{r_esc}\b"
            m_rev5 = re.search(p_rev5, s)
            if m_rev5:
                return False, "REVERSE", m_rev5.group(0)

            # 2. Forward directional patterns:
            # Pattern 1: R (was|is|were)? (converted|oxidized|...) (to|into|giving|yielding|producing|affording) P
            p1 = rf"\b{r_esc}\b(?:\s+(?:was|is|were|can be|could be|are))?\s+(?:{FORWARD_VERBS_REGEX})\s+(?:to|into|giving|yielding|producing|affording)\s+(?:[\w\(\)\-\,\.]+\s+){{0,3}}\b{p_esc}\b"
            m1 = re.search(p1, s)
            if m1:
                return True, "FWD_ACTION", m1.group(0)

            # Pattern 2: (conversion|oxidation|...) of R (to|into) P
            p2 = rf"\b(?:{FORWARD_VERBS_REGEX})\s+of\s+\b{r_esc}\b(?:\s+[\w\(\)\-\,\.]+){{0,8}}\s+(?:to|into|giving|yielding|producing|affording)\s+(?:[\w\(\)\-\,\.]+\s+){{0,3}}\b{p_esc}\b"
            m2 = re.search(p2, s)
            if m2:
                return True, "FWD_NOUN", m2.group(0)

            # Pattern 3: P (was|is)? (produced|prepared|synthesized|...) (from|by .* of|via .* of) R
            p3 = rf"\b{p_esc}\b(?:[^\.\;]{{0,60}})\s+(?:{SYNTH_VERBS_REGEX})\s+(?:from|via|by(?:\s+[\w\(\)\-\,\.]+){{0,3}}\s+of)\s+(?:[\w\(\)\-\,\.]+\s+){{0,5}}\b{r_esc}\b"
            m3 = re.search(p3, s)
            if m3:
                return True, "PASSIVE_SYNTH", m3.group(0)

            # Pattern 4: (synthesis|production|preparation) of P (from|via|by) R
            p4 = rf"\b(?:{SYNTH_VERBS_REGEX})\s+of\s+\b{p_esc}\b(?:\s+[\w\(\)\-\,\.]+){{0,6}}\s+(?:from|via|by(?:\s+[\w\(\)\-\,\.]+){{0,3}}\s+of)\s+(?:[\w\(\)\-\,\.]+\s+){{0,5}}\b{r_esc}\b"
            m4 = re.search(p4, s)
            if m4:
                return True, "SYNTH_NOUN", m4.group(0)

            # Pattern 5: R-to-P or R -> P
            p5 = rf"\b{r_esc}[\s\-]*(?:to|->|→)[\s\-]*{p_esc}\b"
            m5 = re.search(p5, s)
            if m5:
                return True, "ARROW", m5.group(0)

    return False, "NONE", ""


def is_verb_compatible(matched_str: str, expected_class: str) -> bool:
    """Verify that the transformation verb in the matched sentence is compatible with the reaction class."""
    if not expected_class or expected_class == "unknown":
        return True
    m_low = matched_str.lower()
    comp_roots = TRANS_CLASS_VERBS.get(expected_class, [])
    if not comp_roots:
        return True

    # Check against conflicting reaction classes
    for other_class, roots in TRANS_CLASS_VERBS.items():
        if other_class in ("hydrogenation", "reduction") and expected_class in ("hydrogenation", "reduction"):
            continue
        if other_class in ("hydration", "hydrolysis") and expected_class in ("hydration", "hydrolysis"):
            continue
        if other_class in ("oxidation", "epoxidation") and expected_class in ("oxidation", "epoxidation"):
            continue
        if other_class in ("isomerization", "rearrangement") and expected_class in ("isomerization", "rearrangement"):
            continue
        if other_class != expected_class:
            for r in roots:
                if r in m_low:
                    # Conflicting verb root found in matched pattern
                    if not any(c_r in m_low for c_r in comp_roots):
                        return False

    return True


def score_evidence_snippet(
    sentence: str,
    prod_syns: list[str],
    react_syns: list[str],
    keywords: list[str],
    classes: list[str],
) -> tuple[int, bool, bool, bool, bool]:
    """Score a sentence for relevance to reaction."""
    has_prod = any(_match_term(s, sentence) for s in prod_syns)
    has_react = any(_match_term(s, sentence) for s in react_syns)
    has_kw = any(_match_term(k, sentence) for k in keywords)
    has_cls = any(_match_term(c, sentence) for c in classes)

    score = 0
    if has_prod and has_react and has_kw:
        score += 25
    elif has_prod and has_react:
        score += 15
    elif (has_prod or has_react) and has_kw:
        score += 8
    elif has_prod or has_react:
        score += 4

    if has_kw:
        score += 3
    if has_cls:
        score += 1

    return score, has_prod, has_react, has_kw, has_cls


def evaluate_document(
    title: str,
    abstract: str,
    prod_syns: list[str],
    react_syns: list[str],
    keywords: list[str],
    expected_class: str = "",
) -> tuple[Optional[str], str]:
    """Determine match level (EXACT, SIMILAR, TYPE) and best evidence snippet.

    EXACT: single sentence (or title) contains reactant name/synonym AND product name/synonym
    AND a forward transformation pattern in the right direction AND compatible reaction verb.
    SIMILAR: both names in the same abstract with transformation keyword, but no same-sentence directional match.
    TYPE: keyword + one compound (or compound class).
    """
    clean_title = _clean_html_tags(title)
    clean_abstract = _clean_html_tags(abstract)
    full_text = f"{clean_title}. {clean_abstract}"
    sentences = _extract_sentences(full_text)

    # 1. Check for EXACT same-sentence + directional match
    # Fast pre-filtering: limit to top clean synonyms (max 6)
    f_react_syns = [r for r in react_syns[:6] if r and not is_smiles_string(r)]
    f_prod_syns = [p for p in prod_syns[:6] if p and not is_smiles_string(p)]
    f_react_lows = [r.lower() for r in f_react_syns]
    f_prod_lows = [p.lower() for p in f_prod_syns]

    exact_sent: Optional[str] = None
    for s in sentences:
        s_low = s.lower()
        # Fast substring check: sentence MUST contain at least one reactant token and one product token
        if not (any(r in s_low for r in f_react_lows) and any(p in s_low for p in f_prod_lows)):
            continue

        is_fwd, pattern_type, matched_str = check_sentence_direction(s, f_react_syns, f_prod_syns)
        if is_fwd and is_verb_compatible(matched_str, expected_class):
            exact_sent = s
            break

    if exact_sent:
        snippet = re.sub(r"\s+", " ", exact_sent).strip()
        if len(snippet) > 200:
            snippet = snippet[:197].rstrip() + "..."
        return "EXACT", snippet

    # 2. Check for SIMILAR or TYPE
    doc_has_prod = any(_match_term(s, full_text) for s in prod_syns)
    doc_has_react = any(_match_term(s, full_text) for s in react_syns)
    doc_has_kw = any(_match_term(k, full_text) for k in keywords) if keywords else False
    doc_has_cls = any(_match_term(c, full_text) for c in COMPOUND_CLASSES)

    match_level: Optional[str] = None
    if doc_has_prod and doc_has_react and doc_has_kw:
        match_level = "SIMILAR"
    elif (doc_has_prod or doc_has_react) and doc_has_kw:
        match_level = "TYPE"
    elif doc_has_kw and doc_has_cls:
        match_level = "TYPE"

    if not match_level:
        return None, ""

    # Pick best sentence as evidence snippet
    best_sent = sentences[0] if sentences else clean_title
    best_score = -1

    for s in sentences:
        sc, _, _, _, _ = score_evidence_snippet(s, prod_syns, react_syns, keywords, COMPOUND_CLASSES)
        if sc > best_score:
            best_score = sc
            best_sent = s

    best_sent = re.sub(r"\s+", " ", best_sent).strip()
    if len(best_sent) > 200:
        best_sent = best_sent[:197].rstrip() + "..."

    return match_level, best_sent


def verify_doi_on_crossref(doi: str, cache_dir: str = DEFAULT_CACHE_DIR) -> Optional[dict[str, Any]]:
    """Confirm DOI resolves on Crossref and extract registered metadata."""
    clean_doi = doi.strip()
    if clean_doi.startswith("https://doi.org/"):
        clean_doi = clean_doi.replace("https://doi.org/", "").strip()
    elif clean_doi.startswith("http://doi.org/"):
        clean_doi = clean_doi.replace("http://doi.org/", "").strip()

    enc_doi = urllib.parse.quote(clean_doi, safe="")
    url = f"https://api.crossref.org/works/{enc_doi}"

    status, data = http_get_json(url, service="crossref", cache_dir=cache_dir)
    if status != 200 or not isinstance(data, dict):
        return None

    msg = data.get("message", {})
    # Registered title
    titles = msg.get("title", [])
    title = titles[0] if titles else ""
    title = _clean_html_tags(title)

    # Venue / container
    venues = msg.get("container-title", [])
    venue = venues[0] if venues else ""
    venue = _clean_html_tags(venue)

    # Year
    year = None
    for date_key in ("published-print", "published-online", "issued", "created"):
        parts = msg.get(date_key, {}).get("date-parts", [])
        if parts and parts[0] and parts[0][0]:
            try:
                year = int(parts[0][0])
                break
            except Exception:
                pass

    return {
        "doi": clean_doi,
        "title": title or "Untitled",
        "venue": venue or "",
        "year": year,
        "url": f"https://doi.org/{clean_doi}",
    }


def query_europe_pmc(query_str: str, cache_dir: str = DEFAULT_CACHE_DIR, page_size: int = 25) -> list[dict[str, Any]]:
    """Search Europe PMC REST API using field search."""
    enc_q = urllib.parse.quote_plus(query_str)
    url = f"https://www.ebi.ac.uk/europepmc/webservices/rest/search?query={enc_q}&format=json&resultType=core&pageSize={page_size}"

    status, data = http_get_json(url, service="europepmc", cache_dir=cache_dir)
    if status != 200 or not isinstance(data, dict):
        return []

    results = data.get("resultList", {}).get("result", [])
    articles: list[dict[str, Any]] = []

    for r in results:
        doi = r.get("doi")
        if not doi:
            continue
        articles.append(
            {
                "doi": doi.strip(),
                "title": _clean_html_tags(r.get("title") or ""),
                "abstract": _clean_html_tags(r.get("abstractText") or ""),
                "journal": _clean_html_tags(r.get("journalTitle") or r.get("journalInfo", {}).get("journal", {}).get("title") or ""),
                "pubYear": r.get("pubYear"),
            }
        )

    return articles


def query_crossref_search(query_str: str, cache_dir: str = DEFAULT_CACHE_DIR, rows: int = 10) -> list[dict[str, Any]]:
    """Search Crossref bibliographic as secondary source."""
    enc_q = urllib.parse.quote_plus(query_str)
    url = f"https://api.crossref.org/works?query.bibliographic={enc_q}&rows={rows}"

    status, data = http_get_json(url, service="crossref", cache_dir=cache_dir)
    if status != 200 or not isinstance(data, dict):
        return []

    items = data.get("message", {}).get("items", [])
    articles: list[dict[str, Any]] = []

    for it in items:
        doi = it.get("DOI")
        if not doi:
            continue
        titles = it.get("title", [])
        title = _clean_html_tags(titles[0] if titles else "")
        abstract = _clean_html_tags(it.get("abstract") or "")
        venue = (it.get("container-title") or [""])[0]
        articles.append(
            {
                "doi": doi.strip(),
                "title": title,
                "abstract": abstract,
                "journal": _clean_html_tags(venue),
                "pubYear": None,
            }
        )

    return articles


def _clean_input_names(name: str) -> list[str]:
    """Split comma or plus separated reactant names cleanly."""
    if not name:
        return []
    parts = re.split(r"\s+\+\s+|[,;]", name)
    cleaned = [p.strip() for p in parts if p.strip() and not is_trivial_reagent(name=p.strip())]
    return cleaned


def stamp(reaction: dict[str, Any]) -> dict[str, Any]:
    """Stamp a chemical reaction with literature provenance and evidence.

    Input:
        reaction: dict with keys:
            - id (optional)
            - product_smiles / product
            - reactant_smiles / precursors
            - product_name (optional)
            - reactant_names (optional)
            - equation / balanced_equation (optional)
            - process (optional)

    Returns:
        {
            "status": "literature-exact" | "literature-similar" | "type-only" | "none-found",
            "sources": [
                {
                    "doi": str,
                    "title": str,
                    "year": int,
                    "venue": str,
                    "url": str,
                    "match": "EXACT" | "SIMILAR" | "TYPE",
                    "evidence_snippet": str
                }, ...
            ],
            "queries_used": [str, ...],
            "checked_at": str (ISO timestamp)
        }
    """
    checked_at = datetime.datetime.now(datetime.timezone.utc).isoformat()
    queries_used: list[str] = []

    # 1. Parse reaction fields
    p_smiles = reaction.get("product_smiles") or ""
    if not p_smiles and "product" in reaction:
        p_val = str(reaction["product"]).strip()
        if is_smiles_string(p_val):
            p_smiles = p_val

    p_name = reaction.get("product_name") or ""
    if not p_name and "product" in reaction and p_smiles != reaction["product"]:
        cand = str(reaction["product"]).strip()
        if not is_smiles_string(cand):
            p_name = cand

    r_smiles: list[str] = reaction.get("reactant_smiles") or reaction.get("precursors") or []
    if isinstance(r_smiles, str):
        r_smiles = [s.strip() for s in r_smiles.split(".") if s.strip()]

    r_names: list[str] = reaction.get("reactant_names") or []
    if isinstance(r_names, str):
        r_names = _clean_input_names(r_names)

    # Parse reaction (names) if present e.g. "acetic anhydride + propylene glycol -> 1-acetoxy-2-propanol"
    rxn_names_field = reaction.get("reaction (names)") or reaction.get("reaction_names") or ""
    if rxn_names_field:
        parts = re.split(r"→|->|>>", rxn_names_field)
        if len(parts) == 2:
            react_part, prod_part = parts[0].strip(), parts[1].strip()
            if not p_name and not is_smiles_string(prod_part):
                p_name = prod_part
            if not r_names:
                r_names = _clean_input_names(react_part)

    # 2. Resolve compound names and synonyms via PubChem
    prod_info = get_pubchem_names(p_smiles, provided_name=p_name) if (p_smiles or p_name) else {"synonyms": []}
    prod_synonyms = prod_info.get("synonyms", [])
    if p_name and _clean_chemical_name(p_name) and p_name not in prod_synonyms:
        prod_synonyms.insert(0, p_name)

    # Resolve reactants
    main_reactant_name = ""
    main_reactant_syns: list[str] = []

    # Try non-trivial reactants
    candidate_reactants: list[dict[str, Any]] = []
    for i, r_s in enumerate(r_smiles):
        prov = r_names[i] if i < len(r_names) else None
        info = get_pubchem_names(r_s, provided_name=prov)
        if not info.get("is_trivial") and info.get("synonyms"):
            candidate_reactants.append(info)

    if not candidate_reactants and r_names:
        for n in r_names:
            if not is_trivial_reagent(name=n) and not is_smiles_string(n):
                candidate_reactants.append({"preferred_name": n, "synonyms": [n], "is_trivial": False})

    # Pick main reactant (first non-trivial with valid name)
    if candidate_reactants:
        primary = candidate_reactants[0]
        main_reactant_name = primary.get("preferred_name") or ""
        main_reactant_syns = primary.get("synonyms") or []

    # If product or main reactant has NO valid chemical name, record no-name and skip literature search
    prod_search_name = p_name or (prod_synonyms[0] if prod_synonyms else "")
    if is_smiles_string(prod_search_name):
        prod_search_name = ""
    if is_smiles_string(main_reactant_name):
        main_reactant_name = ""

    if not prod_search_name and not main_reactant_name:
        result = {
            "status": "none-found",
            "sources": [],
            "queries_used": ["no-name"],
            "checked_at": checked_at,
        }
        if "id" in reaction:
            result["id"] = reaction["id"]
        return result

    # 3. Derive reaction class and detect keywords
    main_r_smiles = r_smiles[0] if r_smiles else ""
    expected_class = derive_reaction_class(
        r_smiles=main_r_smiles,
        p_smiles=p_smiles,
        process=reaction.get("process") or "",
    )

    keywords = detect_transformation_keywords(
        process=reaction.get("process") or "",
        product_name=prod_search_name,
        reactant_names=r_names or ([main_reactant_name] if main_reactant_name else []),
        product_smiles=p_smiles,
        reactant_smiles=r_smiles,
    )
    if expected_class and expected_class != "unknown" and expected_class not in keywords:
        keywords.insert(0, expected_class)

    # 4. Formulate search queries for Europe PMC (TITLE_ABS) and Crossref (query.bibliographic)
    raw_articles: list[dict[str, Any]] = []

    if main_reactant_name and prod_search_name:
        # Build keyword clause if available
        kw_clause = ""
        if keywords:
            top_kws = keywords[:2]
            if len(top_kws) == 1:
                kw_clause = f" AND {top_kws[0]}"
            else:
                kw_clause = f" AND ({top_kws[0]} OR {top_kws[1]})"

        # Europe PMC Query 1: field search TITLE_ABS:"R" AND TITLE_ABS:"P" + keyword
        if kw_clause:
            q1 = f'TITLE_ABS:"{main_reactant_name}" AND TITLE_ABS:"{prod_search_name}"{kw_clause}'
            queries_used.append(q1)
            raw_articles.extend(query_europe_pmc(q1, page_size=25))

        # Europe PMC Query 2: field search TITLE_ABS:"R" AND TITLE_ABS:"P" without keyword
        q2 = f'TITLE_ABS:"{main_reactant_name}" AND TITLE_ABS:"{prod_search_name}"'
        queries_used.append(q2)
        raw_articles.extend(query_europe_pmc(q2, page_size=25))

        # Europe PMC Query 3: fallback with top synonym if 0 results so far
        if not raw_articles and len(prod_synonyms) > 1:
            alt_prod = prod_synonyms[1]
            if not is_smiles_string(alt_prod):
                q3 = f'TITLE_ABS:"{main_reactant_name}" AND TITLE_ABS:"{alt_prod}"'
                queries_used.append(q3)
                raw_articles.extend(query_europe_pmc(q3, page_size=25))

        # Europe PMC Query 4: fallback with main reactant synonym if 0 results
        if not raw_articles and len(main_reactant_syns) > 1:
            alt_react = main_reactant_syns[1]
            if not is_smiles_string(alt_react):
                q4 = f'TITLE_ABS:"{alt_react}" AND TITLE_ABS:"{prod_search_name}"'
                queries_used.append(q4)
                raw_articles.extend(query_europe_pmc(q4, page_size=25))

        # Crossref Query 5: query.bibliographic as second search source
        q_cr = f'"{main_reactant_name}" "{prod_search_name}"'
        if expected_class and expected_class != "unknown":
            q_cr += f" {expected_class}"
        queries_used.append(f"crossref: {q_cr}")
        raw_articles.extend(query_crossref_search(q_cr, rows=10))

    elif prod_search_name:
        q_prod = f'TITLE_ABS:"{prod_search_name}"'
        queries_used.append(q_prod)
        raw_articles.extend(query_europe_pmc(q_prod, page_size=25))
        q_cr = f'"{prod_search_name}"'
        queries_used.append(f"crossref: {q_cr}")
        raw_articles.extend(query_crossref_search(q_cr, rows=5))

    # 5. Evaluate documents and verify DOIs on Crossref
    candidate_sources: list[dict[str, Any]] = []
    seen_dois: set[str] = set()

    for art in raw_articles:
        doi = art.get("doi")
        if not doi or doi.lower() in seen_dois:
            continue
        seen_dois.add(doi.lower())

        # Determine match level and evidence snippet
        match_level, snippet = evaluate_document(
            title=art.get("title") or "",
            abstract=art.get("abstract") or "",
            prod_syns=prod_synonyms,
            react_syns=main_reactant_syns,
            keywords=keywords,
            expected_class=expected_class,
        )

        if not match_level:
            continue

        # Confirm DOI exists on Crossref and take registered title
        cr_meta = verify_doi_on_crossref(doi)
        if not cr_meta:
            # skip a source whose DOI does not resolve on Crossref
            continue

        candidate_sources.append(
            {
                "doi": cr_meta["doi"],
                "title": cr_meta["title"],
                "year": cr_meta["year"] or art.get("pubYear"),
                "venue": cr_meta["venue"] or art.get("journal") or "",
                "url": cr_meta["url"],
                "match": match_level,
                "evidence_snippet": snippet,
            }
        )

    # 6. Sort and take up to 3 sources
    # Priority: EXACT (1) > SIMILAR (2) > TYPE (3)
    match_priority = {"EXACT": 1, "SIMILAR": 2, "TYPE": 3}
    candidate_sources.sort(key=lambda s: match_priority.get(s["match"], 9))
    top_sources = candidate_sources[:3]

    # 7. Overall status
    status = "none-found"
    if any(s["match"] == "EXACT" for s in top_sources):
        status = "literature-exact"
    elif any(s["match"] == "SIMILAR" for s in top_sources):
        status = "literature-similar"
    elif any(s["match"] == "TYPE" for s in top_sources):
        status = "type-only"

    result = {
        "status": status,
        "sources": top_sources,
        "queries_used": queries_used,
        "checked_at": checked_at,
    }

    if "id" in reaction:
        result["id"] = reaction["id"]

    return result


# ----------------------------------------------------------------------------- network annotation

from typing import Callable
from rxnet import labels as LB


FOUND_STATUSES = ("literature-exact", "literature-similar")


class LiteratureSource:
    name = "base"

    def lookup(self, step: Dict, names: Callable[[str], str]) -> Dict:
        """-> {"status": "found" | "not found", "source_status": <raw>, "title", "doi", "year", "url"}"""
        raise NotImplementedError


class EuropePMCSource(LiteratureSource):
    """Europe PMC / Crossref lookup, keeping only hits whose title is relevant to the step."""
    name = "europepmc"

    def lookup(self, step: Dict, names: Callable[[str], str]) -> Dict:
        from rxnet.search.network import check_relevance

        class _N:  # check_relevance wants an object with name_of
            name_of = staticmethod(names)
        res = stamp({"product_smiles": step["product"], "product_name": names(step["product"]),
                                  "reactant_smiles": step.get("precursors") or [],
                                  "reactant_names": [names(x) for x in step.get("precursors") or []],
                                  "process": step.get("process") or ""})
        src = (res.get("sources") or [{}])[0]
        lit = check_relevance(step, {"status": res.get("status"), "title": src.get("title"), "doi": src.get("doi"),
                                     "year": src.get("year"), "url": src.get("url"), "match": src.get("match")}, _N)
        raw = (lit or {}).get("status")
        return dict(lit or {}, source_status=raw, status=LB.LIT_FOUND if raw in FOUND_STATUSES else LB.LIT_NOT_FOUND)


class ReaxysSource(LiteratureSource):
    name = "reaxys"

    def lookup(self, step: Dict, names: Callable[[str], str]) -> Dict:
        raise RuntimeError("Reaxys literature lookup requires an API licence; use literature.source: europepmc")


SOURCES = {"europepmc": EuropePMCSource, "reaxys": ReaxysSource}


def get_source(name: Optional[str] = None) -> LiteratureSource:
    from rxnet.config import get
    n = str(name or get("literature.source")).lower()
    if n not in SOURCES:
        raise ValueError(f"literature.source must be one of {sorted(SOURCES)}, got {n!r}")
    return SOURCES[n]()


def annotate_literature(net: Dict, source: Optional[LiteratureSource] = None, max_steps: Optional[int] = None,
                        log=print) -> int:
    """Set step["literature_status"] (found / not found / not checked) for the steps of solved routes, best routes
    first. Offline or failing lookups leave "not checked". Never touches p_feasible, search_priority or any score.
    Returns the number of steps looked up."""
    from rxnet.config import get
    by_id = {s["id"]: s for s in net.get("steps", [])}
    for s in by_id.values():
        s.setdefault("literature_status", LB.LIT_NOT_CHECKED)
    if not bool(get("literature.check")):
        return 0
    max_steps = int(get("literature.max_steps")) if max_steps is None else max_steps
    order: List = []
    solved_routes = sorted(
        [r for r in net.get("routes", []) if r.get("solved")],
        key=lambda r: (r.get("rank") is None, r.get("rank") if r.get("rank") is not None else 0),
    )
    for r in solved_routes:
        for sid in r.get("steps", []):
            if sid not in order and sid in by_id:
                order.append(sid)
    if not order:
        return 0
    src = source or get_source()
    mol_names = {k: (v.get("name") or k) for k, v in (net.get("molecules") or {}).items()}
    names = lambda smi: mol_names.get(smi, smi)
    done = 0
    for sid in order[:max_steps]:
        st = by_id[sid]
        try:
            res = src.lookup(st, names)
        except RuntimeError:
            raise
        except Exception as e:   # offline or service error: the step stays "not checked"
            log(f"literature lookup stopped: {e!r}")
            break
        st["literature_status"] = res.get("status", LB.LIT_NOT_CHECKED)
        st["literature"] = {k: res.get(k) for k in ("source_status", "title", "doi", "year", "url")}
        st["literature_source"] = src.name
        done += 1
    return done
