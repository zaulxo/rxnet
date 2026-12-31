"""Readable names for molecules: local lists first, then PubChem (title), cached on disk.

PubChem is only used for display and for the "Target: <name>" line of the prompt; every lookup is
cached in cache/names.json, and a failed lookup (offline, timeout) just returns None.
"""
from __future__ import annotations

import json
import os
import threading
import urllib.parse
import urllib.request
from typing import Dict, Optional

from rxnet.config import ROOT as _RXNET_ROOT
CACHE = os.path.join(_RXNET_ROOT, "cache", "names.json")
_LOCK = threading.Lock()
_MEM: Optional[Dict[str, Optional[str]]] = None
_OFFLINE = {"flag": bool(os.environ.get("RXNET_NO_PUBCHEM")), "failures": 0}


def _load() -> Dict[str, Optional[str]]:
    global _MEM
    if _MEM is None:
        try:
            with open(CACHE, encoding="utf-8") as _fh:
                _MEM = json.load(_fh)
        except Exception:
            _MEM = {}
    return _MEM


def pubchem_name(smiles: str, timeout: float = 4.0) -> Optional[str]:
    mem = _load()
    if smiles in mem:
        return mem[smiles]
    if _OFFLINE["flag"]:
        return None
    name = None
    try:
        url = "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/smiles/property/Title/JSON"
        req = urllib.request.Request(url, data=urllib.parse.urlencode({"smiles": smiles}).encode())
        with urllib.request.urlopen(req, timeout=timeout) as r:
            props = json.loads(r.read().decode()).get("PropertyTable", {}).get("Properties", [])
        if props and props[0].get("Title"):
            name = str(props[0]["Title"]).strip().lower() if props[0]["Title"].isupper() else str(props[0]["Title"]).strip()
    except urllib.error.HTTPError as exc:
        if exc.code in (400, 404):
            # Unknown SMILES in PubChem: cache None and keep lookups active
            _OFFLINE["failures"] = 0
        else:
            _OFFLINE["failures"] = _OFFLINE.get("failures", 0) + 1
            if _OFFLINE["failures"] >= 3:
                _OFFLINE["flag"] = True
            return None
    except Exception:
        _OFFLINE["failures"] = _OFFLINE.get("failures", 0) + 1
        if _OFFLINE["failures"] >= 3:
            _OFFLINE["flag"] = True
        return None
    else:
        _OFFLINE["failures"] = 0
    with _LOCK:
        mem[smiles] = name
        try:
            os.makedirs(os.path.dirname(CACHE), exist_ok=True)
            with open(CACHE, "w", encoding="utf-8") as _fh:
                json.dump(mem, _fh, indent=0)
        except Exception:
            pass
    return name


# ----------------------------------------------------------------------------- deterministic name -> SMILES resolver

import hashlib
import time
import urllib.error
from datetime import UTC, datetime
from typing import Any, List

from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

_PUBCHEM_BASE = "https://pubchem.ncbi.nlm.nih.gov/rest/pug"
_OPSIN_BASE = "https://opsin.ch.cam.ac.uk/opsin"
_USER_AGENT = "rxnet/1.0"
_DEFAULT_CACHE_DIR = "cache/resolve_target"
_DEFAULT_LOG_PATH = "cache/resolve_target/call_log.jsonl"


def _http_get_json(url: str, timeout: float = 10.0, max_retries: int = 2) -> Optional[Dict[str, Any]]:
    """Helper to perform HTTP GET returning parsed JSON with transient retries."""
    req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
    for attempt in range(max_retries + 1):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = resp.read().decode("utf-8")
                return json.loads(data)
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            if attempt < max_retries and e.code in (429, 500, 502, 503, 504):
                time.sleep(0.5 * (2 ** attempt))
                continue
            return None
        except Exception:
            if attempt < max_retries:
                time.sleep(0.5 * (2 ** attempt))
                continue
            return None
    return None


def _get_cache_path(name: str, cache_dir: str) -> str:
    norm_key = name.strip().lower()
    h = hashlib.sha256(norm_key.encode("utf-8")).hexdigest()
    return os.path.join(cache_dir, f"{h}.json")


def _log_call(entry: Dict[str, Any], log_path: str = _DEFAULT_LOG_PATH) -> None:
    try:
        os.makedirs(os.path.dirname(os.path.abspath(log_path)), exist_ok=True)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except Exception:
        pass


def resolve(
    name: str,
    cache_dir: str = _DEFAULT_CACHE_DIR,
    log_path: str = _DEFAULT_LOG_PATH,
    force_refresh: bool = False,
) -> Dict[str, Any]:
    """Deterministically resolve a chemical name to a verified structure.

    Args:
        name: Common, industrial, or IUPAC chemical name (e.g. 'cyclohexane', 'allyl chloride').
        cache_dir: Path to directory storing disk cache.
        log_path: Path to append-only call log file.
        force_refresh: If True, bypass cache and re-query endpoints.

    Returns:
        dict with fields:
            name: input query name
            cid: PubChem CID (int or None)
            smiles: canonical SMILES
            isomeric_smiles: isomeric SMILES (or canonical if none)
            iupac: IUPAC name from PubChem
            formula: molecular formula
            sources: list of sources verifying identity (e.g. ['PubChem', 'OPSIN'])
            status: 'resolved' | 'ambiguous' | 'not-found'
            candidates: list of candidate dicts if ambiguous
    """
    clean_name = name.strip()
    if not clean_name:
        return {
            "name": name,
            "cid": None,
            "smiles": None,
            "isomeric_smiles": None,
            "iupac": None,
            "formula": None,
            "sources": [],
            "status": "not-found",
            "candidates": [],
        }

    os.makedirs(cache_dir, exist_ok=True)
    cache_file = _get_cache_path(clean_name, cache_dir)

    if not force_refresh and os.path.exists(cache_file):
        try:
            with open(cache_file, "r", encoding="utf-8") as f:
                cached_res = json.load(f)
                cached_res["_cache_hit"] = True
                return cached_res
        except Exception:
            pass

    # 1. Query PubChem PUG-REST for CIDs
    encoded_name = urllib.parse.quote(clean_name)
    pc_cids_url = f"{_PUBCHEM_BASE}/compound/name/{encoded_name}/cids/JSON"
    pc_data = _http_get_json(pc_cids_url)

    # If not found and name contains underscores, try space-separated
    if (not pc_data or not pc_data.get("IdentifierList", {}).get("CID")) and "_" in clean_name:
        alt_name = clean_name.replace("_", " ")
        alt_encoded = urllib.parse.quote(alt_name)
        alt_data = _http_get_json(f"{_PUBCHEM_BASE}/compound/name/{alt_encoded}/cids/JSON")
        if alt_data and alt_data.get("IdentifierList", {}).get("CID"):
            pc_data = alt_data

    cids: List[int] = []
    if pc_data and "IdentifierList" in pc_data and "CID" in pc_data["IdentifierList"]:
        cids = [int(c) for c in pc_data["IdentifierList"]["CID"]]

    # Query OPSIN in parallel
    opsin_url = f"{_OPSIN_BASE}/{urllib.parse.quote(clean_name.replace('_', ' '))}.json"
    opsin_data = _http_get_json(opsin_url)
    opsin_success = bool(
        opsin_data
        and opsin_data.get("status") == "SUCCESS"
        and opsin_data.get("smiles")
    )
    opsin_smiles = opsin_data.get("smiles") if opsin_success else None

    result: Dict[str, Any]

    # CASE 1: PubChem found 0 CIDs
    if not cids:
        if opsin_success and opsin_smiles:
            # OPSIN found systematic structure, but PubChem returned 0
            m_op = Chem.MolFromSmiles(opsin_smiles)
            smi = Chem.MolToSmiles(m_op) if m_op else opsin_smiles
            result = {
                "name": clean_name,
                "cid": None,
                "smiles": smi,
                "isomeric_smiles": smi,
                "iupac": None,
                "formula": rdMolDescriptors.CalcMolFormula(m_op) if m_op else None,
                "sources": ["OPSIN"],
                "status": "ambiguous",
                "candidates": [{"name": clean_name, "smiles": smi, "source": "OPSIN"}],
            }
        else:
            result = {
                "name": clean_name,
                "cid": None,
                "smiles": None,
                "isomeric_smiles": None,
                "iupac": None,
                "formula": None,
                "sources": [],
                "status": "not-found",
                "candidates": [],
            }

    # CASE 2: PubChem returned multiple CIDs (> 1) -> ambiguous
    elif len(cids) > 1:
        top_cids = cids[:5]
        top_cids_str = ",".join(map(str, top_cids))
        props_url = (
            f"{_PUBCHEM_BASE}/compound/cid/{top_cids_str}/property/"
            "CanonicalSMILES,IsomericSMILES,IUPACName,MolecularFormula/JSON"
        )
        props_data = _http_get_json(props_url)
        candidates = []
        if props_data and "PropertyTable" in props_data and "Properties" in props_data["PropertyTable"]:
            for p in props_data["PropertyTable"]["Properties"]:
                cand_smi = p.get("IsomericSMILES") or p.get("CanonicalSMILES") or p.get("SMILES")
                candidates.append({
                    "cid": p.get("CID"),
                    "name": p.get("IUPACName") or clean_name,
                    "formula": p.get("MolecularFormula"),
                    "smiles": cand_smi,
                    "source": "PubChem",
                })
        result = {
            "name": clean_name,
            "cid": None,
            "smiles": None,
            "isomeric_smiles": None,
            "iupac": None,
            "formula": None,
            "sources": ["PubChem PUG-REST"],
            "status": "ambiguous",
            "candidates": candidates,
        }

    # CASE 3: PubChem returned exactly 1 CID
    else:
        cid = cids[0]
        prop_url = (
            f"{_PUBCHEM_BASE}/compound/cid/{cid}/property/"
            "CanonicalSMILES,IsomericSMILES,IUPACName,MolecularFormula/JSON"
        )
        prop_data = _http_get_json(prop_url)
        if not prop_data or "PropertyTable" not in prop_data or not prop_data["PropertyTable"].get("Properties"):
            result = {
                "name": clean_name,
                "cid": cid,
                "smiles": None,
                "isomeric_smiles": None,
                "iupac": None,
                "formula": None,
                "sources": ["PubChem PUG-REST"],
                "status": "not-found",
                "candidates": [],
            }
        else:
            props = prop_data["PropertyTable"]["Properties"][0]
            can_smi = props.get("CanonicalSMILES") or props.get("SMILES")
            iso_smi = props.get("IsomericSMILES") or can_smi
            iupac_name = props.get("IUPACName")
            formula = props.get("MolecularFormula")

            mol_pc = Chem.MolFromSmiles(iso_smi or can_smi or "")
            if not mol_pc:
                result = {
                    "name": clean_name,
                    "cid": cid,
                    "smiles": can_smi,
                    "isomeric_smiles": iso_smi,
                    "iupac": iupac_name,
                    "formula": formula,
                    "sources": ["PubChem PUG-REST"],
                    "status": "not-found",
                    "candidates": [],
                }
            else:
                pc_canon_smiles = Chem.MolToSmiles(mol_pc)
                pc_inchikey = Chem.MolToInchiKey(mol_pc)

                sources = ["PubChem"]
                status = "resolved"
                candidates = []

                if opsin_success and opsin_smiles:
                    mol_op = Chem.MolFromSmiles(opsin_smiles)
                    if mol_op:
                        op_inchikey = Chem.MolToInchiKey(mol_op)
                        # Check whether stereochemistry is defined on both sides
                        # InChIKey second block: 'UHFFFAOYSA' indicates unassigned/achiral stereochemistry
                        pc_stereo_missing = "UHFFFAOYSA" in pc_inchikey
                        op_stereo_missing = "UHFFFAOYSA" in op_inchikey

                        if pc_stereo_missing or op_stereo_missing:
                            # Compare first block (skeleton and connectivity)
                            matches = (pc_inchikey[:14] == op_inchikey[:14])
                        else:
                            # Full InChIKey match
                            matches = (pc_inchikey == op_inchikey)

                        if matches:
                            sources.append("OPSIN")
                            status = "resolved"
                        else:
                            # Conflicting structure between PubChem and OPSIN -> ambiguous
                            status = "ambiguous"
                            candidates = [
                                {
                                    "cid": cid,
                                    "name": iupac_name or clean_name,
                                    "formula": formula,
                                    "smiles": pc_canon_smiles,
                                    "source": "PubChem",
                                },
                                {
                                    "name": clean_name,
                                    "formula": rdMolDescriptors.CalcMolFormula(mol_op),
                                    "smiles": Chem.MolToSmiles(mol_op),
                                    "source": "OPSIN",
                                },
                            ]

                result = {
                    "name": clean_name,
                    "cid": cid if status == "resolved" else None,
                    "smiles": pc_canon_smiles if status == "resolved" else None,
                    "isomeric_smiles": iso_smi if status == "resolved" else None,
                    "iupac": iupac_name,
                    "formula": formula,
                    "sources": sources,
                    "status": status,
                    "candidates": candidates,
                }

    # Save to disk cache
    try:
        with open(cache_file, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
    except Exception:
        pass

    # Log call
    log_entry = {
        "timestamp": datetime.now(UTC).isoformat(),
        "query": clean_name,
        "status": result["status"],
        "cid": result["cid"],
        "smiles": result["smiles"],
        "sources": result["sources"],
    }
    _log_call(log_entry, log_path)

    result["_cache_hit"] = False
    return result



class Namer:
    def __init__(self, seed: Optional[Dict[str, str]] = None):
        self.cache = dict(seed or {})

    def __call__(self, smi: str) -> str:
        if smi not in self.cache:
            try:
                from rxnet.literature import get_pubchem_names, is_smiles_string
                info = get_pubchem_names(smi)
                n = info.get("preferred_name") or smi
                self.cache[smi] = smi if is_smiles_string(n) and n != smi else n
            except Exception:
                self.cache[smi] = smi
        return self.cache[smi]
