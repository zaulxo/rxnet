r"""Standalone stdin/stdout JSON-lines worker for Syntheseus RetroChimeraDeNovo.

Run under the RetroChimera Python environment:
  external\\.venv_retrochimera\\Scripts\\python.exe rxnet\\proposers\\retrochimera_worker.py

Protocol (one JSON object per line):
  -> {"smiles": ["CC(=O)O", ...], "topn": 10}   (also accepts single SMILES string)
  <- {"ok": true, "results": {"CC(=O)O": [[["CO", "[C-]#[O+]"], 0.42], ...]}}
  or {"ok": false, "error": "..."}
"""
from __future__ import annotations

import contextlib
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, List


def _configure_env() -> None:
    """Set offline Syntheseus/HF env vars before importing syntheseus or retrochimera."""
    repo_root = Path(__file__).resolve().parents[2]
    ext_cache = repo_root / "external" / "syntheseus_cache"
    if not os.environ.get("SYNTHESEUS_CACHE_DIR") and ext_cache.exists():
        os.environ["SYNTHESEUS_CACHE_DIR"] = str(ext_cache)
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    os.environ.setdefault("MKL_NUM_THREADS", "4")


_MODEL = None
_MOLECULE_CLS = None


def _ensure_loaded() -> None:
    global _MODEL, _MOLECULE_CLS
    if _MODEL is not None and _MOLECULE_CLS is not None:
        return
    _configure_env()
    with contextlib.redirect_stdout(sys.stderr):
        import torch
        from syntheseus.interface.molecule import Molecule
        from syntheseus.reaction_prediction.inference import RetroChimeraDeNovoModel

        try:
            torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
        except Exception:
            pass
        _MODEL = RetroChimeraDeNovoModel()
        _MOLECULE_CLS = Molecule


def _extract_score(rxn: Any, rank: int) -> float:
    meta = getattr(rxn, "metadata", None) or {}
    for key in ("probability", "score", "confidence"):
        val = meta.get(key)
        if val is not None:
            return float(val)
    if meta.get("log_probability") is not None:
        return float(math.exp(float(meta["log_probability"])))
    if meta.get("cost") is not None:
        return float(math.exp(-float(meta["cost"])))
    return round(1.0 / max(1, rank), 6)


def _predict_batch(smiles_list: List[str], topn: int = 10) -> Dict[str, List[List[Any]]]:
    _ensure_loaded()
    n_res = max(1, int(topn))
    results: Dict[str, List[List[Any]]] = {s: [] for s in smiles_list}

    valid_inputs: List[str] = []
    mols = []
    for smi in smiles_list:
        try:
            mols.append(_MOLECULE_CLS(smiles=smi))
            valid_inputs.append(smi)
        except Exception:
            results[smi] = []

    if not mols:
        return results

    with contextlib.redirect_stdout(sys.stderr):
        raw_results = _MODEL(mols, num_results=n_res)

    for smi, rxn_list in zip(valid_inputs, raw_results):
        entries: List[List[Any]] = []
        for rank, rxn in enumerate(rxn_list or [], start=1):
            precs = [m.smiles for m in rxn.reactants]
            score = _extract_score(rxn, rank)
            entries.append([precs, score])
        results[smi] = entries[:n_res]
    return results


def main() -> None:
    real_stdout = sys.stdout
    sys.stdout = sys.stderr
    while True:
        raw_line = sys.stdin.readline()
        if not raw_line:
            break
        line = raw_line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            if req.get("ping"):
                _ensure_loaded()
                resp: Dict[str, Any] = {"ok": True, "ready": True}
            else:
                raw_smiles = req.get("smiles")
                if isinstance(raw_smiles, str):
                    smiles_list = [raw_smiles.strip()] if raw_smiles.strip() else []
                elif isinstance(raw_smiles, list):
                    smiles_list = [str(s).strip() for s in raw_smiles if str(s).strip()]
                else:
                    smiles_list = []
                if not smiles_list:
                    raise ValueError("missing 'smiles' field")
                topn = int(req.get("topn", 10) or 10)
                resp = {"ok": True, "results": _predict_batch(smiles_list, topn=topn)}
        except Exception as exc:
            resp = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        real_stdout.write(json.dumps(resp) + "\n")
        real_stdout.flush()


if __name__ == "__main__":
    main()
