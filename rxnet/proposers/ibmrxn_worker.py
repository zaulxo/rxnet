r"""Standalone stdin/stdout JSON-lines worker for local IBM RXN (rxn-sandbox).

Run under the rxn-sandbox Python environment:
  external\rxn-sandbox\.venv\Scripts\python.exe rxnet\proposers\ibmrxn_worker.py

Protocol (one JSON object per line):
  -> {"smiles": "CC(=O)O", "topn": 10}
  <- {"ok": true, "predictions": [{"reactants": [...], "confidence": ...}, ...]}
  or {"ok": false, "error": "..."}
"""
from __future__ import annotations

import contextlib
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List

RXN_SANDBOX_ROOT = Path(
    os.environ.get(
        "RXN_SANDBOX_ROOT",
        str(Path(__file__).resolve().parents[2] / "external" / "rxn-sandbox"),
    )
)
CKPT_PATH = RXN_SANDBOX_ROOT / "models" / "retrosynthesis" / "Pistachio2025Q2-Retro.ckpt"
VOCAB_PATH = RXN_SANDBOX_ROOT / "vocab" / "Pistachio2025Q2.txt"

_MODEL = None
_RETRO_FN = None


def _ensure_loaded(num_beams: int = 10, topn: int = 10) -> None:
    """Lazy-load rxn-sandbox retro model once, keeping stdout clean."""
    global _MODEL, _RETRO_FN
    if _MODEL is not None and _RETRO_FN is not None:
        return
    if not CKPT_PATH.exists():
        raise FileNotFoundError(f"rxn-sandbox checkpoint not found: {CKPT_PATH}")
    if not VOCAB_PATH.exists():
        raise FileNotFoundError(f"rxn-sandbox vocab not found: {VOCAB_PATH}")

    worker_dir = str(RXN_SANDBOX_ROOT / "worker")
    if worker_dir not in sys.path:
        sys.path.insert(0, worker_dir)

    with contextlib.redirect_stdout(sys.stderr):
        from model_loading import load_retro_model  # type: ignore
        from prediction import retro_reaction  # type: ignore

        _MODEL = load_retro_model(
            str(CKPT_PATH),
            str(VOCAB_PATH),
            num_beams=max(1, int(num_beams)),
            topn=max(1, int(topn)),
            device="cpu",
        )
        _RETRO_FN = retro_reaction


def _predict(smiles: str, topn: int = 10) -> List[Dict[str, Any]]:
    n_ret = max(1, int(topn))
    _ensure_loaded(num_beams=max(10, n_ret), topn=n_ret)
    with contextlib.redirect_stdout(sys.stderr):
        if hasattr(_MODEL, "hparams"):
            _MODEL.hparams.topn = n_ret
            _MODEL.hparams.num_beams = max(int(getattr(_MODEL.hparams, "num_beams", 10)), n_ret, 10)
        raw = _RETRO_FN(smiles, _MODEL)

    preds: List[Dict[str, Any]] = []
    for item in (raw or [])[:n_ret]:
        reac_raw = item.get("reactants", "")
        if isinstance(reac_raw, str):
            reactants = [frag.strip() for frag in reac_raw.split(".") if frag.strip()]
        elif isinstance(reac_raw, (list, tuple)):
            reactants = [str(frag).strip() for frag in reac_raw if str(frag).strip()]
        else:
            reactants = []
        preds.append(
            {
                "reactants": reactants,
                "confidence": float(item.get("confidence", 0.0) or 0.0),
            }
        )
    return preds


def main() -> None:
    real_stdout = sys.stdout
    # Redirect default sys.stdout to stderr so third-party prints can never corrupt JSON lines.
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
                _ensure_loaded(num_beams=10, topn=10)
                resp: Dict[str, Any] = {"ok": True, "ready": True}
            else:
                smiles = str(req.get("smiles") or "").strip()
                if not smiles:
                    raise ValueError("missing 'smiles' field")
                topn = int(req.get("topn", 10) or 10)
                resp = {"ok": True, "predictions": _predict(smiles, topn=topn)}
        except Exception as exc:
            resp = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        real_stdout.write(json.dumps(resp) + "\n")
        real_stdout.flush()


if __name__ == "__main__":
    main()
