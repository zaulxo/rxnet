"""AiZynthFinder for bulk chemicals: take its top-N template proposals and re-rank them without an LLM.

AiZynthFinder's rules are ~USPTO patent templates ranked by a neural network. The production
tool keeps only the top 5, which are mostly laboratory / medicinal-chemistry disconnections.
Retraining the policy on industrial templates is out of scope, so mode `reranked` (legacy
name `filtered` is a deprecated alias) does:

  1. ask the expansion policy for the top N (default 200) templates,
  2. drop only unparsable / identity proposals,
  3. re-rank the rest by: policy prior x feedstock proximity,
  4. keep the top k.

The laboratory-marker filter (protecting groups, organometallic / stoichiometric reagents, exotic
elements) exists (`lab_markers`, `industrial_only=True`) but is off by default,
so the tool does not hide chemistry behind a hand-written list. Every dropped proposal is
returned with its reason, so the ranking can be audited.

Also adapts AiZynthFinder paths dynamically: `local_aizynth_config()` writes a copy pointing at the
model files actually present on disk.
"""
from __future__ import annotations

import json
import math
import os
from typing import Dict, List, Optional, Tuple

from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

from rxnet.chem import REAGENTS, canon

AIZYNTH_MODES = ("off", "raw", "reranked")


def normalize_aizynth_mode(mode: str) -> str:
    """off | raw | reranked. Legacy name `filtered` maps to `reranked` with a warning."""
    m = str(mode or "off").strip().lower()
    if m == "filtered":
        import warnings
        warnings.warn("AiZynthFinder mode 'filtered' is deprecated; it is now called 'reranked'",
                      DeprecationWarning, stacklevel=2)
        return "reranked"
    if m not in AIZYNTH_MODES:
        raise ValueError(f"aizynth mode must be one of {AIZYNTH_MODES} (or the old alias 'filtered'), got {mode!r}")
    return m

from rxnet.config import ROOT as REPO_ROOT
_HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(REPO_ROOT)
CACHE_DIR = os.path.join(REPO_ROOT, "cache")

# laboratory markers (SMARTS), each with a readable reason
_LAB_SMARTS = {
    "Boc/carbamate protecting group": "CC(C)(C)OC(=O)N",
    "Cbz protecting group": "O=C(N)OCc1ccccc1",
    "Fmoc protecting group": "O=C(N)OCC1c2ccccc2-c2ccccc21",
    "silyl group": "[Si]",
    "tosyl/mesyl/triflyl leaving group": "[$(S(=O)(=O)(O[#6])c1ccc(C)cc1),$(S(=O)(=O)(O[#6])C),$(S(=O)(=O)(O[#6])C(F)(F)F)]",
    "boron reagent": "[B]",
    "tin reagent": "[Sn]",
    "organolithium/magnesium/zinc/copper": "[Li,Mg,Zn,Cu]",
    "palladium/other noble metal": "[Pd,Pt,Rh,Ru,Ir,Os]",
    "phosphorus ylide/phosphonium": "[P+,P]",
    "azide": "[N-]=[N+]=N",
    "diazo": "[N+]=[N-]",
    "acetal protecting group (THP/MOM)": "[$(C1CCCCO1O*),$(COCO[#6])]",
}
_LAB = {k: Chem.MolFromSmarts(v) for k, v in _LAB_SMARTS.items()}
_EXOTIC = {"Br", "I", "B", "Si", "Sn", "Li", "Mg", "Zn", "Cu", "Pd", "Se", "P", "Pt", "Rh", "Ru", "Ir", "Os"}


def _mol(s):
    return Chem.MolFromSmiles(s) if s else None


def _heavy(s) -> int:
    m = _mol(s)
    return m.GetNumHeavyAtoms() if m else 0


def _elements(smis) -> set:
    out = set()
    for s in smis:
        m = _mol(s)
        if m is not None:
            out |= {a.GetSymbol() for a in m.GetAtoms()}
    return out


def lab_markers(target: str, precursors: List[str]) -> List[str]:
    reasons = []
    for p in precursors:
        m = _mol(p)
        if m is None:
            return ["unparsable precursor"]
        for name, patt in _LAB.items():
            if patt is not None and m.HasSubstructMatch(patt) and not (_mol(target) and _mol(target).HasSubstructMatch(patt)):
                reasons.append(name)
    extra = (_elements(precursors) - _elements([target])) & _EXOTIC
    if extra:
        reasons.append("brings in " + ",".join(sorted(extra)))
    hv_t = _heavy(target)
    hv_main = max((_heavy(p) for p in precursors), default=0)
    if hv_main > 2 * hv_t + 6:
        reasons.append("largest precursor much bigger than target")
    return sorted(set(reasons))


def proximity(precursors: List[str], stock) -> float:
    """share of precursors that are feedstocks, co-reagents, or small (<= 4 heavy atoms)."""
    ok = 0
    for p in precursors:
        if p in REAGENTS or (stock is not None and p in stock) or _heavy(p) <= 4:
            ok += 1
    return ok / max(1, len(precursors))


def filter_proposals(
    target: str,
    preds: List[Tuple[List[str], float]],
    stock=None,
    k: Optional[int] = 5,
    industrial_only: bool = False,
) -> Tuple[List[Dict], List[Dict]]:
    """preds: [(precursors, prior)] from the expansion policy, best first.
    By default (`industrial_only=False`), keeps all parsable, non-identity proposals
    ranked by policy prior and stock proximity, flagging `oversized` (`> 2*heavy(tgt)+8`)
    after normal proposals so they bypass paid LLM debate downstream while remaining auditable.
    Pass `industrial_only=True` to additionally drop proposals matching `lab_markers()`."""
    tgt = canon(target)
    tgt_heavy = _heavy(tgt)
    kept, dropped = [], []
    for rank, (raw_precs, prior) in enumerate(preds, 1):
        precs = [canon(p) for p in raw_precs]
        if any(p is None for p in precs) or not precs or tgt in precs:
            entry = {"precursors": precs, "prior": prior, "policy_rank": rank, "reasons": ["unparsable/identity"]}
            if any(p is None for p in precs):
                entry["raw_precursors"] = [str(p) for p in raw_precs]
            dropped.append(entry)
            continue
        if industrial_only:
            reasons = lab_markers(tgt, precs)
            if reasons:
                dropped.append({"precursors": precs, "prior": prior, "policy_rank": rank, "reasons": reasons})
                continue
        oversized = max((_heavy(p) for p in precs), default=0) > 2 * tgt_heavy + 8
        prox = proximity(precs, stock)
        # prior spans orders of magnitude; use its log so a strong feedstock match can outrank it
        score = (math.log10(max(prior, 1e-6)) + 6) / 6 * 0.5 + prox * 0.5
        kept.append({"precursors": precs, "prior": prior, "policy_rank": rank,
                     "proximity": round(prox, 3), "score": round(score, 4),
                     "oversized": oversized, "reasons": []})
    kept.sort(key=lambda d: (int(bool(d.get("oversized"))), -d["score"]))
    if k is None:
        return kept, dropped
    return kept[:k], dropped + [dict(d, reasons=["below top-k"]) for d in kept[k:]]


# ----------------------------------------------------------------------------- live policy

def find_aizynth_data() -> Optional[str]:
    env_data = os.environ.get("RXNET_AZ_DATA")
    cands = ([env_data] if env_data else []) + [
        os.path.join(REPO_ROOT, "external", "aizynth_data"),
        os.path.join(REPO_ROOT, "aizynth_data"),
        os.path.join(ROOT, "aizynth_data"),
    ]
    for c in cands:
        if os.path.exists(os.path.join(c, "uspto_model.onnx")):
            return c
    return None


def local_aizynth_config(out_path: Optional[str] = None) -> Optional[str]:
    """Write an AiZynthFinder config whose model paths point at this checkout (no stock needed)."""
    data = find_aizynth_data()
    if not data:
        return None
    out_path = out_path or os.path.join(CACHE_DIR, "aizynth_config.rxnet.yml")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    j = lambda f: os.path.join(data, f).replace("\\", "/")
    txt = (
        "expansion:\n"
        "  uspto:\n"
        f"    - {j('uspto_model.onnx')}\n"
        f"    - {j('uspto_templates.csv.gz')}\n"
        "filter:\n"
        f"  uspto: {j('uspto_filter_model.onnx')}\n"
    )
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(txt)
    return out_path


class AiZynthTopN:
    """Expansion policy only (no MCTS), returning the top-N template applications."""

    def __init__(self, config: Optional[str] = None, n: int = 200):
        import sys
        try:
            import aizynthfinder  # noqa: F401
        except ImportError:
            # the bundled environment is Python 3.11; its compiled packages cannot load into another version
            if sys.version_info[:2] != (3, 11):
                raise RuntimeError(f"aizynthfinder is not installed for Python {sys.version_info[0]}.{sys.version_info[1]} "
                                   "(the bundled .venv_aizynth is Python 3.11); cached predictions only")
        AiZynthEngine = _InProcAiZynth
        config = config or local_aizynth_config()
        if not config:
            raise RuntimeError("AiZynthFinder model files not found (run: install.bat --aizynth)")
        self.engine = AiZynthEngine(config)
        # raise the policy's own cut-offs so it returns up to n templates
        try:
            pol = self.engine.finder.expansion_policy[self.engine.finder.expansion_policy.selection[0]]
            pol.cutoff_number = max(getattr(pol, "cutoff_number", 50), n)
            pol.cutoff_cumulative = 0.9999
        except Exception:
            pass
        self.n = n

    def predict(self, smiles: str) -> List[Tuple[List[str], float]]:
        return self.engine.predict(smiles, self.n)


# ----------------------------------------------------------------------------- worker in another Python

def aizynth_python() -> Optional[str]:
    """the Python that has aizynthfinder: $RXNET_AZ_PYTHON, else the bundled .venv_aizynth (Python 3.11)."""
    env = os.environ.get("RXNET_AZ_PYTHON")
    if env and os.path.exists(env):
        return env
    for base in (os.path.join(REPO_ROOT, "external", ".venv_az"), os.path.join(REPO_ROOT, ".venv_az")):
        for p in (os.path.join(base, "Scripts", "python.exe"), os.path.join(base, "bin", "python")):
            if os.path.exists(p):
                return p
    return None


class AiZynthSubprocess:
    """AiZynthFinder's policy in its own Python (rxnet/proposers/aizynth_worker.py), started once and kept alive, so
    the main tool can run on any Python version. Raises RuntimeError if that Python or its packages fail."""

    def __init__(self, n: int = 200, timeout: float = 240.0):
        import subprocess
        import threading
        py = aizynth_python()
        if not py:
            raise RuntimeError("no AiZynthFinder Python found (run: install.bat --aizynth)")
        config = local_aizynth_config()
        if not config:
            raise RuntimeError("AiZynthFinder model files not found (run: install.bat --aizynth)")
        self.n, self.timeout = n, timeout
        self.proc = subprocess.Popen([py, os.path.join(_HERE, "aizynth_worker.py"), config],
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                     text=True, encoding="utf-8", bufsize=1)
        self._lock = threading.Lock()
        first = self._readline()
        if not first or not json.loads(first).get("ready"):
            err = ""
            try:
                err = self.proc.stderr.read()[-600:]
            except Exception:
                pass
            raise RuntimeError(f"AiZynthFinder worker did not start: {err.strip() or first!r}")

    def _readline(self) -> str:
        import threading
        out = {}
        t = threading.Thread(target=lambda: out.setdefault("line", self.proc.stdout.readline()), daemon=True)
        t.start()
        t.join(self.timeout)
        return out.get("line", "")

    def predict_many(self, smiles: List[str]) -> Dict[str, List[Tuple[List[str], float]]]:
        if not smiles:
            return {}
        with self._lock:
            self.proc.stdin.write(json.dumps({"smiles": list(smiles), "n": self.n}) + "\n")
            self.proc.stdin.flush()
            line = self._readline()
        if not line:
            raise RuntimeError("AiZynthFinder worker stopped answering")
        res = json.loads(line)
        return {s: [(list(p), float(sc)) for p, sc in v] for s, v in res.items() if isinstance(v, list)}

    def predict(self, smiles: str) -> List[Tuple[List[str], float]]:
        return self.predict_many([smiles]).get(smiles, [])



class _InProcAiZynth:
    """Thin in-process wrapper when aizynthfinder is installed directly in the main Python."""

    def __init__(self, config: str, policy: str = "uspto"):
        from aizynthfinder.aizynthfinder import AiZynthFinder
        from aizynthfinder.chem import TreeMolecule
        self._TreeMolecule = TreeMolecule
        self.finder = AiZynthFinder(configfile=config)
        self.finder.expansion_policy.select(policy)

    def predict(self, smiles: str, topk: int):
        mol = self._TreeMolecule(parent=None, smiles=smiles)
        actions, priors = self.finder.expansion_policy.get_actions([mol])
        out = []
        seen = set()
        for action, prior in zip(actions, priors):
            try:
                reactants = action.reactants
            except Exception:
                continue
            for outcome in reactants[:1]:
                precs = sorted(canon(m.smiles) or m.smiles for m in outcome)
                key = tuple(precs)
                if precs and key not in seen:
                    seen.add(key)
                    out.append((precs, float(prior)))
        return sorted(out, key=lambda x: -x[1])[:topk]
