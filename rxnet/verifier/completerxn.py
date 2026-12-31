"""CompleteRXN: completes unbalanced equations and gives the CompleteRXN signal (CRB, RB, SynRBL with and without RI).

1. Solver for the Balance Check: lines that do not balance as written or by rescaling get their missing species here.
2. Signal: whether the four methods agree with an equation (`stoich_signal`). A contradicted step can get the
   hand-set 0.40 penalty (`score_with_crx`), used by the single-referee search mode only.
"""
from __future__ import annotations

import argparse
import atexit
import hashlib
import io
import json
import math
import os
import re
import subprocess
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

from rxnet.config import ROOT as _RXNET_ROOT

_HERE = Path(__file__).resolve().parent
REPO_ROOT = Path(_RXNET_ROOT)


def _resolve_external_root() -> Path:
    env_root = os.environ.get("RXNET_EXTERNAL_ROOT")
    if env_root:
        p = Path(env_root)
        return p if p.is_absolute() else (REPO_ROOT / p).resolve()
    local_ext = REPO_ROOT / "external"
    if (local_ext / "CompleteRxn-Benchmarking").exists():
        return local_ext
    return local_ext


EXTERNAL_ROOT = _resolve_external_root()
COMPLETERXN_REPO = EXTERNAL_ROOT / "CompleteRxn-Benchmarking"
COMPLETERXN_SRC = COMPLETERXN_REPO / "src"
COMPLETERXN_VENV_PY = EXTERNAL_ROOT / ".venv_completerxn" / "Scripts" / "python.exe"
CRB_PYDEPS = EXTERNAL_ROOT / "crb_pydeps"
CRB_MODEL_DIR = COMPLETERXN_REPO / "models" / "constrained_reaction_balancer"
CRB_TRANSLATE_SCRIPT = CRB_MODEL_DIR / "translate.py"
CRB_LOCAL_CKPT = Path(
    os.environ.get(
        "RXNET_CRB_CHECKPOINT",
        str(EXTERNAL_ROOT / "checkpoints" / "random_seed42_rep0" / "model_step_50000.pt"),
    )
)
CRB_LOCAL_CKPT_SHA256 = "207ab1ef299e45253b3930d3e973662a3b37d4f571122bc2730cd4600c517dc4"

RESULTS_DIR = REPO_ROOT / "cache" / "completerxn_results"
SHARED_CACHE_PATH = REPO_ROOT / "cache" / "completerxn_legacy_cache.json"   # legacy shared cache, read only
_TOOL_VERSION: Optional[str] = None


def completerxn_tool_version() -> str:
    """Version key of the CompleteRXN tool chain: hash of the CRB translate script + the pinned CRB checkpoint
    SHA-256. Cached results are reused only for the same reaction string and tool version."""
    global _TOOL_VERSION
    if _TOOL_VERSION is None:
        h = hashlib.sha256()
        for path in (CRB_TRANSLATE_SCRIPT,):
            try:
                h.update(Path(path).read_bytes())
            except Exception:
                h.update(b"missing-translate")
        h.update(CRB_LOCAL_CKPT_SHA256.encode())
        _TOOL_VERSION = h.hexdigest()[:12]
    return _TOOL_VERSION


def versioned_cache_path() -> Path:
    """The one persistent CompleteRXN cache shared by all runs (per tool version)."""
    return REPO_ROOT / "cache" / f"completerxn_cache_{completerxn_tool_version()}.json"

ADMITTED = ("balanced", "rebalanced", "repaired")
PAPER_EXTERNAL = ("CRB", "RB", "SynRBL_noRI", "SynRBL_RI")
STOICH_SIGNAL_VALUES = ("confirmed", "contradicted", "all_failed", "not_judged_multicopy", "no_consensus")

# Penalty multiplier applied when CompleteRXN contradicts or fails to verify a reaction:
# NOT statistically fit; moves contradicted / unit-copy all-failed rows (e.g. P1=0.7374 -> 0.2950 < 0.35).
STOICH_PENALTY_MULTIPLIER = 0.40

TOKEN_RE = re.compile(
    r"(\[[^\]]+\]|Br?|Cl?|N|O|S|P|F|I|b|c|n|o|s|p|\(|\)|\.|=|#|-|\+|\\|/|:|~|@|\?|>|\*|\$|%[0-9]{2}|[0-9])"
)

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from .normalise import reactions_equivalent  # noqa: E402

_CACHE_LOCK = threading.Lock()
_SEED_MAPS: Optional[Dict[str, Dict[str, Dict]]] = None
_DISK_CACHE_KEY: Optional[Tuple[Optional[str], Optional[float], Optional[float]]] = None
_DISK_CACHE_MEM: Optional[Dict[str, Dict[str, Dict]]] = None
_RUN_CACHE_PATH: Optional[Path] = None


def _is_balanced_reaction(rxn: str) -> bool:
    """Check strict atom (including implicit H) and formal charge balance on a dot-separated reaction SMILES."""
    if str(COMPLETERXN_SRC) not in sys.path and COMPLETERXN_SRC.exists():
        sys.path.insert(0, str(COMPLETERXN_SRC))
    try:
        from completerxn.balance import is_balanced_reaction as _ext_bal
        return bool(_ext_bal(rxn))
    except Exception:
        pass
    if not rxn or ">>" not in rxn:
        return False
    lhs, rhs = rxn.split(">>", 1)
    if ">" in lhs or ">" in rhs or not lhs or not rhs:
        return False

    def _side_counts(s: str) -> Optional[Tuple[Counter, int]]:
        atoms: Counter = Counter()
        q = 0
        for frag in s.split("."):
            if not frag:
                continue
            m = Chem.MolFromSmiles(frag)
            if m is None:
                return None
            q += sum(a.GetFormalCharge() for a in m.GetAtoms())
            mh = Chem.AddHs(m)
            for a in mh.GetAtoms():
                atoms[(a.GetAtomicNum(), a.GetIsotope())] += 1
        return atoms, q

    lc, rc = _side_counts(lhs), _side_counts(rhs)
    return lc is not None and rc is not None and lc == rc


def _valid_rxn_smiles(rxn: str) -> bool:
    if not rxn or ">>" not in rxn:
        return False
    parts = re.split(r"(?<!-)>", rxn.strip())
    if len(parts) != 3:
        return False
    lhs, mid, rhs = parts
    mols = [x for x in (lhs.split(".") + mid.split(".") + rhs.split(".")) if x]
    if not lhs or not rhs or not mols:
        return False
    return all(Chem.MolFromSmiles(m) is not None for m in mols)


def _reconstruct(original: str, diff: str) -> str:
    left = re.split(r"(?<!-)>", original)
    right = re.split(r"(?<!-)>", diff)
    if len(left) != 3 or len(right) != 3:
        return ""
    return ">".join(".".join(x for x in (a, b) if x) for a, b in zip(left, right))


def equation_to_reaction_smiles(eq: Optional[str]) -> str:
    """Convert an equation such as '2 C=C + O=O >> 2 CC=O' into dot-separated reaction SMILES.

    Matches the canonical stoichiometry expansion used by CompleteRXN.
    """
    if not eq:
        return ""
    s = str(eq)
    if ">>" not in s:
        return s
    sep = " >> " if " >> " in s else ">>"
    lhs, rhs = s.split(sep, 1)

    def _expand_side(side: str) -> str:
        parts = side.split(" + ") if " + " in side else side.split(".")
        tokens: List[str] = []
        for part in parts:
            part = part.strip()
            if not part:
                continue
            m = re.match(r"^(\d+)\s*(.*\S)$", part)
            if m:
                tokens.extend([m.group(2)] * int(m.group(1)))
            else:
                tokens.append(part)
        return ".".join(tokens)

    return f"{_expand_side(lhs)}>>{_expand_side(rhs)}"


def _canon_balanced_input(rxn: str) -> bool:
    if not rxn or ">>" not in rxn:
        return False
    lhs, rhs = rxn.split(">>", 1)
    if ">" in lhs or ">" in rhs:
        return False
    mols = [x for x in (lhs.split(".") + rhs.split(".")) if x]
    if not mols or any(Chem.MolFromSmiles(m) is None for m in mols):
        return False
    try:
        return bool(_is_balanced_reaction(rxn))
    except Exception:
        return False


def is_multicopy_reaction(rxn_smiles: str) -> bool:
    """True if any species on the reactant or product side has stoichiometric coefficient >= 2."""
    if not rxn_smiles or ">>" not in rxn_smiles:
        return False
    parts = re.split(r"(?<!-)>", rxn_smiles)
    if len(parts) != 3:
        return False
    lhs, _mid, rhs = parts
    for side in (lhs, rhs):
        counts: Counter = Counter()
        for tok in side.split("."):
            if not tok:
                continue
            m = Chem.MolFromSmiles(tok)
            key = Chem.MolToSmiles(m) if m is not None else tok
            counts[key] += 1
        if any(v >= 2 for v in counts.values()):
            return True
    return False


# ----------------------------------------------------------------------------- backend availability & caches

def set_run_cache_path(path: Optional[str | Path]) -> None:
    """Set the per-run JSON cache file (typically run_dir/tool_cache/completerxn_cache.json)."""
    global _RUN_CACHE_PATH, _DISK_CACHE_KEY, _DISK_CACHE_MEM
    with _CACHE_LOCK:
        _RUN_CACHE_PATH = Path(path) if path else None
        _DISK_CACHE_KEY = None
        _DISK_CACHE_MEM = None


def detect_crb_backend() -> Dict[str, Any]:
    """Check that the CRB checkpoint, translate script and Python packages are installed."""
    native_ok = (
        CRB_LOCAL_CKPT.is_file()
        and CRB_TRANSLATE_SCRIPT.is_file()
        and (CRB_PYDEPS / "torchtext").is_dir()
    )
    if native_ok:
        return {
            "ok": True,
            "backend": "native",
            "checkpoint": str(CRB_LOCAL_CKPT),
            "translate_script": str(CRB_TRANSLATE_SCRIPT),
        }
    return {
        "ok": False,
        "backend": None,
        "checkpoint": str(CRB_LOCAL_CKPT),
        "translate_script": str(CRB_TRANSLATE_SCRIPT),
        "error": (
            f"CRB checkpoint ({CRB_LOCAL_CKPT}) or its packages ({CRB_PYDEPS}) not found; "
            "run the installer with --completerxn."
        ),
    }


def _load_seed_maps() -> Dict[str, Dict[str, Dict]]:
    """Load the read-only seed caches in cache/completerxn_results once, if there are any."""
    global _SEED_MAPS
    with _CACHE_LOCK:
        if _SEED_MAPS is not None:
            return _SEED_MAPS
        maps: Dict[str, Dict[str, Dict]] = {m: {} for m in PAPER_EXTERNAL}
        files = {
            "CRB": RESULTS_DIR / "crb_our.json",
            "RB": RESULTS_DIR / "rb_our.json",
            "SynRBL_noRI": RESULTS_DIR / "synrbl_noRI_our.json",
            "SynRBL_RI": RESULTS_DIR / "synrbl_RI_our.json",
        }
        for name, path in files.items():
            if path.exists():
                try:
                    data = json.loads(path.read_text(encoding="utf-8"))
                    for rec in data.get("results", []):
                        maps[name][rec["input"]] = rec
                except Exception:
                    pass
        _SEED_MAPS = maps
        return _SEED_MAPS


def _cache_sig(eff: Optional[Path]):
    sh_mt = SHARED_CACHE_PATH.stat().st_mtime if SHARED_CACHE_PATH.exists() else None
    vp = versioned_cache_path()
    v_mt = vp.stat().st_mtime if vp.exists() else None
    ef_mt = eff.stat().st_mtime if (eff and eff != SHARED_CACHE_PATH and eff.exists()) else None
    return (str(eff) if eff else None, sh_mt, v_mt, ef_mt)


def _load_disk_cache(cache_path: Optional[Path] = None) -> Dict[str, Dict[str, Dict]]:
    global _DISK_CACHE_KEY, _DISK_CACHE_MEM
    eff = cache_path or _RUN_CACHE_PATH
    sig = _cache_sig(eff)
    with _CACHE_LOCK:
        if _DISK_CACHE_MEM is not None and _DISK_CACHE_KEY == sig:
            return {m: dict(v) for m, v in _DISK_CACHE_MEM.items()}
    maps: Dict[str, Dict[str, Dict]] = {m: dict(v) for m, v in _load_seed_maps().items()}
    paths = [SHARED_CACHE_PATH, versioned_cache_path()]
    if eff and eff not in paths:
        paths.append(eff)
    for p in paths:
        if p and p.exists():
            try:
                raw = json.loads(p.read_text(encoding="utf-8"))
                for m in PAPER_EXTERNAL:
                    for inp, rec in (raw.get(m) or {}).items():
                        maps[m][inp] = rec
            except Exception:
                pass
    with _CACHE_LOCK:
        _DISK_CACHE_KEY = sig
        _DISK_CACHE_MEM = {m: dict(v) for m, v in maps.items()}
    return maps


def _save_disk_cache(new_entries: Dict[str, Dict[str, Dict]], cache_path: Optional[Path] = None) -> None:
    """New results always go to the persistent shared cache for this tool version; the per-run
    file (if any) gets the same entries as a log of what this run computed."""
    targets = [versioned_cache_path()]
    run_path = cache_path or _RUN_CACHE_PATH
    if run_path is not None and run_path not in targets:
        targets.append(run_path)
    for target in targets:
        _save_one_cache(new_entries, target, cache_path)


def _save_one_cache(new_entries: Dict[str, Dict[str, Dict]], target: Path, cache_path: Optional[Path]) -> None:
    global _DISK_CACHE_KEY, _DISK_CACHE_MEM
    with _CACHE_LOCK:
        existing: Dict[str, Dict[str, Dict]] = {m: {} for m in PAPER_EXTERNAL}
        if target.exists():
            try:
                existing = json.loads(target.read_text(encoding="utf-8"))
            except Exception:
                existing = {m: {} for m in PAPER_EXTERNAL}
        for m in PAPER_EXTERNAL:
            existing.setdefault(m, {}).update(new_entries.get(m, {}))
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = str(target) + f".tmp{os.getpid()}"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(existing, f, indent=1)
        os.replace(tmp, target)
        if _DISK_CACHE_MEM is not None:
            for m in PAPER_EXTERNAL:
                _DISK_CACHE_MEM.setdefault(m, {}).update(new_entries.get(m, {}))
            _DISK_CACHE_KEY = _cache_sig(cache_path or _RUN_CACHE_PATH)


# ----------------------------------------------------------------------------- live external runners

_NATIVE_LOCK = threading.Lock()
_NATIVE_TRANSLATORS: Dict[str, Any] = {}
_SYNRBL_LOCK = threading.Lock()
_SYNRBL_PROC: Optional[subprocess.Popen] = None

_SYNRBL_WORKER_CODE = f"""
import json, os, sys
_proto_out = sys.stdout
sys.stdout = open(os.devnull, 'w')
sys.path.insert(0, {str(COMPLETERXN_SRC)!r})
sys.path.insert(0, {str(COMPLETERXN_REPO / 'models' / 'SynRBL')!r})
sys.path.insert(0, {str(COMPLETERXN_REPO)!r})
from rdkit import Chem, RDLogger
RDLogger.DisableLog('rdApp.*')
from completerxn.balance import is_balanced_reaction
from completerxn.predictors import SynRBLPredictor
from preprocess import remove_reagents_and_conditions
from data.Template_curated.reagent_identification_flower import identify_reagents

def valid_rxn(rxn):
    if not rxn or '>>' not in rxn:
        return False
    lhs, rhs = rxn.split('>>', 1)
    if '>' in lhs or '>' in rhs or not lhs.strip() or not rhs.strip():
        return False
    mols = [x for x in (lhs.split('.') + rhs.split('.')) if x]
    return bool(mols) and all(Chem.MolFromSmiles(m) is not None for m in mols)

def fmt(r, m_inp):
    if r is None:
        return {{'completion': m_inp, 'solved': False, 'balanced': False, 'confidence': None, 'solved_by': 'missing', 'error': 'synrbl_dropped'}}
    sr = str(r.get('solved', False)).lower() in ('true', '1')
    out_rxn = r.get('reaction') or m_inp
    vo = sr and valid_rxn(out_rxn)
    bal = bool(vo and is_balanced_reaction(out_rxn))
    conf = r.get('confidence')
    try:
        conf = float(conf) if conf is not None else None
        if conf != conf:
            conf = None
    except Exception:
        conf = None
    return {{'completion': out_rxn if vo else m_inp, 'solved': bool(vo), 'balanced': bool(bal), 'confidence': conf, 'solved_by': r.get('solved_by'), 'error': None if vo else (r.get('issue') or 'unsolved')}}

def run_one(model, batch):
    try:
        rows = model.model.rebalance([{{'id': i, 'reaction': rxn}} for i, rxn in enumerate(batch)], keep_extra=True)
        idx_map = {{int(r['id']): r for r in rows if r.get('id') is not None}}
        if len(idx_map) == len(batch) and set(idx_map) == set(range(len(batch))):
            return [fmt(idx_map[i], batch[i]) for i in range(len(batch))]
    except Exception:
        pass
    res = []
    for rxn in batch:
        try:
            rows1 = model.model.rebalance([{{'id': 0, 'reaction': rxn}}], keep_extra=True)
            res.append(fmt(rows1[0] if len(rows1) == 1 else None, rxn))
        except Exception as exc:
            d = fmt(None, rxn)
            d['error'] = f'synrbl_exception:{{type(exc).__name__}}'
            res.append(d)
    return res

model = SynRBLPredictor(n_jobs=1, use_default_reduction=True)
_proto_out.write(json.dumps({{'ready': True}}) + '\\n')
_proto_out.flush()

while True:
    raw = sys.stdin.readline()
    if not raw:
        break
    raw = raw.strip()
    if not raw:
        continue
    req = json.loads(raw)
    if req.get('cmd') == 'stop':
        break
    inputs = req['inputs']
    out = {{}}
    for mode in ('noRI', 'RI'):
        fed_map = {{}}
        res_list = []
        for i, rxn in enumerate(inputs):
            if not valid_rxn(rxn):
                res_list.append({{'input': rxn, 'method_input': rxn, 'completion': rxn, 'solved': False, 'balanced': False, 'confidence': None, 'solved_by': None, 'error': 'invalid_input_smiles', 'candidates': []}})
                continue
            mi = rxn
            if mode == 'RI':
                rw, _mv = identify_reagents(rxn)
                st = remove_reagents_and_conditions(rw)
                mi = st if valid_rxn(st) else rxn
            fed_map[i] = mi
            res_list.append({{'input': rxn, 'method_input': mi}})
        uniq = sorted(set(fed_map.values()))
        infos = dict(zip(uniq, run_one(model, uniq))) if uniq else {{}}
        for i, mi in fed_map.items():
            info = infos[mi]
            res_list[i].update(info)
            res_list[i]['candidates'] = [{{'rank': 1, 'reaction': info['completion'], 'confidence': info['confidence'], 'balanced': info['balanced']}}] if info['solved'] else []
        out[mode] = res_list
    _proto_out.write(json.dumps(out) + '\\n')
    _proto_out.flush()
"""


def _close_synrbl_worker() -> None:
    global _SYNRBL_PROC
    proc = _SYNRBL_PROC
    _SYNRBL_PROC = None
    if proc is not None and proc.poll() is None:
        try:
            proc.stdin.write(json.dumps({"cmd": "stop"}) + "\n")
            proc.stdin.flush()
            proc.wait(timeout=3)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass


atexit.register(_close_synrbl_worker)


def _get_synrbl_worker() -> subprocess.Popen:
    global _SYNRBL_PROC
    if _SYNRBL_PROC is not None and _SYNRBL_PROC.poll() is None:
        return _SYNRBL_PROC
    if not COMPLETERXN_VENV_PY.is_file():
        raise RuntimeError(f"SynRBL environment missing: {COMPLETERXN_VENV_PY}")
    proc = subprocess.Popen(
        [str(COMPLETERXN_VENV_PY), "-c", _SYNRBL_WORKER_CODE],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        bufsize=1,
    )
    ready_line = proc.stdout.readline().strip()
    if not ready_line:
        proc.kill()
        raise RuntimeError("SynRBL worker failed to initialize")
    _SYNRBL_PROC = proc
    return proc


def _get_native_translator(mode: str, beam_size: int = 5, n_best: int = 5):
    key = f"{mode}:{beam_size}:{n_best}"
    with _NATIVE_LOCK:
        if key in _NATIVE_TRANSLATORS:
            return _NATIVE_TRANSLATORS[key]
        if not CRB_LOCAL_CKPT.is_file() or not (CRB_PYDEPS / "torchtext").is_dir():
            raise RuntimeError(
                f"Local CRB runtime unavailable: checkpoint={CRB_LOCAL_CKPT.exists()}, pydeps={(CRB_PYDEPS / 'torchtext').exists()}"
            )
        for p in (str(CRB_PYDEPS), str(CRB_MODEL_DIR)):
            if p not in sys.path:
                sys.path.insert(0, p)
        import torch
        orig_load = torch.load
        def _compat_load(*args, **kwargs):
            kwargs.setdefault("weights_only", False)
            return orig_load(*args, **kwargs)
        torch.load = _compat_load
        try:
            import onmt.opts
            from onmt.translate.translator import build_translator
            parser = argparse.ArgumentParser()
            onmt.opts.translate_opts(parser)
            args = [
                "-model", str(CRB_LOCAL_CKPT),
                "-src", "dummy",
                "-output", "dummy",
                "-beam_size", str(beam_size),
                "-n_best", str(n_best),
                "-batch_size", "64",
                "-gpu", "-1",
                "-replace_unk",
                "-max_length", "200",
                "-fast",
                "-log_probs",
            ]
            if mode == "CRB":
                args += ["-constrained_atom_balance", "-constrained_charge_balance"]
            opt = parser.parse_args(args)
            buf_out, buf_lp = io.StringIO(), io.StringIO()
            tr = build_translator(opt, report_score=False, out_file=buf_out, log_probs_out_file=buf_lp)
            _NATIVE_TRANSLATORS[key] = tr
            return tr
        finally:
            torch.load = orig_load


def _is_oom(e: BaseException) -> bool:
    """out-of-memory from torch / OpenNMT / the allocator (CPU or GPU)."""
    if isinstance(e, MemoryError):
        return True
    name = type(e).__name__.lower()
    msg = str(e).lower()
    return "outofmemory" in name or "out of memory" in msg or "not enough memory" in msg or "can't allocate" in msg \
        or "cannot allocate" in msg or "defaultcpuallocator" in msg


def _default_max_batch() -> int:
    try:
        from rxnet.config import get
        return int(get("completerxn_batch.max_batch"))
    except Exception:
        return 32


def _translate_batched(translate_fn, tokenized: List[str], n_best: int, max_batch: int,
                       log=None) -> Tuple[List[Optional[List[str]]], List[Optional[List[float]]], List[str]]:
    """Translate in batches of at most `max_batch` inputs. A batch that runs out of memory is retried in
    halves down to single inputs; an input that fails alone is marked failed (None) instead of crashing the run.
    translate_fn(list_of_tokenized) -> (diffs, log_probs), each n_best per input.
    Returns per-input candidate diffs / log-probs (None = failed) and the error messages seen."""
    diffs: List[Optional[List[str]]] = [None] * len(tokenized)
    lps: List[Optional[List[float]]] = [None] * len(tokenized)
    errors: List[str] = []

    def run(lo: int, hi: int, size: int) -> None:
        start = lo
        while start < hi:
            end = min(hi, start + size)
            chunk = tokenized[start:end]
            try:
                d, l = translate_fn(chunk)
                if len(d) != len(chunk) * n_best or len(l) != len(chunk) * n_best:
                    raise RuntimeError(f"expected {len(chunk) * n_best} outputs, got diffs={len(d)} lps={len(l)}")
                for i in range(len(chunk)):
                    diffs[start + i] = d[i * n_best:(i + 1) * n_best]
                    lps[start + i] = l[i * n_best:(i + 1) * n_best]
            except Exception as e:  # noqa: BLE001  (OOM and other per-batch failures)
                if len(chunk) > 1:
                    if log:
                        log(f"CompleteRXN batch of {len(chunk)} failed ({type(e).__name__}); retrying in halves")
                    run(start, end, max(1, len(chunk) // 2))
                else:
                    errors.append(f"{type(e).__name__}: {str(e)[:160]}")
            start = end

    run(0, len(tokenized), max(1, int(max_batch)))
    return diffs, lps, errors


def _run_mt_native(inputs: List[str], *, mode: str, beam_size: int = 5, n_best: int = 5, batch_size: int = 64,
                   max_batch: Optional[int] = None) -> List[Dict]:
    """Run CRB or RB in-process via OpenNMT-py using the pinned checkpoint.
    Inputs are translated in bounded batches (`completerxn_batch.max_batch` in rxnet.yaml); a batch
    that fails (out of memory) is retried smaller, and only the inputs that still fail alone are marked
    `crb_failed`."""
    valid_idx: List[int] = []
    tokenized: List[str] = []
    errors: Dict[int, str] = {}
    for idx, rxn in enumerate(inputs):
        parts = re.split(r"(?<!-)>", rxn)
        if len(parts) != 3 or not _valid_rxn_smiles(rxn):
            errors[idx] = "invalid_input_smiles"
            continue
        tokens = TOKEN_RE.findall(rxn)
        if "".join(tokens) != rxn:
            errors[idx] = "untokenizable_input"
            continue
        valid_idx.append(idx)
        tokenized.append(" ".join(tokens))

    per_diffs: List[Optional[List[str]]] = []
    per_lps: List[Optional[List[float]]] = []
    if tokenized:
        tr = _get_native_translator(mode, beam_size=beam_size, n_best=n_best)

        def _translate(chunk: List[str]):
            with _NATIVE_LOCK:
                tr.out_file = io.StringIO()
                tr.log_probs_out_file = io.StringIO()
                tr.translate(src_data_iter=chunk, batch_size=min(batch_size, len(chunk)), attn_debug=False)
                d = ["".join(line.split()) for line in tr.out_file.getvalue().splitlines()]
                l = [float(line.strip()) for line in tr.log_probs_out_file.getvalue().splitlines()]
            return d, l

        per_diffs, per_lps, batch_errors = _translate_batched(
            _translate, tokenized, n_best, max_batch if max_batch is not None else _default_max_batch())
        for pos, orig_idx in enumerate(valid_idx):
            if per_diffs[pos] is None:
                errors[orig_idx] = "crb_failed: " + (batch_errors[0] if batch_errors else "translation failed")

    results: List[Optional[Dict]] = [None] * len(inputs)
    for idx, err in errors.items():
        rxn = inputs[idx]
        results[idx] = {
            "input": rxn, "completion": rxn, "solved": False, "balanced": False,
            "valid_smiles": False, "confidence": None, "log_prob": None, "error": err, "candidates": [],
        }

    for pos, orig_idx in enumerate(valid_idx):
        if per_diffs[pos] is None:
            continue   # crb_failed: recorded above as an error row
        rxn = inputs[orig_idx]
        cands = []
        for k in range(n_best):
            diff = per_diffs[pos][k]
            lp = per_lps[pos][k]
            comp_rxn = _reconstruct(rxn, diff)
            valid = bool(comp_rxn) and ("<unk>" not in diff) and _valid_rxn_smiles(comp_rxn)
            bal = bool(valid and _is_balanced_reaction(comp_rxn))
            cands.append({
                "rank": k + 1, "diff": diff, "reaction": comp_rxn if comp_rxn else rxn,
                "valid_smiles": valid, "balanced": bal, "log_prob": lp, "prob": math.exp(lp),
            })
        top = cands[0]
        results[orig_idx] = {
            "input": rxn,
            "completion": top["reaction"] if top["valid_smiles"] else rxn,
            "solved": bool(top["valid_smiles"]),
            "balanced": bool(top["balanced"]),
            "valid_smiles": bool(top["valid_smiles"]),
            "confidence": top["prob"],
            "log_prob": top["log_prob"],
            "error": None if top["valid_smiles"] else "invalid_predicted_smiles",
            "candidates": cands,
        }
    return [r for r in results if r is not None]


def _run_mt(inputs: List[str], *, mode: str) -> List[Dict]:
    if not inputs:
        return []
    info = detect_crb_backend()
    if not info["ok"]:
        raise RuntimeError(info["error"])
    return _run_mt_native(inputs, mode=mode)


def _run_synrbl_both(inputs: List[str]) -> Tuple[List[Dict], List[Dict]]:
    """Run SynRBL noRI and RI via persistent external/.venv_completerxn worker (synrbl==1.0.5)."""
    if not inputs:
        return [], []
    with _SYNRBL_LOCK:
        for attempt in range(2):
            proc = _get_synrbl_worker()
            try:
                proc.stdin.write(json.dumps({"inputs": inputs}) + "\n")
                proc.stdin.flush()
                line = proc.stdout.readline().strip()
                if not line:
                    raise RuntimeError("empty response from SynRBL worker")
                data = json.loads(line)
                return data["noRI"], data["RI"]
            except Exception:
                _close_synrbl_worker()
                if attempt == 1:
                    raise
    return [], []


# ----------------------------------------------------------------------------- scoring & signal logic

def _empty_rec(inp: str) -> Dict:
    return {"input": inp, "completion": None, "solved": False, "balanced": False, "confidence": None, "log_prob": None}


def evaluate_step_stoich(
    input_smiles: str,
    v32_admitted: bool,
    v32_final_smiles: Optional[str],
    method_records: Dict[str, Dict],
    p1_score: Optional[float] = None,
) -> Dict[str, Any]:
    """Compute CompleteRXN consensus categories, stoich_signal, and 0.40 score rule for one step."""
    v32_target = v32_final_smiles if v32_admitted else None

    ext_info: Dict[str, Dict[str, Any]] = {}
    any_unevaluated = False
    for m in PAPER_EXTERNAL:
        raw_rec = method_records.get(m)
        if raw_rec is None:
            any_unevaluated = True
        rec = raw_rec or _empty_rec(input_smiles)
        solved_raw = bool(rec.get("solved"))
        bal = bool(rec.get("balanced"))
        ok = bool(solved_raw and bal)
        comp = rec.get("completion") if ok else input_smiles
        agrees_v32 = bool(v32_admitted and ok and v32_target and reactions_equivalent(comp, v32_target))
        changed_rxn = bool(ok and not reactions_equivalent(comp, input_smiles))
        ext_info[m] = {
            "solved_raw": solved_raw,
            "balanced": bal,
            "ok": ok,
            "completion": rec.get("completion"),
            "confidence": rec.get("confidence"),
            "log_prob": rec.get("log_prob"),
            "agrees_v32": agrees_v32,
            "changed_rxn": changed_rxn,
        }

    crb = ext_info["CRB"]
    rb = ext_info["RB"]
    syn_no = ext_info["SynRBL_noRI"]
    syn_ri = ext_info["SynRBL_RI"]

    crb_syn_agree = bool(
        crb["ok"] and syn_no["ok"] and reactions_equivalent(crb["completion"], syn_no["completion"])
    )
    consensus_matches = bool(
        crb_syn_agree and v32_admitted and v32_target and reactions_equivalent(crb["completion"], v32_target)
    )
    contradicts = bool(crb_syn_agree and v32_admitted and not consensus_matches)

    ext_bal_non_adm = bool(crb_syn_agree and not v32_admitted)
    ext_bal_eq_input = bool(ext_bal_non_adm and reactions_equivalent(crb["completion"], input_smiles))
    ext_bal_added = bool(ext_bal_non_adm and not ext_bal_eq_input)
    if ext_bal_eq_input:
        ext_bal_kind = "equals_input"
    elif ext_bal_added:
        ext_bal_kind = "added_molecules"
    else:
        ext_bal_kind = "none"

    n_agree_v32_4 = sum(1 for m in PAPER_EXTERNAL if ext_info[m]["agrees_v32"])
    n_failed_4 = sum(1 for m in PAPER_EXTERNAL if not ext_info[m]["ok"])
    all_ext_failed = (not any_unevaluated) and (n_failed_4 == len(PAPER_EXTERNAL))

    if all_ext_failed:
        consensus_category = "ALL_EXTERNAL_FAILED"
    elif consensus_matches:
        consensus_category = "CONSENSUS_AGREES_V32"
    elif contradicts:
        consensus_category = "CONSENSUS_CONTRADICTS_V32"
    elif ext_bal_non_adm:
        consensus_category = "EXT_BALANCES_WHERE_V32_DID_NOT"
    elif crb["agrees_v32"] or syn_no["agrees_v32"]:
        consensus_category = "OURS_AGREES_WITH_ONE"
    elif n_agree_v32_4 > 0:
        consensus_category = "SUITE_PARTIAL_MATCH"
    else:
        consensus_category = "NO_CONSENSUS_OR_DIFFER"

    mc_rxn = v32_target if (v32_admitted and v32_target) else input_smiles
    multi_copy = is_multicopy_reaction(mc_rxn)

    if consensus_matches:
        stoich_signal = "confirmed"
    elif contradicts:
        stoich_signal = "contradicted"
    elif all_ext_failed and multi_copy:
        stoich_signal = "not_judged_multicopy"
    elif all_ext_failed and not multi_copy:
        stoich_signal = "all_failed"
    else:
        stoich_signal = "no_consensus"

    # Penalize contradicted steps and unit-coefficient all_failed steps (multi_copy all_failed is NOT penalized).
    score_without_crx = p1_score
    if p1_score is None:
        score_with_crx = None
    elif stoich_signal in ("contradicted", "all_failed"):
        score_with_crx = round(float(p1_score) * STOICH_PENALTY_MULTIPLIER, 4)
    else:
        score_with_crx = round(float(p1_score), 4)

    return {
        "crb_completion": crb["completion"],
        "crb_solved": crb["solved_raw"],
        "crb_balanced": crb["balanced"],
        "crb_ok": crb["ok"],
        "crb_log_prob": crb["log_prob"],
        "crb_agrees_v32": crb["agrees_v32"],
        "rb_completion": rb["completion"],
        "rb_solved": rb["solved_raw"],
        "rb_balanced": rb["balanced"],
        "rb_ok": rb["ok"],
        "rb_agrees_v32": rb["agrees_v32"],
        "synrbl_noRI_completion": syn_no["completion"],
        "synrbl_noRI_solved": syn_no["solved_raw"],
        "synrbl_noRI_balanced": syn_no["balanced"],
        "synrbl_noRI_ok": syn_no["ok"],
        "synrbl_noRI_agrees_v32": syn_no["agrees_v32"],
        "synrbl_RI_completion": syn_ri["completion"],
        "synrbl_RI_solved": syn_ri["solved_raw"],
        "synrbl_RI_balanced": syn_ri["balanced"],
        "synrbl_RI_ok": syn_ri["ok"],
        "synrbl_RI_agrees_v32": syn_ri["agrees_v32"],
        "consensus_category": consensus_category,
        "crb_synrbl_agree": crb_syn_agree,
        "consensus_matches": consensus_matches,
        "contradicts": contradicts,
        "ext_balances_where_v32_did_not": ext_bal_non_adm,
        "ext_balances_equals_input": ext_bal_eq_input,
        "ext_balances_added_molecules": ext_bal_added,
        "ext_balances_where_verifier_did_not": ext_bal_kind,
        "all_ext_failed": all_ext_failed,
        "multi_copy": multi_copy,
        "n_agree_v32_4": n_agree_v32_4,
        "n_failed_4": n_failed_4,
        "stoich_signal": stoich_signal,
        "score_without_crx": score_without_crx,
        "score_with_crx": score_with_crx,
    }


def _fetch_method_records(
    unique_inputs: List[str],
    *,
    cache_only: bool = False,
    cache_path: Optional[Path] = None,
) -> Tuple[Dict[str, Dict[str, Dict]], Dict[str, Any]]:
    maps = _load_disk_cache(cache_path)
    missing_mt = {m: [inp for inp in unique_inputs if inp not in maps[m]] for m in ("CRB", "RB")}
    missing_syn = sorted({
        inp for inp in unique_inputs
        if inp not in maps["SynRBL_noRI"] or inp not in maps["SynRBL_RI"]
    })

    timing = {"n_unique": len(unique_inputs), "n_uncached": len(set(missing_mt["CRB"]) | set(missing_mt["RB"]) | set(missing_syn)), "elapsed_s": 0.0}
    if not cache_only and (missing_mt["CRB"] or missing_mt["RB"] or missing_syn):
        t0 = time.perf_counter()
        new_entries: Dict[str, Dict[str, Dict]] = {m: {} for m in PAPER_EXTERNAL}
        with ThreadPoolExecutor(max_workers=3) as ex:
            fut_crb = ex.submit(_run_mt, missing_mt["CRB"], mode="CRB") if missing_mt["CRB"] else None
            fut_rb = ex.submit(_run_mt, missing_mt["RB"], mode="RB") if missing_mt["RB"] else None
            fut_syn = ex.submit(_run_synrbl_both, missing_syn) if missing_syn else None
            if fut_crb is not None:
                for rec in fut_crb.result():
                    maps["CRB"][rec["input"]] = rec
                    new_entries["CRB"][rec["input"]] = rec
            if fut_rb is not None:
                for rec in fut_rb.result():
                    maps["RB"][rec["input"]] = rec
                    new_entries["RB"][rec["input"]] = rec
            if fut_syn is not None:
                nori_res, ri_res = fut_syn.result()
                for rec in nori_res:
                    maps["SynRBL_noRI"][rec["input"]] = rec
                    new_entries["SynRBL_noRI"][rec["input"]] = rec
                for rec in ri_res:
                    maps["SynRBL_RI"][rec["input"]] = rec
                    new_entries["SynRBL_RI"][rec["input"]] = rec
        _save_disk_cache(new_entries, cache_path)
        timing["elapsed_s"] = round(time.perf_counter() - t0, 3)
    return maps, timing


def annotate_steps(
    props: List[Dict],
    *,
    completerxn: str = "on",
    cache_only: bool = False,
    cache_path: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """Annotate a list of verifier-checked proposals with CompleteRXN consensus fields and score rule."""
    if not props:
        return {"n_unique": 0, "n_uncached": 0, "elapsed_s": 0.0}

    for p in props:
        p["score_without_crx"] = p.get("confidence")

    if completerxn != "on":
        for p in props:
            p["score_with_crx"] = p.get("score_without_crx")
        return {"n_unique": 0, "n_uncached": 0, "elapsed_s": 0.0, "completerxn": completerxn}

    inputs_per_row: List[str] = []
    finals_per_row: List[Optional[str]] = []
    adms_per_row: List[bool] = []
    for p in props:
        orig_raw = p.get("rxn_original") or p.get("rxn") or ""
        inp = equation_to_reaction_smiles(orig_raw)
        adm = p.get("status") in ADMITTED
        fin = equation_to_reaction_smiles(p.get("balanced_eq") or p.get("rxn") or orig_raw) if adm else None
        inputs_per_row.append(inp)
        finals_per_row.append(fin)
        adms_per_row.append(adm)

    uniq_inputs = sorted({x for x in inputs_per_row if x})
    cpath = Path(cache_path) if cache_path else None
    maps, timing = _fetch_method_records(uniq_inputs, cache_only=cache_only, cache_path=cpath)

    for p, inp, adm, fin in zip(props, inputs_per_row, adms_per_row, finals_per_row):
        row_methods = {m: maps[m].get(inp) for m in PAPER_EXTERNAL}
        res = evaluate_step_stoich(
            input_smiles=inp,
            v32_admitted=adm,
            v32_final_smiles=fin,
            method_records=row_methods,
            p1_score=p.get("score_without_crx"),
        )
        p.update(res)
        if res["score_with_crx"] is not None:
            p["confidence"] = res["score_with_crx"]
    return timing


# ----------------------------------------------------------------------------- CompleteRXN stoichiometric solver

_RADICALS_ALLOWED_FLAT = frozenset(
    Chem.MolToSmiles(Chem.MolFromSmiles(s), isomericSmiles=False)
    for s in ("O=O", "[N]=O", "O=[N][O]", "[O][N]=O")
    if Chem.MolFromSmiles(s) is not None
)

def _canon_flat(smi: str) -> Optional[str]:
    m = Chem.MolFromSmiles(smi.strip()) if smi else None
    if m is None:
        return None
    if "." in smi:
        frags = [Chem.MolToSmiles(Chem.MolFromSmiles(f), isomericSmiles=False)
                 for f in Chem.MolToSmiles(m, isomericSmiles=False).split(".") if f]
        return ".".join(sorted(frags))
    return Chem.MolToSmiles(m, isomericSmiles=False)

_ALLOWED_INORGANIC_COREACTANTS = frozenset(
    x for x in (
        _canon_flat(s) for s in (
            "O", "[H][H]", "O=O", "O=C=O", "[C-]#[O+]", "N", "N#N", "[N-]=[N+]=O",
            "Cl", "ClCl", "Br", "BrBr", "I", "II", "F", "OO",
            "O=[N+]([O-])O", "O=S(=O)(O)O", "O=S=O", "O=S(=O)=O",
            "C#N", "[N]=O", "O=[N][O]",
            "[Na+].[OH-]", "[K+].[OH-]", "[Na+].[Cl-]", "[K+].[Cl-]",
        )
    ) if x is not None
)

_GEM_HALOHYDRIN_SMARTS = Chem.MolFromSmarts("[CX4;!a]([OX2H1])[F,Cl,Br,I]")


def _has_forbidden_radical(smi: str) -> bool:
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return True
    flat = _canon_flat(smi)
    if flat in _RADICALS_ALLOWED_FLAT:
        return False
    return any(a.GetNumRadicalElectrons() > 0 for a in m.GetAtoms())


def _split_completion_sides(rxn: str) -> Optional[Tuple[List[str], List[str]]]:
    if not rxn or ">" not in rxn:
        return None
    parts = re.split(r"(?<!-)>", rxn.strip())
    if len(parts) != 3:
        return None
    lhs_s, _agents_s, rhs_s = parts
    l_tok = [x.strip() for x in lhs_s.split(".") if x.strip()]
    r_tok = [x.strip() for x in rhs_s.split(".") if x.strip()]
    if not l_tok or not r_tok:
        return None
    return l_tok, r_tok


def _default_pair_ions(species: List[str]) -> Tuple[Optional[List[str]], Optional[str]]:
    neutrals: List[str] = []
    pos: List[Tuple[int, str]] = []
    neg: List[Tuple[int, str]] = []
    for s in species:
        for frag in str(s or "").split("."):
            frag = frag.strip()
            if not frag:
                continue
            m = Chem.MolFromSmiles(frag)
            if m is None:
                return None, "smiles_unparsable"
            c = Chem.MolToSmiles(m)
            q = sum(a.GetFormalCharge() for a in m.GetAtoms())
            if q == 0:
                neutrals.append(c)
            elif q > 0:
                pos.append((q, c))
            else:
                neg.append((-q, c))
    pos.sort(key=lambda x: x[1])
    neg.sort(key=lambda x: x[1])
    paired: List[str] = []
    while pos and neg:
        cur_p, cur_n, qp_tot, qn_tot = [], [], 0, 0
        while pos or neg:
            if qp_tot <= qn_tot and pos:
                qp, cp = pos.pop(0)
                cur_p.append(cp)
                qp_tot += qp
            elif neg:
                qn, cn = neg.pop(0)
                cur_n.append(cn)
                qn_tot += qn
            else:
                break
            if qp_tot == qn_tot and qp_tot > 0:
                paired.append(".".join(sorted(cur_p + cur_n)))
                break
        else:
            if qp_tot != qn_tot:
                return None, "lone_ion"
    if pos or neg:
        return None, "lone_ion"
    return neutrals + paired, None


def _validate_completion_candidate(
    comp_rxn: str,
    orig_r_paired: List[str],
    orig_p_paired: List[str],
    tgt_can: str,
    *,
    has_o2_reac: bool = False,
    has_h2_reac: bool = False,
    has_oxidant_reac: bool = False,
    pair_ions_fn=None,
) -> Tuple[bool, Optional[Dict[str, Any]], str]:
    """Check physicality, atom/charge conservation, radical-freedom, and organic-reactant hygiene."""
    if not comp_rxn or "<unk>" in comp_rxn:
        return False, None, "invalid_or_unk"
    sides = _split_completion_sides(comp_rxn)
    if sides is None:
        return False, None, "bad_reaction_format"
    l_raw, r_raw = sides
    if any(_has_forbidden_radical(s) for s in l_raw + r_raw):
        return False, None, "radical_species"

    pair_fn = pair_ions_fn or _default_pair_ions
    l_paired, err_l = pair_fn(l_raw)
    if err_l or not l_paired:
        return False, None, err_l or "lone_ion_lhs"
    r_paired, err_r = pair_fn(r_raw)
    if err_r or not r_paired:
        return False, None, err_r or "lone_ion_rhs"

    flat_orig_r = Counter(_canon_flat(s) for s in orig_r_paired if _canon_flat(s))
    flat_orig_p = Counter(_canon_flat(s) for s in orig_p_paired if _canon_flat(s))
    flat_l = Counter(_canon_flat(s) for s in l_paired if _canon_flat(s))

    # Preserve input reactants and never invent new organic substrates on LHS
    if any(flat_l[k] < v for k, v in flat_orig_r.items()):
        return False, None, "dropped_input_reactant"
    added_r_flat = flat_l - flat_orig_r
    for smi in added_r_flat:
        if smi not in _ALLOWED_INORGANIC_COREACTANTS:
            return False, None, f"added_organic_reactant:{smi}"

    # Cancel identical non-target spectators
    lc = Counter(l_paired)
    rc = Counter(r_paired)
    for smi in list(set(lc) & set(rc)):
        if smi == tgt_can:
            continue
        k = min(lc[smi], rc[smi])
        if k > 0:
            lc[smi] -= k
            rc[smi] -= k
            if lc[smi] == 0:
                del lc[smi]
            if rc[smi] == 0:
                del rc[smi]

    if not lc or not rc or rc.get(tgt_can, 0) <= 0:
        return False, None, "missing_target"
    if lc.get(tgt_can, 0) > 0:
        return False, None, "target_in_reactants"
    if lc == rc:
        return False, None, "identity_reaction"

    # Never duplicate an input reactant onto the product side or add unstable gem-halohydrin byproducts
    net_added_p_flat = Counter(_canon_flat(s) for s in rc for _ in range(rc[s])) - flat_orig_p
    if any(k in flat_orig_r for k in net_added_p_flat):
        return False, None, "fabricated_spectator_on_rhs"
    for s in net_added_p_flat:
        m = Chem.MolFromSmiles(s)
        if m is not None and _GEM_HALOHYDRIN_SMARTS is not None and m.HasSubstructMatch(_GEM_HALOHYDRIN_SMARTS):
            return False, None, f"unstable_gem_halohydrin:{s}"

    # Strict atom (incl. implicit H) + formal charge balance on net reaction
    net_lhs_smi = ".".join(s for s, c in sorted(lc.items()) for _ in range(c))
    net_rhs_smi = ".".join(s for s, c in sorted(rc.items()) for _ in range(c))
    net_rxn_smi = f"{net_lhs_smi}>>{net_rhs_smi}"
    if not _is_balanced_reaction(net_rxn_smi):
        return False, None, "unbalanced_after_parse"

    # Redox sanity on completed reaction
    o2_c = _canon_flat("O=O")
    h2_c = _canon_flat("[H][H]")
    nh3_c = _canon_flat("N")
    net_l_flat = {_canon_flat(s) for s in lc}
    net_r_flat = {_canon_flat(s) for s in rc}
    if (has_o2_reac or o2_c in net_l_flat) and h2_c in (net_l_flat | net_r_flat):
        return False, None, "redox_H2_with_O2"
    if (has_h2_reac or h2_c in net_l_flat) and o2_c in (net_l_flat | net_r_flat):
        return False, None, "redox_O2_with_H2"
    if has_oxidant_reac and nh3_c in net_r_flat:
        return False, None, "redox_NH3_with_oxidant"

    # Reduce stoichiometry by overall GCD
    from functools import reduce
    all_coefs = list(lc.values()) + list(rc.values())
    g = reduce(math.gcd, all_coefs) if all_coefs else 1
    if g > 1:
        lc = Counter({s: c // g for s, c in lc.items()})
        rc = Counter({s: c // g for s, c in rc.items()})

    # Order products cleanly: target first, then sorted coproducts
    orig_r_set = set(orig_r_paired)
    orig_p_set = set(orig_p_paired)
    r_species = [s for s in dict.fromkeys(orig_r_paired) if s in lc] + [s for s in sorted(lc) if s not in orig_r_paired]
    p_species = [tgt_can] + [s for s in sorted(rc) if s != tgt_can]
    added_r = [s for s in r_species if s not in orig_r_set and _canon_flat(s) not in flat_orig_r]
    added_p = [s for s in p_species if s != tgt_can and s not in orig_p_set and _canon_flat(s) not in flat_orig_p]

    return True, {
        "r_coef": {s: lc[s] for s in r_species},
        "p_coef": {s: rc[s] for s in p_species},
        "r_species": r_species,
        "p_species": p_species,
        "coreactants": added_r,
        "byproducts": added_p,
        "net_rxn": f"{'.'.join(s for s in r_species for _ in range(lc[s]))}>>{'.'.join(s for s in p_species for _ in range(rc[s]))}",
    }, "ok"


def prefetch_completerxn(
    reactions: List[str],
    *,
    cache_only: bool = False,
    cache_path: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """Batch-run CRB, RB, SynRBL_noRI, and SynRBL_RI in parallel on uncached inputs."""
    uniq = sorted({x for x in reactions if x and ">>" in x})
    if not uniq:
        return {"n_unique": 0, "n_uncached": 0, "elapsed_s": 0.0}
    cpath = Path(cache_path) if cache_path else None
    _, timing = _fetch_method_records(uniq, cache_only=cache_only, cache_path=cpath)
    return timing


def _submol_ring_smiles(km: Chem.Mol, atom_set: Set[int]) -> str:
    """Canonical non-isomeric SMILES for a ring system extracted from a kekulized copy."""
    keep = set(atom_set)
    for idx in list(atom_set):
        a = km.GetAtomWithIdx(idx)
        for nb in a.GetNeighbors():
            nidx = nb.GetIdx()
            if nidx in keep:
                continue
            b = km.GetBondBetweenAtoms(idx, nidx)
            if (
                b is not None
                and b.GetBondType() == Chem.BondType.DOUBLE
                and nb.GetAtomicNum() in (7, 8, 16)
                and nb.GetDegree() == 1
            ):
                keep.add(nidx)

    lost_single: Dict[int, int] = {}
    for idx in atom_set:
        a = km.GetAtomWithIdx(idx)
        cnt = 0
        for nb in a.GetNeighbors():
            if nb.GetIdx() not in keep:
                b = km.GetBondBetweenAtoms(idx, nb.GetIdx())
                if b is not None and b.GetBondType() == Chem.BondType.SINGLE:
                    cnt += 1
        if cnt:
            lost_single[idx] = cnt

    old_to_new: Dict[int, int] = {}
    ni = 0
    for idx in range(km.GetNumAtoms()):
        if idx in keep:
            old_to_new[idx] = ni
            ni += 1

    rw = Chem.RWMol(km)
    for idx in sorted(set(range(km.GetNumAtoms())) - keep, reverse=True):
        rw.RemoveAtom(idx)

    for old_idx, new_idx in old_to_new.items():
        a = rw.GetAtomWithIdx(new_idx)
        orig_hs = km.GetAtomWithIdx(old_idx).GetTotalNumHs()
        a.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
        a.SetNoImplicit(False)
        a.SetNumExplicitHs(0)
        a.SetNumRadicalElectrons(0)
        a.SetAtomMapNum(0)
        a.SetIsotope(0)
        q = a.GetFormalCharge()
        if q > 0 and a.GetAtomicNum() in (7, 8, 15, 16):
            dec = lost_single.get(old_idx, 0) + orig_hs
            if dec > 0:
                a.SetFormalCharge(max(0, q - dec))
        elif q < 0 and a.GetAtomicNum() in (7, 8, 16):
            a.SetFormalCharge(0)

    sub = rw.GetMol()
    try:
        Chem.SanitizeMol(sub)
    except Exception:
        pass
    return Chem.MolToSmiles(sub, isomericSmiles=False)


def _extract_aromatic_subring_smiles(mol: Chem.Mol, ring_atoms: Tuple[int, ...]) -> Optional[str]:
    """Deterministically extract an intact aromatic SSSR subring (e.g. benzene from phthalimide)."""
    if not all(mol.GetAtomWithIdx(i).GetIsAromatic() for i in ring_atoms):
        return None
    keep = set(ring_atoms)
    for idx in list(ring_atoms):
        a = mol.GetAtomWithIdx(idx)
        for nb in a.GetNeighbors():
            nidx = nb.GetIdx()
            if nidx in keep:
                continue
            b = mol.GetBondBetweenAtoms(idx, nidx)
            if (
                b is not None
                and b.GetBondType() == Chem.BondType.DOUBLE
                and nb.GetAtomicNum() in (7, 8, 16)
                and nb.GetDegree() == 1
            ):
                keep.add(nidx)

    old_to_new: Dict[int, int] = {}
    ni = 0
    for idx in range(mol.GetNumAtoms()):
        if idx in keep:
            old_to_new[idx] = ni
            ni += 1

    rw = Chem.RWMol(mol)
    for idx in sorted(set(range(mol.GetNumAtoms())) - keep, reverse=True):
        rw.RemoveAtom(idx)

    for old_idx, new_idx in old_to_new.items():
        a = rw.GetAtomWithIdx(new_idx)
        orig_a = mol.GetAtomWithIdx(old_idx)
        a.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
        a.SetNoImplicit(False)
        a.SetNumExplicitHs(0)
        a.SetNumRadicalElectrons(0)
        a.SetAtomMapNum(0)
        a.SetIsotope(0)
        q = a.GetFormalCharge()
        if q > 0 and a.GetAtomicNum() in (7, 8, 15, 16):
            a.SetFormalCharge(0)
        elif q < 0 and a.GetAtomicNum() in (7, 8, 16):
            a.SetFormalCharge(0)
        if a.GetIsAromatic() and a.GetAtomicNum() == 7 and a.GetFormalCharge() == 0 and len(ring_atoms) == 5:
            if orig_a.GetTotalValence() == 3 and orig_a.GetDegree() + orig_a.GetTotalNumHs() == 3:
                a.SetNumExplicitHs(1)

    sub = rw.GetMol()
    try:
        Chem.SanitizeMol(sub)
        return Chem.MolToSmiles(sub, isomericSmiles=False)
    except Exception:
        return None


def _extract_ring_systems(smi: str, *, include_aromatic_subrings: bool = False) -> Set[str]:
    """Extract canonical SMILES of connected ring systems (preserving atom types, bond orders,
    aromaticity, and exocyclic =O/=S/=N on ring atoms; stripping acyclic linkers and substituents).
    """
    out: Set[str] = set()
    for frag in str(smi or "").split("."):
        frag = frag.strip()
        if not frag:
            continue
        mol = Chem.MolFromSmiles(frag)
        if mol is None:
            continue
        atom_rings = mol.GetRingInfo().AtomRings()
        if not atom_rings:
            continue
        km = Chem.Mol(mol)
        try:
            Chem.Kekulize(km, clearAromaticFlags=True)
        except Exception:
            km = Chem.Mol(mol)
        systems: List[Set[int]] = []
        for r in atom_rings:
            rset = set(r)
            merged = [rset]
            rest = []
            for s in systems:
                if s & rset:
                    merged.append(s)
                else:
                    rest.append(s)
            systems = rest + [set().union(*merged)]
        for sys_atoms in systems:
            out.add(_submol_ring_smiles(km, sys_atoms))
        if include_aromatic_subrings and len(atom_rings) > 1:
            for r in atom_rings:
                sr = _extract_aromatic_subring_smiles(mol, r)
                if sr:
                    out.add(sr)
    return out


def _crb_invents_new_ring(orig_r_paired: List[str], byproducts: List[str]) -> Optional[str]:
    """Return a downgrade reason if any newly added RHS byproduct contains a ring system that did
    not already exist in the input reactants; return None for acyclic byproducts or cleaved rings
    whose ring system already existed in an input reactant.
    """
    if not byproducts:
        return None
    reac_rings: Set[str] = set()
    for r_smi in orig_r_paired:
        reac_rings.update(_extract_ring_systems(r_smi, include_aromatic_subrings=True))

    invented: List[str] = []
    for bp_smi in byproducts:
        bp_rings = _extract_ring_systems(bp_smi, include_aromatic_subrings=False)
        if not bp_rings:
            continue
        missing = sorted(bp_rings - reac_rings)
        if missing:
            invented.append(f"{bp_smi}[{','.join(missing)}]")
    if invented:
        return "crb_alone_invented_new_ring:" + ";".join(invented)
    return None


def resolve_completerxn_for_verifier(
    orig_r_paired: List[str],
    orig_p_paired: List[str],
    tgt_can: str,
    *,
    raw_rxn_input: Optional[str] = None,
    cache_only: bool = False,
    cache_path: Optional[str | Path] = None,
    has_o2_reac: bool = False,
    has_h2_reac: bool = False,
    has_oxidant_reac: bool = False,
    pair_ions_fn=None,
) -> Dict[str, Any]:
    """Run CompleteRXN suite (CRB, RB, SynRBL_noRI, SynRBL_RI) as verifier stoichiometric solver.

    Returns dict with `decision` in:
      - 'admit_consensus': >= 2 agreeing methods including at least one of ('CRB', 'RB')
      - 'admit_crb': CRB alone produced a physically valid, balanced, radical-free completion
      - 'admit_completerxn': RB, SynRBL_noRI, or SynRBL_RI produced a physically valid,
        balanced, radical-free completion
      - 'none': no physically valid balanced completion

    Source: Vogel, Noordsij, Pidko, Weber, "CompleteRXN: Toward Completing Open Chemical Reaction Databases",
    NeurIPS 39 (2026), arXiv:2605.00222; code: CompleteRxn-Benchmarking, commit ff7f303.
    The paper benchmarks RB, CRB and SynRBL and reports CRB-SynRBL agreement: when both give a balanced completion
    and agree, it matches the reference in 99.5-99.9 % of cases (results/additional/consensus_audit/
    agreement_summary.csv). The paper does not prescribe an admission rule for a downstream tool; "consensus or
    CRB alone" is the rule rxnet uses.
    """
    can_inp = f"{'.'.join(orig_r_paired)}>>{'.'.join(orig_p_paired)}"
    raw_inp = equation_to_reaction_smiles(raw_rxn_input) if raw_rxn_input else can_inp
    query_inp = raw_inp or can_inp

    cpath = Path(cache_path) if cache_path else None
    maps, _ = _fetch_method_records([query_inp], cache_only=cache_only, cache_path=cpath)
    rec_map = {m: maps[m].get(query_inp) for m in PAPER_EXTERNAL}
    if all(v is None for v in rec_map.values()) and can_inp != query_inp:
        maps2, _ = _fetch_method_records([can_inp], cache_only=cache_only, cache_path=cpath)
        rec_map = {m: maps2[m].get(can_inp) for m in PAPER_EXTERNAL}

    valid: Dict[str, Tuple[str, Dict[str, Any]]] = {}
    rejected_reasons: Dict[str, str] = {}
    for m in PAPER_EXTERNAL:
        rec = rec_map.get(m)
        if not rec or not (rec.get("solved") and rec.get("balanced") and rec.get("completion")):
            rejected_reasons[m] = (rec or {}).get("error") or "unsolved_or_unbalanced"
            continue
        ok, info, msg = _validate_completion_candidate(
            rec["completion"],
            orig_r_paired,
            orig_p_paired,
            tgt_can,
            has_o2_reac=has_o2_reac,
            has_h2_reac=has_h2_reac,
            has_oxidant_reac=has_oxidant_reac,
            pair_ions_fn=pair_ions_fn,
        )
        if ok and info is not None:
            valid[m] = (info["net_rxn"], info)
        else:
            rejected_reasons[m] = msg

    # Cluster valid completions by equivalence
    clusters: List[List[Tuple[str, str, Dict[str, Any]]]] = []
    for m in PAPER_EXTERNAL:
        if m not in valid:
            continue
        net_rxn, info = valid[m]
        placed = False
        for cl in clusters:
            if reactions_equivalent(net_rxn, cl[0][1]):
                cl.append((m, net_rxn, info))
                placed = True
                break
        if not placed:
            clusters.append([(m, net_rxn, info)])

    # Quorum (a): >= 2 agreeing methods where at least one is CRB or RB
    cross_clusters = [
        cl for cl in clusters
        if len(cl) >= 2 and any(m in ("CRB", "RB") for m, _, _ in cl)
    ]
    if cross_clusters:
        cross_clusters.sort(
            key=lambda cl: (
                -len(cl),
                0 if any(m == "CRB" for m, _, _ in cl) else 1,
                0 if any(m == "RB" for m, _, _ in cl) else 1,
            )
        )
        best_cl = cross_clusters[0]
        prio = {"CRB": 0, "RB": 1, "SynRBL_noRI": 2, "SynRBL_RI": 3}
        best_cl_sorted = sorted(best_cl, key=lambda x: prio.get(x[0], 9))
        rep_m, rep_rxn, rep_info = best_cl_sorted[0]
        return {
            "decision": "admit_consensus",
            "methods": [m for m, _, _ in best_cl],
            "representative": rep_m,
            "info": rep_info,
            "rejected_reasons": rejected_reasons,
        }

    # Quorum (b): CRB alone valid
    if "CRB" in valid:
        _, info = valid["CRB"]
        return {
            "decision": "admit_crb",
            "methods": ["CRB"],
            "representative": "CRB",
            "info": info,
            "rejected_reasons": rejected_reasons,
        }

    # Quorum (c): RB, SynRBL_noRI, or SynRBL_RI valid
    remaining_order = [m for m in ("RB", "SynRBL_noRI", "SynRBL_RI") if m in valid]
    if remaining_order:
        rep_m = remaining_order[0]
        _, info = valid[rep_m]
        return {
            "decision": "admit_completerxn",
            "methods": remaining_order,
            "representative": rep_m,
            "info": info,
            "rejected_reasons": rejected_reasons,
        }

    return {
        "decision": "none",
        "methods": [],
        "representative": None,
        "info": None,
        "rejected_reasons": rejected_reasons,
    }
