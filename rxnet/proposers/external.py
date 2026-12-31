"""Cached proposers for the external retrosynthesis models.

Provides thread-safe persistent subprocess workers, JSON caching, strict hygiene
filters, and parallel cache warm-up across:
  - IBM RXN (local rxn-sandbox via HTTP :8001 or persistent ibmrxn_worker.py)
  - Syntheseus RetroChimeraDeNovo (persistent retrochimera_worker.py)
  - ReactionT5v2-retrosynthesis (in-process HuggingFace Seq2Seq, graceful offline fallback)
  - DORAnet (via rxnet.proposers.hints.propose_doranet)
"""
from __future__ import annotations

import atexit
import json
import math
import os
import subprocess
import sys
import threading
import urllib.error
import urllib.request
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional

from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

_HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(_HERE))
ROOT = os.path.dirname(REPO_ROOT)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from rxnet.chem import REAGENTS, canon  # noqa: E402

CACHE_DIR = os.path.join(REPO_ROOT, "cache")
IBMRXN_CACHE = os.path.join(CACHE_DIR, "ibmrxn_retro.json")
RETROCHIMERA_CACHE = os.path.join(CACHE_DIR, "retrochimera_retro.json")
REACTIONT5_CACHE = os.path.join(CACHE_DIR, "reactiont5_retro.json")

def _default_python(env_key: str, *candidates: str) -> str:
    val = os.environ.get(env_key)
    if val:
        return val
    for c in candidates:
        if os.path.isfile(c):
            return c
    return candidates[0]


IBMRXN_PYTHON = _default_python(
    "RXNET_IBMRXN_PYTHON",
    os.path.join(REPO_ROOT, "external", "rxn-sandbox", ".venv", "Scripts", "python.exe"),
    os.path.join(REPO_ROOT, "external", "rxn-sandbox", ".venv", "bin", "python"),
)
IBMRXN_SERVER_URL = os.environ.get("RXNET_IBMRXN_URL", "http://127.0.0.1:8001").rstrip("/")
RETROCHIMERA_PYTHON = _default_python(
    "RXNET_RETROCHIMERA_PYTHON",
    os.path.join(REPO_ROOT, "external", ".venv_retrochimera", "Scripts", "python.exe"),
    os.path.join(REPO_ROOT, "external", ".venv_retrochimera", "bin", "python"),
)

# True aprotic/halogenated solvents only; never strip methanol ("CO"), which is a feedstock.
_INERT_SOLVENT_SMILES = (
    "ClCCl",      # DCM
    "C1CCOC1",    # THF
    "CN(C)C=O",   # DMF
    "CS(C)=O",    # DMSO
    "CC#N",       # MeCN
    "CCOCC",      # Et2O
    "Cc1ccccc1",  # toluene
)
_INERT_SOLVENTS = {s for s in (canon(x) for x in _INERT_SOLVENT_SMILES) if s}

_CACHE_LOCKS: Dict[str, threading.Lock] = {}
_CACHE_LOCKS_GUARD = threading.Lock()
_LOGGED_MESSAGES: set = set()
_LOG_LOCK = threading.Lock()


def _log_once(key: str, msg: str) -> None:
    with _LOG_LOCK:
        if key in _LOGGED_MESSAGES:
            return
        _LOGGED_MESSAGES.add(key)
    print(msg, flush=True)


def _cache_lock(path: str) -> threading.Lock:
    norm = os.path.abspath(path)
    with _CACHE_LOCKS_GUARD:
        if norm not in _CACHE_LOCKS:
            _CACHE_LOCKS[norm] = threading.Lock()
        return _CACHE_LOCKS[norm]


def _read_cache(path: str) -> Dict[str, Any]:
    with _cache_lock(path):
        if not os.path.exists(path):
            return {}
        try:
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}


def _update_cache(path: str, updates: Dict[str, Any]) -> None:
    if not updates:
        return
    with _cache_lock(path):
        data: Dict[str, Any] = {}
        if os.path.exists(path):
            try:
                with open(path, encoding="utf-8") as f:
                    loaded = json.load(f)
                if isinstance(loaded, dict):
                    data = loaded
            except Exception:
                data = {}
        data.update(updates)
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        tmp = f"{path}.tmp.{os.getpid()}.{threading.get_ident()}"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=1)
        os.replace(tmp, path)


def _target_smiles(t: Any) -> Optional[str]:
    raw = t.get("smiles") if isinstance(t, dict) else t
    return canon(str(raw)) if raw else None


def _heavy(smi: str) -> int:
    m = Chem.MolFromSmiles(smi) if smi else None
    return m.GetNumHeavyAtoms() if m is not None else 0


def _has_carbon(smi: str) -> bool:
    m = Chem.MolFromSmiles(smi) if smi else None
    return any(a.GetSymbol() == "C" for a in m.GetAtoms()) if m is not None else False


def _stock_proximity(precursors: List[str], stock: Any) -> float:
    """Share of precursors that are bought feedstocks, co-reagents, or small (<= 4 heavy atoms)."""
    if not precursors:
        return 0.0
    ok = 0
    for p in precursors:
        if p in REAGENTS or (stock is not None and p in stock) or _heavy(p) <= 4:
            ok += 1
    return ok / len(precursors)


def _canon_fragments(raw_list: Any) -> Optional[List[str]]:
    if isinstance(raw_list, str):
        parts = [raw_list]
    elif isinstance(raw_list, (list, tuple)):
        parts = list(raw_list)
    else:
        return None
    out: List[str] = []
    for item in parts:
        for frag in str(item).split("."):
            frag = frag.strip()
            if not frag:
                continue
            c = canon(frag)
            if c is None:
                return None
            out.append(c)
    return out or None


class _JsonLineWorker:
    """Thread-safe persistent stdin/stdout JSON-lines worker subprocess."""

    # the first request after a (re)start also loads the model, which can take minutes on a CPU
    STARTUP_TIMEOUT = 900.0
    MAX_FAILURES = 2   # after this many failed requests the worker is given up for the rest of the run

    def __init__(self, python_exe: str, script_path: str, name: str, timeout: float = 120.0):
        self.python_exe = python_exe
        self.script_path = script_path
        self.name = name
        self.timeout = timeout
        self._lock = threading.Lock()
        self._proc: Optional[subprocess.Popen] = None
        self._stderr_tail: deque = deque(maxlen=40)
        self._fresh = False
        self._failures = 0
        atexit.register(self.close)

    def _drain_stderr(self, proc: subprocess.Popen) -> None:
        if not proc.stderr:
            return
        try:
            for line in proc.stderr:
                self._stderr_tail.append(line.rstrip("\r\n"))
        except Exception:
            pass

    def _start_locked(self) -> subprocess.Popen:
        if not os.path.exists(self.python_exe):
            raise FileNotFoundError(f"{self.name} Python not found: {self.python_exe}")
        if not os.path.exists(self.script_path):
            raise FileNotFoundError(f"{self.name} worker script not found: {self.script_path}")
        self._stderr_tail.clear()
        proc = subprocess.Popen(
            [self.python_exe, self.script_path],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            bufsize=1,
        )
        threading.Thread(target=self._drain_stderr, args=(proc,), daemon=True).start()
        self._proc = proc
        return proc

    def _readline_with_timeout(self, proc: subprocess.Popen, timeout: float) -> str:
        box: Dict[str, Any] = {}

        def _reader() -> None:
            try:
                box["line"] = proc.stdout.readline() if proc.stdout else ""
            except Exception as exc:
                box["err"] = exc

        th = threading.Thread(target=_reader, daemon=True)
        th.start()
        th.join(timeout)
        if th.is_alive():
            raise TimeoutError(f"{self.name} worker timed out after {timeout:.0f}s")
        if "err" in box:
            raise RuntimeError(f"{self.name} worker read failed: {box['err']}")
        return str(box.get("line") or "")

    def request(self, payload: Dict[str, Any], timeout: Optional[float] = None) -> Dict[str, Any]:
        eff_timeout = self.timeout if timeout is None else timeout
        with self._lock:
            if self._failures >= self.MAX_FAILURES:
                raise RuntimeError(f"{self.name} worker gave up after {self._failures} failures in this run")
            if self._proc is None or self._proc.poll() is not None:
                self._start_locked()
                self._fresh = True
            assert self._proc is not None and self._proc.stdin is not None
            if self._fresh:
                eff_timeout = max(eff_timeout, self.STARTUP_TIMEOUT)
            try:
                self._proc.stdin.write(json.dumps(payload) + "\n")
                self._proc.stdin.flush()
                line = self._readline_with_timeout(self._proc, eff_timeout)
            except Exception:
                self._failures += 1
                self._kill_locked()
                raise
            if not line:
                self._failures += 1
                stderr_tail = "\n".join(self._stderr_tail)[-400:]
                self._kill_locked()
                raise RuntimeError(f"{self.name} worker exited unexpectedly: {stderr_tail.strip()}")
            self._fresh = False
            return json.loads(line)

    def _kill_locked(self) -> None:
        if self._proc is not None:
            try:
                self._proc.kill()
                self._proc.wait(timeout=2)
            except Exception:
                pass
            self._proc = None

    def close(self) -> None:
        with self._lock:
            if self._proc is not None:
                try:
                    if self._proc.stdin:
                        self._proc.stdin.close()
                    self._proc.wait(timeout=2)
                except Exception:
                    self._kill_locked()
                self._proc = None


# ----------------------------------------------------------------------------- IBM RXN (rxn-sandbox)

_IBMRXN_WORKER: Optional[_JsonLineWorker] = None
_IBMRXN_WORKER_LOCK = threading.Lock()


def _get_ibmrxn_worker() -> _JsonLineWorker:
    global _IBMRXN_WORKER
    with _IBMRXN_WORKER_LOCK:
        if _IBMRXN_WORKER is None:
            _IBMRXN_WORKER = _JsonLineWorker(
                IBMRXN_PYTHON,
                os.path.join(_HERE, "ibmrxn_worker.py"),
                name="IBM RXN",
                timeout=300.0,
            )
        return _IBMRXN_WORKER


def _ibmrxn_http_available() -> bool:
    try:
        req = urllib.request.Request(f"{IBMRXN_SERVER_URL}/health", method="GET")
        with urllib.request.urlopen(req, timeout=1.0) as resp:
            return resp.status == 200
    except Exception:
        return False


def _query_ibmrxn_raw(tgt: str, topn: int = 10) -> List[Dict[str, Any]]:
    if _ibmrxn_http_available():
        try:
            body = json.dumps({"product": tgt, "num_beams": max(10, topn), "topn": max(1, topn)}).encode("utf-8")
            req = urllib.request.Request(
                f"{IBMRXN_SERVER_URL}/retro_prediction",
                data=body,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=180.0) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            if data.get("status") == "success":
                out = []
                for item in data.get("result") or []:
                    raw_r = item.get("reactants", "")
                    r_list = [x.strip() for x in raw_r.split(".") if x.strip()] if isinstance(raw_r, str) else list(raw_r or [])
                    out.append({"reactants": r_list, "confidence": float(item.get("confidence", 0.0) or 0.0)})
                return out
        except Exception as exc:
            _log_once("ibmrxn_http_err", f"  [IBM RXN HTTP error, falling back to worker: {exc!r}]")

    worker = _get_ibmrxn_worker()
    resp = worker.request({"smiles": tgt, "topn": max(10, topn)}, timeout=300.0)
    if not resp.get("ok"):
        raise RuntimeError(resp.get("error") or "unknown ibmrxn worker error")
    return list(resp.get("predictions") or [])


def filter_ibmrxn_predictions(
    tgt: str,
    raw_preds: List[Dict[str, Any]],
    k: Optional[int] = 5,
    stock: Any = None,
) -> List[Dict[str, Any]]:
    """Strict hygiene + stock-proximity reranking for rxn-sandbox retrosynthesis predictions.

    - Canonicalizes reactants with `rxnet.chem.canon`.
    - Drops predictions with unparsable SMILES, target in reactants, or >=3 identical
      species (5x-salt garbage).
    - Flags predictions with `max_heavy > 2 * heavy(tgt) + 8` as `oversized=True` (prioritized
      after normal proposals and skipped from paid LLM debate downstream) instead of dropping.
    - Strips common inert aprotic/halogenated solvents (never methanol `CO`), keeping
      a solvent if stripping it would remove the sole carbon source for a carbon target.
    - Reranks candidates by `0.5 * model_confidence + 0.5 * stock_proximity` (normal first,
      then oversized) and keeps top `k`.
    """
    tgt_can = canon(tgt)
    if not tgt_can:
        return []
    tgt_heavy = _heavy(tgt_can)
    tgt_has_c = _has_carbon(tgt_can)

    normal: List[Dict[str, Any]] = []
    oversized_list: List[Dict[str, Any]] = []
    seen = set()
    for orig_rank, item in enumerate(raw_preds or [], 1):
        raw_r = item.get("reactants") if isinstance(item, dict) else item
        reac = _canon_fragments(raw_r)
        if not reac:
            continue
        if tgt_can in reac:
            continue
        if any(cnt >= 3 for cnt in Counter(reac).values()):
            continue

        non_solvent = [r for r in reac if r not in _INERT_SOLVENTS]
        if non_solvent and (not tgt_has_c or any(_has_carbon(r) for r in non_solvent)):
            cleaned = non_solvent
        else:
            cleaned = reac

        if not cleaned or tgt_can in cleaned:
            continue
        if any(cnt >= 3 for cnt in Counter(cleaned).values()):
            continue

        is_oversized = max(_heavy(r) for r in cleaned) > 2 * tgt_heavy + 8
        key = tuple(sorted(cleaned))
        if key in seen:
            continue
        seen.add(key)
        conf = float(item.get("confidence", 0.0) or 0.0) if isinstance(item, dict) else 0.0
        model_sc = min(1.0, max(0.0, conf)) if conf > 0.0 else (1.0 / orig_rank)
        prox = _stock_proximity(cleaned, stock)
        rerank_score = 0.5 * model_sc + 0.5 * prox
        entry = {
            "reac": sorted(cleaned),
            "confidence": conf,
            "orig_rank": orig_rank,
            "proximity": round(prox, 3),
            "rerank_score": round(rerank_score, 4),
            "oversized": is_oversized,
        }
        if is_oversized:
            oversized_list.append(entry)
        else:
            normal.append(entry)
    normal.sort(key=lambda d: (-d["rerank_score"], d["orig_rank"]))
    oversized_list.sort(key=lambda d: (-d["rerank_score"], d["orig_rank"]))
    combined = normal + oversized_list
    return combined[:k] if k is not None else combined


def prefetch_ibmrxn(
    smiles_list: List[str],
    topn: int = 10,
    cache_path: Optional[str] = None,
    cache_only: bool = False,
) -> None:
    if cache_only:
        return
    cpath = cache_path or IBMRXN_CACHE
    cache = _read_cache(cpath)
    todo = [c for c in dict.fromkeys(canon(s) for s in smiles_list) if c and c not in cache]
    if not todo:
        return
    updates: Dict[str, Any] = {}
    for smi in todo:
        try:
            updates[smi] = _query_ibmrxn_raw(smi, topn=topn)
        except Exception as exc:
            _log_once("ibmrxn_unavail", f"  [IBM RXN unavailable (cached only): {exc!r}]")
            break
    if updates:
        _update_cache(cpath, updates)


def propose_ibmrxn(
    t: Any,
    k: Optional[int] = 5,
    mode: str = "on",
    cache_path: Optional[str] = None,
    cache_only: bool = False,
    stock: Any = None,
) -> List[Dict[str, Any]]:
    if str(mode or "on").strip().lower() == "off":
        return []
    tgt = _target_smiles(t)
    if not tgt:
        return []
    cpath = cache_path or IBMRXN_CACHE
    cache = _read_cache(cpath)
    if tgt in cache:
        raw_preds = cache[tgt]
    elif cache_only:
        return []
    else:
        try:
            topn = max(30, int(k) if k is not None else 30)
            raw_preds = _query_ibmrxn_raw(tgt, topn=topn)
        except Exception as exc:
            _log_once("ibmrxn_unavail", f"  [IBM RXN unavailable (cached only): {exc!r}]")
            return []
        _update_cache(cpath, {tgt: raw_preds})

    filtered = filter_ibmrxn_predictions(tgt, raw_preds, k=k, stock=stock)
    out: List[Dict[str, Any]] = []
    for rank, item in enumerate(filtered, 1):
        precs = item["reac"]
        is_over = bool(item.get("oversized"))
        row = {
            "rxn": ".".join(precs) + ">>" + tgt,
            "reac": precs,
            "prod": [tgt],
            "process": "IBM RXN (rxn-sandbox)",
            "proposal_id": f"RXN.{rank}",
            "rationale": f"rxn-sandbox rank {item['orig_rank']}",
            "rank": rank,
            "source": "ibmrxn",
            "oversized": is_over,
            "skip_debate": is_over,
        }
        if is_over:
            row["skip_debate_reason"] = "heavy_precursor"
        out.append(row)
    return out


# ----------------------------------------------------------------------------- RetroChimeraDeNovo

_RC_WORKER: Optional[_JsonLineWorker] = None
_RC_WORKER_LOCK = threading.Lock()


def _get_retrochimera_worker() -> _JsonLineWorker:
    global _RC_WORKER
    with _RC_WORKER_LOCK:
        if _RC_WORKER is None:
            _RC_WORKER = _JsonLineWorker(
                RETROCHIMERA_PYTHON,
                os.path.join(_HERE, "retrochimera_worker.py"),
                name="RetroChimera",
                timeout=360.0,
            )
        return _RC_WORKER


def _filter_retrochimera_predictions(
    tgt: str,
    raw_preds: List[Any],
    k: Optional[int] = 5,
    stock: Any = None,
) -> List[Dict[str, Any]]:
    tgt_can = canon(tgt)
    if not tgt_can:
        return []
    tgt_heavy = _heavy(tgt_can)
    normal: List[Dict[str, Any]] = []
    oversized_list: List[Dict[str, Any]] = []
    seen = set()
    for orig_rank, entry in enumerate(raw_preds or [], 1):
        raw_precs = entry[0] if isinstance(entry, (list, tuple)) and entry else entry
        score = float(entry[1]) if isinstance(entry, (list, tuple)) and len(entry) > 1 else 0.0
        precs = _canon_fragments(raw_precs)
        if not precs or tgt_can in precs:
            continue
        is_oversized = max((_heavy(p) for p in precs), default=0) > 2 * tgt_heavy + 8
        key = tuple(sorted(precs))
        if key in seen:
            continue
        seen.add(key)
        model_sc = (math.log10(max(score, 1e-6)) + 6.0) / 6.0 if score > 0.0 else (1.0 / orig_rank)
        model_sc = min(1.0, max(0.0, model_sc))
        prox = _stock_proximity(precs, stock)
        rerank_score = 0.5 * model_sc + 0.5 * prox
        item = {
            "reac": sorted(precs),
            "score": score,
            "orig_rank": orig_rank,
            "proximity": round(prox, 3),
            "rerank_score": round(rerank_score, 4),
            "oversized": is_oversized,
        }
        if is_oversized:
            oversized_list.append(item)
        else:
            normal.append(item)
    normal.sort(key=lambda d: (-d["rerank_score"], d["orig_rank"]))
    oversized_list.sort(key=lambda d: (-d["rerank_score"], d["orig_rank"]))
    combined = normal + oversized_list
    return combined[:k] if k is not None else combined


def prefetch_retrochimera(
    smiles_list: List[str],
    topn: int = 10,
    cache_path: Optional[str] = None,
    cache_only: bool = False,
) -> None:
    if cache_only:
        return
    cpath = cache_path or RETROCHIMERA_CACHE
    cache = _read_cache(cpath)
    todo = [c for c in dict.fromkeys(canon(s) for s in smiles_list) if c and c not in cache]
    if not todo:
        return
    worker = _get_retrochimera_worker()
    try:
        resp = worker.request({"smiles": todo, "topn": max(1, int(topn))}, timeout=360.0)
        if not resp.get("ok"):
            raise RuntimeError(resp.get("error") or "unknown retrochimera worker error")
        res = resp.get("results") or {}
    except Exception as exc:
        _log_once("retrochimera_unavail", f"  [RetroChimera unavailable (cached only): {exc!r}]")
        return
    updates = {s: res[s] for s in todo if s in res and isinstance(res[s], list)}
    if updates:
        _update_cache(cpath, updates)


def propose_retrochimera(
    t: Any,
    k: Optional[int] = 5,
    mode: str = "on",
    cache_path: Optional[str] = None,
    cache_only: bool = False,
    stock: Any = None,
) -> List[Dict[str, Any]]:
    if str(mode or "on").strip().lower() == "off":
        return []
    tgt = _target_smiles(t)
    if not tgt:
        return []
    cpath = cache_path or RETROCHIMERA_CACHE
    cache = _read_cache(cpath)
    if tgt in cache:
        raw_preds = cache[tgt]
    elif cache_only:
        return []
    else:
        topn = max(50, int(k) if k is not None else 50)
        prefetch_retrochimera([tgt], topn=topn, cache_path=cpath, cache_only=False)
        cache = _read_cache(cpath)
        if tgt not in cache:
            return []
        raw_preds = cache[tgt]

    filtered = _filter_retrochimera_predictions(tgt, raw_preds, k=k, stock=stock)
    out: List[Dict[str, Any]] = []
    for rank, item in enumerate(filtered, 1):
        precs = item["reac"]
        is_over = bool(item.get("oversized"))
        row = {
            "rxn": ".".join(precs) + ">>" + tgt,
            "reac": precs,
            "prod": [tgt],
            "process": "RetroChimeraDeNovo",
            "proposal_id": f"RC.{rank}",
            "rationale": f"retrochimera rank {item['orig_rank']}",
            "rank": rank,
            "source": "retrochimera",
            "oversized": is_over,
            "skip_debate": is_over,
        }
        if is_over:
            row["skip_debate_reason"] = "heavy_precursor"
        out.append(row)
    return out


# ----------------------------------------------------------------------------- ReactionT5v2

_RT5_MODEL_ID = "sagawa/ReactionT5v2-retrosynthesis"
_RT5_LOCK = threading.Lock()
_RT5_TOKENIZER = None
_RT5_MODEL = None
_RT5_FAILED = False


def _load_reactiont5() -> bool:
    global _RT5_TOKENIZER, _RT5_MODEL, _RT5_FAILED
    if _RT5_FAILED:
        return False
    if _RT5_TOKENIZER is not None and _RT5_MODEL is not None:
        return True
    with _RT5_LOCK:
        if _RT5_FAILED:
            return False
        if _RT5_TOKENIZER is not None and _RT5_MODEL is not None:
            return True
        try:
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

            _RT5_TOKENIZER = AutoTokenizer.from_pretrained(_RT5_MODEL_ID)
            _RT5_MODEL = AutoModelForSeq2SeqLM.from_pretrained(_RT5_MODEL_ID)
            _RT5_MODEL.eval()
            return True
        except Exception as exc:
            _RT5_FAILED = True
            _log_once("reactiont5_unavail", f"  [ReactionT5v2 unavailable (cached only): {exc!r}]")
            return False


def _infer_reactiont5(tgt: str, num_beams: int = 10) -> List[str]:
    if not _load_reactiont5():
        return []
    import torch

    n_beams = max(1, int(num_beams))
    with _RT5_LOCK:
        inputs = _RT5_TOKENIZER(tgt, return_tensors="pt")
        with torch.inference_mode():
            outputs = _RT5_MODEL.generate(
                **inputs,
                max_new_tokens=160,
                num_beams=n_beams,
                num_return_sequences=n_beams,
                return_dict_in_generate=True,
                output_scores=True,
            )
        seqs = outputs.sequences
        decoded = [
            _RT5_TOKENIZER.decode(seq, skip_special_tokens=True).replace(" ", "").rstrip(".")
            for seq in seqs
        ]
    return decoded


def _filter_reactiont5_predictions(
    tgt: str,
    raw_preds: List[Any],
    k: Optional[int] = 5,
    stock: Any = None,
) -> List[Dict[str, Any]]:
    tgt_can = canon(tgt)
    if not tgt_can:
        return []
    tgt_heavy = _heavy(tgt_can)
    tgt_has_c = _has_carbon(tgt_can)

    raw_list = list(raw_preds or [])
    n_raw = max(1, len(raw_list))
    normal: List[Dict[str, Any]] = []
    oversized_list: List[Dict[str, Any]] = []
    seen = set()
    for orig_rank, raw_item in enumerate(raw_list, 1):
        precs = _canon_fragments(raw_item)
        if not precs or tgt_can in precs:
            continue
        if any(cnt >= 3 for cnt in Counter(precs).values()):
            continue

        non_solvent = [r for r in precs if r not in _INERT_SOLVENTS]
        if non_solvent and (not tgt_has_c or any(_has_carbon(r) for r in non_solvent)):
            cleaned = non_solvent
        else:
            cleaned = precs

        if not cleaned or tgt_can in cleaned:
            continue
        if any(cnt >= 3 for cnt in Counter(cleaned).values()):
            continue

        is_oversized = max((_heavy(p) for p in cleaned), default=0) > 2 * tgt_heavy + 8
        key = tuple(sorted(cleaned))
        if key in seen:
            continue
        seen.add(key)
        rank_sc = 1.0 - (orig_rank - 1) / n_raw
        prox = _stock_proximity(cleaned, stock)
        rerank_score = 0.5 * rank_sc + 0.5 * prox
        entry = {
            "reac": sorted(cleaned),
            "orig_rank": orig_rank,
            "proximity": round(prox, 3),
            "rerank_score": round(rerank_score, 4),
            "oversized": is_oversized,
        }
        if is_oversized:
            oversized_list.append(entry)
        else:
            normal.append(entry)
    normal.sort(key=lambda d: (-d["rerank_score"], d["orig_rank"]))
    oversized_list.sort(key=lambda d: (-d["rerank_score"], d["orig_rank"]))
    combined = normal + oversized_list
    return combined[:k] if k is not None else combined


def prefetch_reactiont5(
    smiles_list: List[str],
    topn: int = 10,
    cache_path: Optional[str] = None,
    cache_only: bool = False,
) -> None:
    if cache_only:
        return
    cpath = cache_path or REACTIONT5_CACHE
    cache = _read_cache(cpath)
    todo = [c for c in dict.fromkeys(canon(s) for s in smiles_list) if c and c not in cache]
    if not todo:
        return
    if not _load_reactiont5():
        return
    updates: Dict[str, Any] = {}
    for smi in todo:
        try:
            preds = _infer_reactiont5(smi, num_beams=max(10, int(topn)))
            if preds:
                updates[smi] = preds
        except Exception as exc:
            _log_once("reactiont5_err", f"  [ReactionT5v2 inference failed: {exc!r}]")
            break
    if updates:
        _update_cache(cpath, updates)


def propose_reactiont5(
    t: Any,
    k: Optional[int] = 5,
    mode: str = "on",
    cache_path: Optional[str] = None,
    cache_only: bool = False,
    stock: Any = None,
) -> List[Dict[str, Any]]:
    if str(mode or "on").strip().lower() == "off":
        return []
    tgt = _target_smiles(t)
    if not tgt:
        return []
    cpath = cache_path or REACTIONT5_CACHE
    cache = _read_cache(cpath)
    if tgt in cache:
        raw_preds = cache[tgt]
    elif cache_only:
        return []
    else:
        num_beams = max(30, int(k) if k is not None else 30)
        try:
            raw_preds = _infer_reactiont5(tgt, num_beams=num_beams)
        except Exception as exc:
            _log_once("reactiont5_err", f"  [ReactionT5v2 inference failed: {exc!r}]")
            return []
        if not raw_preds:
            return []
        _update_cache(cpath, {tgt: raw_preds})

    filtered = _filter_reactiont5_predictions(tgt, raw_preds, k=k, stock=stock)
    out: List[Dict[str, Any]] = []
    for rank, item in enumerate(filtered, 1):
        precs = item["reac"]
        is_over = bool(item.get("oversized"))
        row = {
            "rxn": ".".join(precs) + ">>" + tgt,
            "reac": precs,
            "prod": [tgt],
            "process": "ReactionT5v2",
            "proposal_id": f"RT5.{rank}",
            "rationale": f"reactiont5 rank {item['orig_rank']}",
            "rank": rank,
            "source": "reactiont5",
            "oversized": is_over,
            "skip_debate": is_over,
        }
        if is_over:
            row["skip_debate_reason"] = "heavy_precursor"
        out.append(row)
    return out


# ----------------------------------------------------------------------------- Parallel prefetch

def prefetch_external(
    smiles_list: List[str],
    *,
    doranet: str = "on",
    ibmrxn: str = "on",
    retrochimera: str = "on",
    reactiont5: str = "on",
    stock: Any = None,
    cache_only: bool = False,
) -> None:
    """Warm DORAnet, IBM RXN, RetroChimera, and ReactionT5 caches in parallel safely."""
    clean_smiles = [c for c in dict.fromkeys(canon(s) for s in smiles_list) if c]
    if not clean_smiles:
        return

    tasks = []
    if str(doranet or "off").strip().lower() != "off" and not cache_only:
        def _warm_doranet() -> None:
            from .hints import propose_doranet
            for s in clean_smiles:
                try:
                    propose_doranet(s, stock=stock)
                except Exception as exc:
                    _log_once("doranet_unavail", f"  [DORAnet unavailable: {exc!r}]")
                    break
        tasks.append(_warm_doranet)

    if str(ibmrxn or "off").strip().lower() != "off" and not cache_only:
        tasks.append(lambda: prefetch_ibmrxn(clean_smiles, topn=10, cache_only=False))

    if str(retrochimera or "off").strip().lower() != "off" and not cache_only:
        tasks.append(lambda: prefetch_retrochimera(clean_smiles, topn=10, cache_only=False))

    if str(reactiont5 or "off").strip().lower() != "off" and not cache_only:
        tasks.append(lambda: prefetch_reactiont5(clean_smiles, topn=10, cache_only=False))

    if not tasks:
        return
    with ThreadPoolExecutor(max_workers=len(tasks)) as pool:
        futs = [pool.submit(fn) for fn in tasks]
        for fut in futs:
            fut.result()
