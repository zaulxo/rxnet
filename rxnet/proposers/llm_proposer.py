"""LLM and AiZynthFinder per-molecule proposal functions and caches."""
from __future__ import annotations

import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Optional

from rdkit import RDLogger

from rxnet.config import ROOT, get
from rxnet.llm import LLM
from . import prompts as P
from . import score as S

RDLogger.DisableLog("rdApp.*")

CACHE_DIR = os.path.join(ROOT, "cache")
AZ_CACHE = os.path.join(CACHE_DIR, "aizynth_top200.json")
HINT_CACHE = os.path.join(CACHE_DIR, "rule_hints.json")
_AZ = None


def ask_llm(llm, messages, task_id: str, name: str, sample: int = 0) -> str:
    if not sample:
        return llm(messages, task_id, name)
    try:
        return llm(messages, task_id, name, sample=sample)
    except TypeError:
        return llm(messages, task_id, name)


def _default_calls() -> int:
    return int(get("proposer.calls_per_molecule"))


def llm_requests(t: Dict, mode: str, system_prompt: str = "", k: int = 40, hints: bool = False,
                 stock=None, clean_hints: bool = True, calls: Optional[int] = None) -> List[Dict]:
    hint_txt = ""
    if hints:
        from .hints import hint_block
        try:
            hint_txt = hint_block(t["smiles"], stock, cache_path=HINT_CACHE, clean=clean_hints)
        except RuntimeError as e:
            print(f"  [hints off: {e}]", flush=True)
    msgs = P.broad_messages(system_prompt, t["name"], t["smiles"], k, hint_txt)
    n_calls = max(1, int(calls if calls is not None else _default_calls()))
    return [
        {
            "label": "llm_broad_hints" if hint_txt else "llm_broad",
            "messages": msgs,
            "task_id": f"{t['smiles']}:broad:{i}",
            "llm_call": i,
            "sample": i - 1,
        }
        for i in range(1, n_calls + 1)
    ]


def merge_llm_calls(props: List[Dict]) -> List[Dict]:
    out, seen = [], {}
    for p in props:
        key = "|".join(sorted(set(p.get("reac") or []))) if p.get("reac") else None
        if key and key in seen:
            seen[key].setdefault("also_llm_calls", []).append(p.get("llm_call"))
            continue
        if key:
            seen[key] = p
        out.append(p)
    return out


def propose_llm(t: Dict, mode: str, llm: Optional[LLM], system_prompt: str = "", k: int = 40,
                hints: bool = False, stock=None, clean_hints: bool = True, calls: Optional[int] = None) -> List[Dict]:
    out = []
    for r in llm_requests(t, mode, system_prompt, k, hints, stock, clean_hints=clean_hints, calls=calls):
        text = ask_llm(llm, r["messages"], r["task_id"], t["name"], r.get("sample", 0)) if llm else ""
        parsed = P.parse_broad(text)
        for p in parsed:
            p["source"] = r["label"]
            if r.get("llm_call"):
                p["llm_call"] = r["llm_call"]
                p["proposal_id"] = f"L{r['llm_call']}.{p.get('rank')}"
            out.append(p)
    return merge_llm_calls(out)


def prefetch(targets: List[Dict], mode: str, llm: Optional[LLM], system_prompt: str, k: int, hints: bool,
             stock, workers: int = 10, clean_hints: bool = True, calls: Optional[int] = None) -> None:
    if llm is None or workers <= 1:
        return
    jobs = [
        (r["messages"], r["task_id"], t["name"], r.get("sample", 0))
        for t in targets
        for r in llm_requests(t, mode, system_prompt, k, hints, stock, clean_hints=clean_hints, calls=calls)
    ]
    if not jobs:
        return
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        list(ex.map(lambda j: ask_llm(llm, *j), jobs))
    print(f"  [prefetched {len(jobs)} LLM requests with {workers} workers in {time.time() - t0:.0f}s; "
          f"new calls {llm.calls}, errors {llm.errors}]", flush=True)


def repair_round(per: List[list], llm: LLM, system_prompt: str, k: int, hints: bool, stock,
                 workers: int = 10, max_failed: int = 10, clean_hints: bool = True,
                 calls: Optional[int] = None) -> int:
    jobs = []
    for idx, (t, props) in enumerate(per):
        failed_all = [p for p in props if str(p.get("source", "")).startswith("llm")
                      and not str(p.get("source", "")).startswith(("llm_repair", "llm_fix"))
                      and p.get("status") in ("rejected", "unverified")]
        if not failed_all:
            continue
        for req in llm_requests(t, "broad", system_prompt, k, hints, stock, clean_hints=clean_hints, calls=calls):
            call = req.get("llm_call") or 1
            failed = [p for p in failed_all if (p.get("llm_call") or 1) == call]
            if not failed:
                continue
            sample = req.get("sample", call - 1)
            first = ask_llm(llm, req["messages"], req["task_id"], t["name"], sample)
            if not first:
                continue
            msgs = P.repair_messages(req["messages"], first, t["name"], t["smiles"], failed[:max_failed])
            for p in failed[:max_failed]:
                p["repair_attempted"] = True
            jobs.append((idx, msgs, req["task_id"] + ":repair", t["name"], failed[:max_failed], call, sample))
    if not jobs:
        return 0
    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        texts = list(ex.map(lambda j: ask_llm(llm, j[1], j[2], j[3], j[6]), jobs))
    for (idx, _m, _tid, _n, failed, call, _sample), text in zip(jobs, texts):
        t, props = per[idx]
        new = P.parse_repair(text)
        if not new:
            continue
        by_rank = {p.get("rank"): p for p in failed}
        base = max([p.get("rank") or 0 for p in props] + [0])
        for j, p in enumerate(new, 1):
            orig = by_rank.get(p.get("fixes_rank"))
            p["source"] = "llm_repair"
            p["llm_call"] = call
            p["rank"] = base + j
            p["fixes_id"] = orig.get("proposal_id") if orig else None
            p["proposal_id"] = f"R{call}.{p.get('fixes_rank')}"
            if orig is None:
                p["repair_note"] = f"answers line {p.get('fixes_rank')}, which was not a failed line"
        S.check_proposals(t["smiles"], t["name"], new, t["known_sets"])
        for p in new:
            orig = by_rank.get(p.get("fixes_rank"))
            if orig is not None:
                orig["replaced_by_repair"] = True
                orig.setdefault("fixed_by", []).append(p["proposal_id"])
        props.extend(new)
    return len(jobs)


def repair_external(per: List[list], llm: LLM, system_prompt: str, workers: int = 10, max_failed: int = 15,
                    any_source: bool = False, gpt_only: bool = False) -> int:
    """Repair turn for the lines that the Balance Check rejected or left unverified: one GPT call per molecule
    lists them and asks for corrected versions. By default the lines of the non-GPT proposers (DORAnet,
    AiZynthFinder, IBM RXN, RetroChimera, ReactionT5) and debate fixes; with any_source (the later rounds of the
    repair loop) every failing line not yet sent, earlier repairs included (gpt_only: GPT's lines only).
    Repairs are balance-checked; the originals are kept and flagged `replaced_by_repair`."""
    def eligible(p):
        src = str(p.get("source", ""))
        if any_source:
            return src.startswith("llm") or not gpt_only
        return not src.startswith("llm") or src.startswith("llm_fix")

    jobs = []
    for idx, (t, props) in enumerate(per):
        failed = [p for p in props if eligible(p)
                  and p.get("status") in ("rejected", "unverified") and not p.get("replaced_by_repair")
                  and not p.get("repair_attempted") and not p.get("skip_debate")]
        if not failed:
            continue
        failed = failed[:max_failed]
        for p in failed:
            p["repair_attempted"] = True
        msgs = P.repair_ext_messages(system_prompt, t["name"], t["smiles"], failed)
        jobs.append((idx, msgs, f"{t['smiles']}:repair_ext", t["name"], failed))
    if not jobs:
        return 0
    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        texts = list(ex.map(lambda j: ask_llm(llm, j[1], j[2], j[3]), jobs))
    for (idx, _m, _tid, _n, failed), text in zip(jobs, texts):
        t, props = per[idx]
        new = P.parse_repair(text)
        if not new:
            continue
        base = max([p.get("rank") or 0 for p in props] + [0])
        for j, p in enumerate(new, 1):
            n = p.get("fixes_rank")
            orig = failed[n - 1] if n and 1 <= n <= len(failed) else None
            p["source"] = "llm_repair"
            p["rank"] = base + j
            p["fixes_id"] = (orig.get("proposal_id") or f"{orig.get('source')}#{orig.get('rank')}") if orig else None
            p["repair_of_source"] = orig.get("source") if orig else None
            p["proposal_id"] = f"X.{p['fixes_id'] or n}"
        S.check_proposals(t["smiles"], t["name"], new, t["known_sets"])
        for p in new:
            n = p.get("fixes_rank")
            orig = failed[n - 1] if n and 1 <= n <= len(failed) else None
            if orig is not None:
                orig["replaced_by_repair"] = True
                orig.setdefault("fixed_by", []).append(p["proposal_id"])
        props.extend(new)
    return len(jobs)


def fix_round(targets_lines: List[tuple], llm: LLM, system_prompt: str, workers: int = 10,
              max_lines: int = 15) -> Dict[str, List[Dict]]:
    """One GPT fix attempt for the lines the debate scored as clear failures. targets_lines = [(t, lines)].
    Returns {smiles: [new fix proposals]} (not yet checked); each original gets `fix_attempted` and `fixed_by`."""
    jobs = []
    for t, lines in targets_lines:
        lines = lines[:max_lines]
        if not lines:
            continue
        msgs = P.fix_messages(system_prompt, t["name"], t["smiles"], lines)
        jobs.append((t, msgs, f"{t['smiles']}:fix", lines))
    out: Dict[str, List[Dict]] = {}
    if not jobs:
        return out
    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        texts = list(ex.map(lambda j: ask_llm(llm, j[1], j[2], j[0]["name"]), jobs))
    for (t, _m, _tid, lines), text in zip(jobs, texts):
        for p in lines:
            p["fix_attempted"] = True
        new = P.parse_fix(text)
        for j, p in enumerate(new, 1):
            n = p.get("fixes_rank")
            orig = lines[n - 1] if n and 1 <= n <= len(lines) else None
            oid = (orig.get("proposal_id") or f"{orig.get('source')}#{orig.get('rank')}") if orig else None
            p["source"] = "llm_fix"
            p["rank"] = 900 + j
            p["fixes_id"] = oid
            p["fix_of_source"] = orig.get("source") if orig else None
            p["fix_of_p"] = orig.get("p_final") if orig else None
            p["proposal_id"] = f"F.{oid or n}"
            if orig is not None:
                orig.setdefault("fixed_by", []).append(p["proposal_id"])
        out[t["smiles"]] = new
    return out


def aizynth_backend(n: int = 200):
    global _AZ
    if _AZ is False:
        return None
    if _AZ is None:
        errors = []
        from .aizynth import AiZynthSubprocess, AiZynthTopN
        for cls in (AiZynthSubprocess, AiZynthTopN):
            try:
                _AZ = cls(n=n)
                break
            except Exception as e:
                errors.append(f"{cls.__name__}: {str(e)[:160]}")
        else:
            print("  [AiZynthFinder unavailable (cached only): " + " | ".join(errors) + "]", flush=True)
            _AZ = False
            return None
    return _AZ


def prefetch_aizynth(smiles_list: List[str], n: int = 200) -> None:
    try:
        cache = json.load(open(AZ_CACHE, encoding="utf-8"))
    except Exception:
        cache = {}
    todo = [s for s in dict.fromkeys(smiles_list) if s not in cache]
    if not todo:
        return
    az = aizynth_backend(n)
    if az is None or not hasattr(az, "predict_many"):
        return
    try:
        res = az.predict_many(todo)
    except Exception as e:
        print(f"  [AiZynthFinder worker failed: {e!r}]", flush=True)
        return
    for s, preds in res.items():
        cache[s] = [[list(p), sc] for p, sc in preds]
    os.makedirs(CACHE_DIR, exist_ok=True)
    json.dump(cache, open(AZ_CACHE, "w", encoding="utf-8"))


def propose_aizynth(t: Dict, mode: str, stock, k: Optional[int] = 5, n: int = 200, dropped_log: Optional[list] = None) -> List[Dict]:
    from .aizynth import filter_proposals, normalize_aizynth_mode
    mode = normalize_aizynth_mode(mode)
    if mode == "off":
        return []
    try:
        cache = json.load(open(AZ_CACHE, encoding="utf-8"))
    except Exception:
        cache = {}
    if t["smiles"] in cache:
        preds = [(list(p), float(s)) for p, s in cache[t["smiles"]]]
    else:
        az = aizynth_backend(n)
        if az is None:
            return []
        try:
            preds = az.predict(t["smiles"])
        except Exception as e:
            print(f"  [AiZynthFinder failed for {t['name']}: {e!r}]", flush=True)
            return []
        cache[t["smiles"]] = [[list(p), s] for p, s in preds]
        os.makedirs(CACHE_DIR, exist_ok=True)
        json.dump(cache, open(AZ_CACHE, "w", encoding="utf-8"))
    from .aizynth import _heavy as _az_heavy
    tgt_heavy = _az_heavy(t["smiles"])
    if mode == "raw":
        raw_slice = preds if k is None else preds[:k]
        chosen = [
            {
                "precursors": p,
                "prior": s,
                "policy_rank": i + 1,
                "oversized": max((_az_heavy(x) for x in p), default=0) > 2 * tgt_heavy + 8,
            }
            for i, (p, s) in enumerate(raw_slice)
        ]
    else:
        chosen, dropped = filter_proposals(t["smiles"], preds, stock, k)
        if dropped_log is not None:
            for d in dropped:
                dropped_log.append(dict(d, target=t["name"], target_smiles=t["smiles"]))
    out = []
    for i, c in enumerate(chosen, 1):
        is_over = bool(c.get("oversized"))
        row = {
            "rxn": ".".join(c["precursors"]) + ">>" + t["smiles"],
            "reac": c["precursors"],
            "prod": [t["smiles"]],
            "process": "AiZynthFinder",
            "proposal_id": f"AZ.{i}",
            "rationale": f"policy rank {c['policy_rank']}",
            "rank": i,
            "source": f"aizynth_{mode}",
            "oversized": is_over,
            "skip_debate": is_over,
        }
        if is_over:
            row["skip_debate_reason"] = "heavy_precursor"
        out.append(row)
    return out
