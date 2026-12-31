"""rxnet self-test: runs every tool once, live, on ethyl acetate, with fresh temporary caches (nothing is reused
from earlier runs and nothing is written to the cache folder). Free unless --gpt is given.

    rxnet.bat selftest            all local tools (about 5 minutes; the first start of each model is the slow part)
    rxnet.bat selftest --quick    skip the three slow model-based generators (IBM RXN, RetroChimera, ReactionT5)
    rxnet.bat selftest --gpt      also send one tiny request to the OpenAI API (costs well under $0.01)

Exit code 0 = every test passed.
"""
from __future__ import annotations

import argparse
import os
import sys
import tempfile
import time
import traceback
from typing import Callable, List, Tuple

TARGET, TARGET_NAME = "CCOC(C)=O", "ethyl acetate"


def _run(name: str, fn: Callable[[], str], results: List[Tuple[str, bool, float, str]]) -> None:
    t0 = time.time()
    try:
        detail, ok = fn(), True
    except Exception as e:  # report and carry on with the next test
        detail, ok = f"{type(e).__name__}: {e}", False
        if os.environ.get("RXNET_SELFTEST_TRACE"):
            traceback.print_exc()
    dt = time.time() - t0
    results.append((name, ok, dt, detail))
    print(f"  {'PASS' if ok else 'FAIL'}  {name:<34} {dt:6.1f}s  {detail.splitlines()[0][:90] if detail else ''}", flush=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="rxnet selftest", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="skip IBM RXN, RetroChimera and ReactionT5")
    ap.add_argument("--gpt", action="store_true", help="also make one tiny live OpenAI call")
    a = ap.parse_args(argv)

    import rxnet
    from rdkit import RDLogger
    RDLogger.DisableLog("rdApp.*")
    tmp = tempfile.mkdtemp(prefix="rxnet_selftest_")
    print(f"rxnet self-test on {TARGET_NAME} ({TARGET})")
    print(f"  code {os.path.dirname(rxnet.__file__)}\n  install {rxnet.HOME}\n  python {sys.executable}\n")

    from rxnet.chem import canon
    from rxnet.config import engine_defaults
    from rxnet.proposers.engine import bought_stock
    stock = bought_stock(engine_defaults()["stock"])
    results: List[Tuple[str, bool, float, str]] = []

    def t_core():
        assert canon("OCC") == "CCO"
        return f"RDKit OK, {len(stock.items)} bought molecules"

    def t_thermo():
        from rxnet import thermo
        dg = thermo.reaction_dg(["CCO", "CC(=O)O"], ["CCOC(C)=O", "O"])
        assert dg is not None, "no Gibbs energy"
        return f"ethanol + acetic acid -> ethyl acetate + water: dG = {dg:.1f} kJ/mol"

    def t_rules():
        from rxnet.verifier.chem_rules import chem_flags
        good = chem_flags(["CCO", "CC(=O)O"], ["CCOC(C)=O", "O"])
        bad = chem_flags(["C1CC2CCC1C2"], ["C1=C2CCC1CC2"])
        assert not good and bad, f"esterification flags {good}, bridgehead alkene flags {bad}"
        return "esterification clean, bridgehead double bond flagged (Bredt)"

    def t_crb():
        from rxnet.verifier import completerxn as C
        C.set_run_cache_path(os.path.join(tmp, "completerxn.json"))
        backend = C.detect_crb_backend()["backend"]
        out = C._run_mt(["CCO.CC(=O)O>>CCOC(C)=O"], mode="CRB")
        assert out and out[0].get("completion"), f"CRB returned nothing ({backend})"
        assert C._run_mt(["CCO.CC(=O)O>>CCOC(C)=O"], mode="RB"), "RB returned nothing"
        return f"{backend}: CRB completes the esterification as {out[0]['completion']}"

    def t_synrbl():
        from rxnet.verifier import completerxn as C
        no_ri, _ri = C._run_synrbl_both(["CCO.CC(=O)O>>CCOC(C)=O"])
        assert no_ri and (no_ri[0].get("solved") or no_ri[0].get("completion")), "SynRBL did not solve it"
        return f"completes it as {no_ri[0].get('completion') or no_ri[0].get('reaction')}"

    def t_verifier():
        from rxnet.proposers import score as S
        props = [
            {"rxn": "CCO.CC(=O)O>>CCOC(C)=O.O", "reac": ["CCO", "CC(=O)O"], "prod": ["CCOC(C)=O", "O"]},
            {"rxn": "CCO.CC(=O)O>>CCOC(C)=O", "reac": ["CCO", "CC(=O)O"], "prod": ["CCOC(C)=O"]},
            {"rxn": "CC>>CCOC(C)=O", "reac": ["CC"], "prod": ["CCOC(C)=O"]},
            {"rxn": "CCO>>CCC", "reac": ["CCO"], "prod": ["CCC"]},
        ]
        S.check_proposals(TARGET, TARGET_NAME, props, [])
        got = [p["status"] for p in props]
        assert got[0] == "balanced" and got[1] in ("repaired", "rebalanced") and got[2] == got[3] == "rejected", got
        return "balanced / water added / nonsense rejected / wrong product rejected"

    def t_doranet():
        from rxnet.proposers.hints import propose_doranet
        props = propose_doranet(TARGET, stock=stock, k=10, cache_path=os.path.join(tmp, "doranet.json"))
        assert props, "no proposals"
        return f"{len(props)} proposals, e.g. {props[0]['rxn']}"

    def t_aizynth():
        from rxnet.proposers import llm_proposer as R
        R.AZ_CACHE = os.path.join(tmp, "aizynth.json")
        R.prefetch_aizynth([TARGET])
        props = R.propose_aizynth({"name": TARGET_NAME, "smiles": TARGET}, "reranked", stock, k=5)
        assert props, "no proposals (run rxnet.bat doctor)"
        return f"{len(props)} proposals, e.g. {props[0]['rxn']}"

    def t_ibm():
        from rxnet.proposers.external import _query_ibmrxn_raw
        raw = _query_ibmrxn_raw(TARGET, topn=10)
        assert raw, "no predictions"
        return f"{len(raw)} raw predictions (the junk filter removes most for small molecules)"

    def t_rc():
        from rxnet.proposers.external import propose_retrochimera
        props = propose_retrochimera(TARGET, k=5, cache_path=os.path.join(tmp, "retrochimera.json"))
        assert props, "no proposals"
        return f"{len(props)} proposals, e.g. {props[0]['rxn']}"

    def t_rt5():
        from rxnet.proposers.external import _infer_reactiont5
        raw = _infer_reactiont5("CC(=O)Oc1ccccc1C(=O)O", num_beams=5)   # aspirin: a molecule it was trained for
        assert raw, "no predictions"
        return f"aspirin -> {raw[0][:60]}"

    def t_debate_parse():
        from rxnet.debate.engine import parse_referee
        v = parse_referee('{"p_feasible": 0.8, "verdict": "feasible", "deciding_argument": "x"}')
        assert v["parse_ok"] and v["p_feasible"] == 0.8
        return "debate answers are read correctly"

    def t_key():
        from rxnet.llm import load_api_key
        k = load_api_key() or ""
        if not k or "your_openai_api_key" in k.lower():
            raise RuntimeError("no OpenAI key: put OPENAI_API_KEY=sk-... in the .env file next to rxnet.bat")
        return "an OpenAI key is set (not shown)"

    def t_gpt():
        from rxnet.config import engine_defaults as ed
        from rxnet.llm import LLM
        e = ed()
        llm = LLM(e["model"], "low", os.path.join(tmp, "gpt"), max_usd=0.05, replay=False,
                  run_id="selftest", cache_dir=os.path.join(tmp, "gpt_cache"))
        text = llm([{"role": "user", "content": "Reply with the single word OK."}], "selftest", "selftest")
        if not text:
            raise RuntimeError(f"no answer from {e['model']}: {llm.fatal or llm.last_error}")
        return f"{e['model']} answered '{text.strip()[:20]}' for ${llm.usd:.5f}"

    tests = [("RDKit + feedstock list", t_core), ("Thermo (reaction dG)", t_thermo),
             ("Chemistry rules", t_rules), ("CompleteRXN: CRB + RB", t_crb), ("CompleteRXN: SynRBL", t_synrbl),
             ("Balance Check (verifier)", t_verifier), ("Proposer: DORAnet", t_doranet),
             ("Proposer: AiZynthFinder", t_aizynth)]
    if not a.quick:
        tests += [("Proposer: IBM RXN", t_ibm), ("Proposer: RetroChimera", t_rc), ("Proposer: ReactionT5", t_rt5)]
    tests += [("Debate: answer reading", t_debate_parse), ("OpenAI key", t_key)]
    if a.gpt:
        tests += [("GPT: one live call", t_gpt)]

    for name, fn in tests:
        _run(name, fn, results)
    n_fail = sum(not ok for _n, ok, _t, _d in results)
    print(f"\n  {len(results) - n_fail} passed, {n_fail} failed" + ("" if n_fail else "  -> rxnet is ready"))
    if n_fail:
        print("  Failed tests usually mean a missing part of the install: run install.bat again, then rxnet.bat doctor.")
        print("  Set RXNET_SELFTEST_TRACE=1 to see the full error.")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
