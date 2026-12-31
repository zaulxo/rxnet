"""Single-step retrosynthesis engine: one molecule in, a list of rated one-step reactions out.

    proposers   6 parallel proposers per molecule:
                  - LLM (broad prompt + optional DORAnet hints)
                  - DORAnet (386 enzymatic & synthetic SMARTS rules)
                  - AiZynthFinder (top-200 -> lab-chemistry filter -> top-k)
                  - IBM RXN (rxn-sandbox Pistachio retrosynthesis)
                  - RetroChimeraDeNovo (Syntheseus)
                  - ReactionT5v2-retrosynthesis
    verifier    atom/charge balance, CompleteRXN stoichiometry, and chemistry sanity rules
    merge       two-tier canonical merge (exact_rxn_key via reduce_common_coefficients + skeleton_key)
                preserving full provenance without collapsing distinct stoichiometric processes
    gate        post_verifier_tiered: Tier 1 referee screen, Tier 2 advocate/critic debate when unsure
    rule match  whether a DORAnet rule reproduces the exact disconnection (information only)

Used by the network builder (rxnet/search/network.py) and the CLI (rxnet/cli.py). Many molecules are proposed
in one call (`propose_many`), so all enabled proposers across the frontier batch run concurrently.
"""
from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
import os
from typing import Dict, List, Optional

from rxnet.config import ROOT as REPO_ROOT

from rxnet.chem import Stock, canon, core  # noqa: E402
from . import llm_proposer as R  # noqa: E402
from . import score as S  # noqa: E402
from rxnet.llm import LLM  # noqa: E402

PROMPTS = os.path.join(REPO_ROOT, "rxnet", "prompts")
WELL_FORMED_STATUSES = ("balanced", "rebalanced", "repaired")
_RADICALS_OK = {"[N]=O", "[O][N]=O", "O=[N][O]", "O=O"}
_RADICALS_OK_C = None


def _flat_smi(smi: str) -> str:
    from rdkit import Chem
    m = Chem.MolFromSmiles(smi) if smi else None
    return Chem.MolToSmiles(m, isomericSmiles=False) if m is not None else smi


def species_problem(smi: str) -> Optional[str]:
    """Reason why a species should not appear in a manufacturing step, or None."""
    global _RADICALS_OK_C
    from rdkit import Chem
    if _RADICALS_OK_C is None:
        _RADICALS_OK_C = {_flat_smi(x) for x in _RADICALS_OK}
    m = Chem.MolFromSmiles(smi) if smi else None
    if m is None:
        return "unparsable"
    if _flat_smi(smi) in _RADICALS_OK_C:
        return None
    if any(a.GetNumRadicalElectrons() for a in m.GetAtoms()):
        return "radical species " + smi
    if (
        m.GetNumAtoms() == 1
        and m.GetAtomWithIdx(0).GetFormalCharge() == 0
        and m.GetAtomWithIdx(0).GetSymbol() not in ("C", "N", "O", "S", "Cl", "F", "Br", "I")
        and smi not in ("O", "N", "S", "C")
    ):
        return "bare element " + smi
    return None


def _charge(smi: str) -> int:
    from rdkit import Chem
    m = Chem.MolFromSmiles(smi) if smi else None
    return Chem.GetFormalCharge(m) if m is not None else 0


def step_sanity_problems(precs: List[str], is_leaf_fn) -> List[str]:
    """Return manufacturing hygiene issues (radicals, bare atoms, charged non-leaf species)."""
    problems = [x for x in (species_problem(c) for c in precs) if x]
    problems += [f"charged species {c}" for c in precs if _charge(c) and not is_leaf_fn(c)]
    return problems


def proposer_family_of(source: str, model: Optional[str] = None) -> str:
    """Normalize a proposal source string into its canonical proposer family."""
    s = str(source or "").strip().lower()
    if s.startswith("llm"):
        return "llm"
    if s.startswith("doranet"):
        return "doranet"
    if s.startswith("aizynth"):
        return "aizynth"
    if s.startswith("ibmrxn"):
        return "ibmrxn"
    if s.startswith("retrochimera"):
        return "retrochimera"
    if s.startswith("reactiont5"):
        return "reactiont5"
    return s.split(":")[0] or "unknown"


def exact_rxn_key(p: Dict, idx: int = 0) -> str:
    """Canonical stoichiometric reaction key for deduplicating identical reactions across proposers."""
    eq = str(p.get("balanced_eq") or p.get("rxn") or "").strip()
    if eq and ">" in eq:
        try:
            from rxnet.verifier.normalise import reduce_common_coefficients
            norm = reduce_common_coefficients(
                eq,
                normalise_salts=True,
                cancel_spectators=True,
                divide_gcd=True,
            )
            if norm:
                return norm
        except Exception:
            pass
    reac = p.get("reac") or []
    prod = p.get("prod") or []
    if reac and prod and not any(x is None for x in list(reac) + list(prod)):
        r_flat = sorted(_flat_smi(str(x)) for x in reac)
        p_flat = sorted(_flat_smi(str(x)) for x in prod)
        return f"{'.'.join(r_flat)}>>{'.'.join(p_flat)}"
    return eq or f"__unparsable_{idx}"


def best_system_prompt() -> str:
    """Return the default system prompt path from `proposer.system_prompt` in rxnet.yaml."""
    from rxnet.config import engine_defaults
    return engine_defaults()["system_prompt"]


def resolve_system_prompt(choice: Optional[str] = None) -> str:
    """Absolute path of a prompt file, given a path or a file name in rxnet/prompts."""
    if not choice or choice.lower() in ("best", "default"):
        return best_system_prompt()
    c = choice.strip()
    if os.path.isabs(c) and os.path.exists(c):
        return c
    p_prompts = os.path.join(PROMPTS, c)
    if os.path.exists(p_prompts):
        return p_prompts
    p_dev = os.path.join(REPO_ROOT, c)
    if os.path.exists(p_dev):
        return p_dev
    return c if os.path.isabs(c) else p_dev


def best_hints() -> bool:
    from rxnet.config import engine_defaults
    return engine_defaults()["hints"]


def best_repair() -> bool:
    from rxnet.config import engine_defaults
    return engine_defaults()["repair"]


def _cfg_default(key: str, kind: str = "network"):
    """default_factory for EngineConfig: the value comes from rxnet.yaml, never from this file."""
    def f():
        from rxnet.config import engine_defaults
        return engine_defaults(kind)[key]
    return field(default_factory=f)


def _norm_onoff(v) -> str:
    if isinstance(v, bool):
        return "on" if v else "off"
    s = str(v or "off").strip().lower()
    return "on" if s in ("on", "true", "1", "yes") else "off"


@dataclass
class EngineConfig:
    """Defaults come only from rxnet.yaml (rxnet.config.engine_defaults); pass values to override."""
    model: str = _cfg_default("model")
    effort: str = _cfg_default("effort")
    system_prompt: str = _cfg_default("system_prompt")
    k: int = _cfg_default("k")
    calls_per_molecule: int = _cfg_default("calls_per_molecule")   # independent LLM calls per molecule, merged
    hints: bool = _cfg_default("hints")
    doranet: str = _cfg_default("doranet")
    doranet_k: Optional[int] = _cfg_default("doranet_k")
    doranet_max_per_class: Optional[int] = _cfg_default("doranet_max_per_class")
    aizynth: str = _cfg_default("aizynth")        # off | raw | reranked ("filtered" = deprecated alias)
    az_k: Optional[int] = _cfg_default("az_k")
    ibmrxn: str = _cfg_default("ibmrxn")
    ibmrxn_k: Optional[int] = _cfg_default("ibmrxn_k")
    retrochimera: str = _cfg_default("retrochimera")
    retrochimera_k: Optional[int] = _cfg_default("retrochimera_k")
    reactiont5: str = _cfg_default("reactiont5")
    reactiont5_k: Optional[int] = _cfg_default("reactiont5_k")
    repair: bool = _cfg_default("repair")
    repair_scope: str = _cfg_default("repair_scope")   # llm = GPT lines only | all = every proposer's lines
    fix_rounds: int = _cfg_default("fix_rounds")       # rounds of the fix loop
    repair_rounds: int = _cfg_default("repair_rounds") # rounds of the repair loop
    workers: int = _cfg_default("workers")
    replay: bool = False
    no_llm: bool = False
    max_usd: Optional[float] = _cfg_default("max_usd")
    stock: str = _cfg_default("stock")            # narrow | wide | ch4_co2 | renewable | path to csv (+ co-reagents)
    completerxn: str = _cfg_default("completerxn")  # on | off
    completerxn_scope: str = _cfg_default("completerxn_scope")  # unbalanced | all
    clean_hints: bool = _cfg_default("clean_hints")

    def __post_init__(self):
        from .aizynth import normalize_aizynth_mode
        self.aizynth = normalize_aizynth_mode(self.aizynth)
        self.doranet = _norm_onoff(self.doranet)
        self.ibmrxn = _norm_onoff(self.ibmrxn)
        self.retrochimera = _norm_onoff(self.retrochimera)
        self.reactiont5 = _norm_onoff(self.reactiont5)

    def to_dict(self) -> Dict:
        d = asdict(self)
        d["system_prompt"] = os.path.relpath(self.system_prompt, REPO_ROOT) if os.path.isabs(self.system_prompt) else self.system_prompt
        return d


def stock_path(spec: str) -> str:
    """The feedstock CSV of a stock option (narrow = stocks/bought.csv). The co-reagent rows of
    bought.csv are added to every option by bought_stock()."""
    from rxnet.config import feedstock_csv
    return feedstock_csv(spec)


def bought_stock(spec: str) -> Stock:
    """Return the bought set of a stock option: its feedstock rows + the co-reagent rows of
    stocks/bought.csv. The only leaf list of the tool; there are no utility or inorganic layers."""
    from rxnet.config import bought_rows
    st = Stock()
    for n, smi, _role in bought_rows(spec):
        c = canon(smi)
        if c:
            st.items.setdefault(c, n)
    st.name = stock_path(spec)
    st.roles = {canon(smi): role for _n, smi, role in bought_rows(spec)}
    return st


class Engine:
    def __init__(self, cfg: EngineConfig, out_dir: str, names: Optional[Dict[str, str]] = None,
                 llm: Optional[LLM] = None):
        self.cfg = cfg
        self.out_dir = out_dir
        from rxnet.verifier import balance as _balance
        _balance.COMPLETERXN_SCOPE = str(getattr(cfg, "completerxn_scope", "unbalanced")).lower()
        os.makedirs(out_dir, exist_ok=True)
        self.stock_file = stock_path(cfg.stock)
        self.stock = bought_stock(cfg.stock)
        self.names = dict(names or {})
        for smi, nm in self.stock.items.items():
            self.names.setdefault(smi, nm)
        for smi, nm in {"[H][H]": "hydrogen", "O": "water", "O=O": "oxygen", "[C-]#[O+]": "carbon monoxide",
                        "O=C=O": "carbon dioxide", "N": "ammonia", "N#N": "nitrogen", "CO": "methanol"}.items():
            self.names.setdefault(smi, nm)
        self.system_prompt = open(resolve_system_prompt(cfg.system_prompt), encoding="utf-8").read()
        self.llm = llm if llm is not None else (None if cfg.no_llm else
                                               LLM(cfg.model, cfg.effort, out_dir, cfg.max_usd, cfg.replay))
        self.az_dropped: List[Dict] = []
        self._rules: Dict[str, List[Dict]] = {}

    # ------------------------------------------------------------------ helpers
    def name_of(self, smi: str) -> str:
        if smi in self.names:
            return self.names[smi]
        try:
            from rxnet.names import pubchem_name
            nm = pubchem_name(smi)
        except Exception:
            nm = None
        self.names[smi] = nm or smi
        return self.names[smi]

    def is_leaf(self, smi: str) -> bool:
        """Check whether a molecule is in the run's bought list (stocks/bought.csv)."""
        return smi in self.stock

    def leaf_role(self, smi: str) -> Optional[str]:
        """feedstock | co-reagent | None."""
        return getattr(self.stock, "roles", {}).get(smi) if smi in self.stock else None

    def rule_disconnections(self, smi: str) -> List[Dict]:
        if smi not in self._rules:
            try:
                from .hints import retro_candidates, plausible
                self._rules[smi] = [c for c in retro_candidates(smi, max_per_rule=10) if plausible(smi, c["precursors"])]
            except Exception:
                self._rules[smi] = []
        return self._rules[smi]

    def annotate(self, smi: str, props: List[Dict]) -> None:
        rules = self.rule_disconnections(smi)
        for p in props:
            p["rule_match"], p["rule_name"] = False, None
            if p.get("reac"):
                c = core(sorted(set(p["reac"]) - {smi}))
                for rc in rules:
                    if c and core(rc["precursors"]) == c:
                        p["rule_match"], p["rule_name"] = True, rc["rule"]
                        break
            if p.get("reac") and p.get("prod") and not p.get("gated_by_proposer_debate"):
                from rxnet import thermo
                thermo.annotate(p, smi)
        non_gated = [p for p in props if not p.get("gated_by_proposer_debate")]
        if non_gated:
            from rxnet.verifier.completerxn import annotate_steps
            annotate_steps(
                non_gated,
                completerxn=getattr(self.cfg, "completerxn", "on"),
                cache_only=bool(getattr(self.cfg, "replay", False)),
            )

    @staticmethod
    def rank_key(p: Dict):
        """Proposer order only: no lookup confidence and no status-first ranking, so an as-written
        step never beats a completed one automatically. LLM lines first (call 1, then call 2), then external
        proposers, each in the proposer's own order."""
        src = str(p.get("source", "")).lower()
        return (0 if src.startswith("llm") else 1, int(p.get("llm_call") or 0), p.get("rank") or 99)

    # ------------------------------------------------------------------ debate gates
    @staticmethod
    def _call_debater(debater, row_id: str, equation: str, seed: int, main_product: str,
                      proposal_rationale: Optional[str], max_rounds: int) -> Dict:
        fn = debater.proposer_debate if hasattr(debater, "proposer_debate") else debater
        try:
            return fn(row_id=row_id, equation=equation, seed=seed, main_product=main_product,
                      stoich=None, proposal_rationale=proposal_rationale,
                      max_rounds=max_rounds, require_balanced=False)
        except TypeError:
            return fn(row_id=row_id, equation=equation, seed=seed, main_product=main_product,
                      stoich=None, proposal_rationale=proposal_rationale,
                      max_rounds=max_rounds)

    def pre_verifier_proposer_debate(self, target: str, props: List[Dict], debater,
                                     threshold: float = 0.50, max_rounds: int = 5,
                                     seed: int = 2026):
        """Run Proposer -> Critic -> Referee debate on raw proposals before the Balance Check.
        Returns (to_verify, gated) where `gated` proposals never enter S.check_proposals."""
        tgt = canon(target) or target
        to_verify: List[Dict] = []
        gated: List[Dict] = []
        seen_raw: Dict[tuple, Dict] = {}

        def _eligible(p: Dict) -> bool:
            reac, prod = p.get("reac"), p.get("prod")
            ok_parse = bool(reac) and bool(prod) and not any(x is None for x in (reac or []) + (prod or []))
            return ok_parse and tgt in (prod or [])

        jobs: Dict[tuple, tuple] = {}
        for idx, p in enumerate(props):
            if not _eligible(p):
                continue
            raw_key = (tuple(sorted(p["reac"])), tuple(sorted(p["prod"])))
            if raw_key not in jobs:
                eq = p.get("rxn") or (f"{'.'.join(p['reac'])}>>{'.'.join(p['prod'])}")
                jobs[raw_key] = (f"pre_{idx}_{tgt}", eq, p.get("rationale"))

        def _run(job: tuple) -> Dict:
            row_id, eq, rationale = job
            try:
                return self._call_debater(debater, row_id=row_id, equation=eq, seed=seed,
                                          main_product=tgt, proposal_rationale=rationale,
                                          max_rounds=max_rounds)
            except Exception as e:
                return {"p_feasible": None, "verdict": None, "deciding_argument": f"error: {e!r}", "transcript": []}

        if jobs:
            if hasattr(debater, "llm"):
                try:
                    debater.llm(seed)
                    debater.llm(seed, effort=getattr(debater, "debater_effort", None),
                                model=getattr(debater, "debater_model", None))
                except Exception:
                    pass
            n_workers = max(1, min(int(getattr(self.cfg, "workers", 10) or 10), len(jobs)))
            if n_workers == 1:
                for k_, job in jobs.items():
                    seen_raw[k_] = _run(job)
            else:
                keys = list(jobs)
                with ThreadPoolExecutor(max_workers=n_workers) as ex:
                    for k_, res in zip(keys, ex.map(_run, [jobs[k_] for k_ in keys])):
                        seen_raw[k_] = res

        for idx, p in enumerate(props):
            if not _eligible(p):
                to_verify.append(p)
                continue
            dres = seen_raw[(tuple(sorted(p["reac"])), tuple(sorted(p["prod"])))]

            p_feas = dres.get("p_feasible")
            verdict_raw = dres.get("verdict")
            verdict_norm = str(verdict_raw or "").strip().lower()
            passed = bool(p_feas is not None and float(p_feas) >= threshold and verdict_norm != "infeasible")
            p["_pd_evaluated"] = True
            p["proposer_debate_p_feasible"] = p_feas
            p["proposer_debate_verdict"] = verdict_raw
            p["proposer_debate_deciding_argument"] = dres.get("deciding_argument")
            p["proposer_debate_transcript"] = dres.get("transcript") or []
            p["proposer_debate_rounds_used"] = dres.get("rounds_used", dres.get("rounds"))
            p["proposer_debate_calls"] = dres.get("calls")
            p["proposer_debate_passed"] = passed
            p["gated_by_proposer_debate"] = not passed
            if not passed:
                p["gated_stage"] = "pre_verifier"
                p["ok_parse"] = True
                p["right_product"] = True
                p["status"] = "gated_by_proposer_debate"
                p["reason"] = "gated_by_proposer_debate"
                p["rxn_original"] = p.get("rxn")
                gated.append(p)
            else:
                to_verify.append(p)

        return to_verify, gated

    def pre_verifier_tiered_debate_gate(
        self,
        target: str,
        props: List[Dict],
        debater,
        *,
        tier1_accept: float = 0.82,
        tier1_reject: float = 0.35,
        join_threshold: float = 0.72,
        max_rounds: int = 2,
        seed: int = 2026,
    ):
        """Run the tiered debate (Tier 1 referee screen, Tier 2 debate when unsure) on raw
        proposals before verification. Returns `(to_verify, gated)` where `gated` lines skip
        verification, CompleteRXN, and thermo annotation."""
        tgt = _flat_smi(canon(target) or target)
        model_name = getattr(self.cfg, "model", None)
        to_verify: List[Dict] = []
        gated: List[Dict] = []

        def _eligible(p: Dict) -> bool:
            reac, prod = p.get("reac"), p.get("prod")
            ok_parse = bool(reac) and bool(prod) and not any(x is None for x in (reac or []) + (prod or []))
            if not ok_parse:
                return False
            prod_c = [_flat_smi(canon(x) or x) for x in prod]
            return tgt in prod_c

        grouped: Dict[tuple, List[Dict]] = defaultdict(list)
        raw_order: List[tuple] = []
        for p in props:
            if not _eligible(p):
                to_verify.append(p)
                continue
            rkey = (
                tuple(sorted(_flat_smi(canon(x) or x) for x in (p.get("reac") or []))),
                tuple(sorted(_flat_smi(canon(x) or x) for x in (p.get("prod") or []))),
            )
            if rkey not in grouped:
                raw_order.append(rkey)
            grouped[rkey].append(p)

        jobs: List[tuple] = []
        for idx, rkey in enumerate(raw_order):
            grp = sorted(grouped[rkey], key=self.rank_key)
            grouped[rkey] = grp
            fams = sorted({proposer_family_of(item.get("source"), model_name) for item in grp})
            n_agree = len(fams)
            if all(item.get("skip_debate") for item in grp):
                for p in grp:
                    p["proposer_families"] = list(fams)
                    p["n_proposers_agree"] = int(n_agree)
                    p["_pd_evaluated"] = False
                    p["p_final"] = None
                    p["gate_tier"] = "skipped_heavy_precursor"
                    p["proposer_debate_verdict"] = "skipped_debate"
                    p["proposer_debate_deciding_argument"] = (
                        "Skipped LLM debate (heavy precursor above size cap); balance-checked and saved for audit."
                    )
                    p["early_exit_reason"] = p.get("skip_debate_reason") or "heavy_precursor"
                    p["proposer_debate_passed"] = False
                    p["gated_by_proposer_debate"] = False
                    to_verify.append(p)
                continue
            rep = grp[0]
            eq = rep.get("rxn") or (f"{'.'.join(rep['reac'])}>>{'.'.join(rep['prod'])}")
            meta = {"proposer_families": fams, "n_proposers_agree": n_agree}
            jobs.append((rkey, f"prev5_{idx}_{tgt}", eq, meta, fams, n_agree))

        def _run(job: tuple) -> Dict:
            _rkey, row_id, eq, meta, _fams, _n_agree = job
            try:
                if hasattr(debater, "tiered_gate"):
                    try:
                        return debater.tiered_gate(
                            row_id=row_id,
                            equation=eq,
                            main_product=tgt,
                            step_meta=meta,
                            seed=seed,
                            tier1_accept=tier1_accept,
                            tier1_reject=tier1_reject,
                            join_threshold=join_threshold,
                            max_rounds=max_rounds,
                            require_balanced=False,
                        )
                    except TypeError:
                        return debater.tiered_gate(
                            row_id=row_id,
                            equation=eq,
                            main_product=tgt,
                            step_meta=meta,
                            seed=seed,
                            tier1_accept=tier1_accept,
                            tier1_reject=tier1_reject,
                            join_threshold=join_threshold,
                            max_rounds=max_rounds,
                        )
                return debater(
                    row_id=row_id,
                    equation=eq,
                    main_product=tgt,
                    step_meta=meta,
                    seed=seed,
                    tier1_accept=tier1_accept,
                    tier1_reject=tier1_reject,
                    join_threshold=join_threshold,
                    max_rounds=max_rounds,
                )
            except Exception as e:
                return {
                    "p_final": None,
                    "p_feasible": None,
                    "verdict": None,
                    "deciding_argument": f"error: {e!r}",
                    "failure_category": None,
                    "gate_tier": "error",
                    "screen_p_feasible": None,
                    "debate_p_feasible": None,
                    "passed": False,
                    "early_exit_reason": "error",
                    "advocate_stance": None,
                    "critic_objection_strength": None,
                    "intervention_history": [],
                    "rounds_used": 0,
                    "calls": 0,
                    "transcript": [],
                    "referee_dossier_summary": None,
                }

        results: List[Dict] = []
        if jobs:
            if hasattr(debater, "llm"):
                try:
                    debater.llm(seed)
                    debater.llm(seed, effort=getattr(debater, "debater_effort", None),
                                model=getattr(debater, "debater_model", None))
                except Exception:
                    pass
            n_workers = max(1, min(int(getattr(self.cfg, "workers", 10) or 10), len(jobs)))
            if n_workers == 1:
                results = [_run(j) for j in jobs]
            else:
                with ThreadPoolExecutor(max_workers=n_workers) as ex:
                    results = list(ex.map(_run, jobs))

        for (rkey, _row_id, _eq, _meta, fams, n_agree), dres in zip(jobs, results):
            p_final = dres.get("p_final") if dres.get("p_final") is not None else dres.get("p_feasible")
            verdict = dres.get("verdict")
            verdict_norm = str(verdict or "").strip().lower()
            if "passed" in dres and dres["passed"] is not None:
                passed = bool(dres["passed"])
            else:
                passed = bool(p_final is not None and float(p_final) >= join_threshold and verdict_norm != "infeasible")
            for p in grouped[rkey]:
                p["proposer_families"] = list(fams)
                p["n_proposers_agree"] = int(n_agree)
                p["_pd_evaluated"] = True
                p["p_final"] = p_final
                p["gate_tier"] = dres.get("gate_tier")
                p["screen_p_feasible"] = dres.get("screen_p_feasible")
                p["debate_p_feasible"] = dres.get("debate_p_feasible")
                p["proposer_debate_p_feasible"] = p_final
                p["proposer_debate_verdict"] = verdict
                p["proposer_debate_deciding_argument"] = dres.get("deciding_argument")
                p["proposer_debate_failure_category"] = dres.get("failure_category")
                p["proposer_debate_passed"] = passed
                p["proposer_debate_rounds_used"] = dres.get("rounds_used", dres.get("rounds"))
                p["proposer_debate_calls"] = dres.get("calls")
                p["proposer_debate_transcript"] = dres.get("transcript") or []
                p["early_exit_reason"] = dres.get("early_exit_reason")
                p["advocate_stance"] = dres.get("advocate_stance")
                p["critic_objection_strength"] = dres.get("critic_objection_strength")
                p["intervention_history"] = dres.get("intervention_history") or []
                p["referee_dossier_summary"] = dres.get("referee_dossier_summary")
                p["gated_by_proposer_debate"] = not passed
                if not passed:
                    p["gated_stage"] = "pre_verifier"
                    p["ok_parse"] = True
                    p["right_product"] = True
                    p["status"] = "gated_by_proposer_debate"
                    p["reason"] = "gated_by_proposer_debate"
                    p["rxn_original"] = p.get("rxn")
                    gated.append(p)
                else:
                    to_verify.append(p)

        return to_verify, gated

    def post_verifier_debate_gate(
        self,
        target: str,
        props: List[Dict],
        debater,
        *,
        tier1_accept: float = 0.82,
        tier1_reject: float = 0.35,
        join_threshold: float = 0.72,
        max_rounds: int = 2,
        seed: int = 2026,
    ) -> List[Dict]:
        """Run the tiered debate (Tier 1 referee screen, Tier 2 debate when unsure) on sane,
        well-formed, non-replaced merged proposals after verification, thermo, and CompleteRXN annotation."""
        tgt = _flat_smi(canon(target) or target)
        jobs: List[tuple] = []
        for idx, p in enumerate(props):
            if p.get("replaced_by_repair"):
                continue
            if p.get("skip_debate"):
                p.setdefault("gate_tier", "skipped_heavy_precursor")
                p.setdefault("proposer_debate_verdict", "skipped_debate")
                p.setdefault("early_exit_reason", p.get("skip_debate_reason") or "heavy_precursor")
                continue
            if p.get("status") not in WELL_FORMED_STATUSES or not p.get("right_product"):
                continue
            precs = sorted({_flat_smi(canon(r) or r) for r in (p.get("reac") or []) if r} - {tgt})
            if not precs or step_sanity_problems(precs, self.is_leaf):
                continue
            eq = p.get("balanced_eq") or p.get("rxn") or f"{'.'.join(p['reac'])}>>{'.'.join(p['prod'])}"
            jobs.append((idx, p, f"postv5_{idx}_{tgt}", eq))

        def _run(job: tuple) -> Dict:
            _idx, p, row_id, eq = job
            try:
                if hasattr(debater, "tiered_gate"):
                    return debater.tiered_gate(
                        row_id=row_id,
                        equation=eq,
                        main_product=tgt,
                        step_meta=p,
                        seed=seed,
                        tier1_accept=tier1_accept,
                        tier1_reject=tier1_reject,
                        join_threshold=join_threshold,
                        max_rounds=max_rounds,
                    )
                return debater(
                    row_id=row_id,
                    equation=eq,
                    main_product=tgt,
                    step_meta=p,
                    seed=seed,
                    tier1_accept=tier1_accept,
                    tier1_reject=tier1_reject,
                    join_threshold=join_threshold,
                    max_rounds=max_rounds,
                )
            except Exception as e:
                return {
                    "p_final": None,
                    "p_feasible": None,
                    "verdict": None,
                    "deciding_argument": f"error: {e!r}",
                    "failure_category": None,
                    "gate_tier": "error",
                    "screen_p_feasible": None,
                    "debate_p_feasible": None,
                    "passed": False,
                    "early_exit_reason": "error",
                    "advocate_stance": None,
                    "critic_objection_strength": None,
                    "intervention_history": [],
                    "rounds_used": 0,
                    "calls": 0,
                    "transcript": [],
                    "referee_dossier_summary": None,
                }

        results: List[Dict] = []
        if jobs:
            if hasattr(debater, "llm"):
                try:
                    debater.llm(seed)
                    debater.llm(seed, effort=getattr(debater, "debater_effort", None),
                                model=getattr(debater, "debater_model", None))
                except Exception:
                    pass
            n_workers = max(1, min(int(getattr(self.cfg, "workers", 10) or 10), len(jobs)))
            if n_workers == 1:
                results = [_run(j) for j in jobs]
            else:
                with ThreadPoolExecutor(max_workers=n_workers) as ex:
                    results = list(ex.map(_run, jobs))

        for (_idx, p, _rid, _eq), dres in zip(jobs, results):
            p_final = dres.get("p_final") if dres.get("p_final") is not None else dres.get("p_feasible")
            verdict = dres.get("verdict")
            verdict_norm = str(verdict or "").strip().lower()
            if "passed" in dres and dres["passed"] is not None:
                passed = bool(dres["passed"])
            else:
                passed = bool(p_final is not None and float(p_final) >= join_threshold and verdict_norm != "infeasible")
            p["_pd_evaluated"] = True
            p["p_final"] = p_final
            p["gate_tier"] = dres.get("gate_tier")
            p["screen_p_feasible"] = dres.get("screen_p_feasible")
            p["debate_p_feasible"] = dres.get("debate_p_feasible")
            p["proposer_debate_p_feasible"] = p_final
            p["proposer_debate_verdict"] = verdict
            p["proposer_debate_deciding_argument"] = dres.get("deciding_argument")
            p["proposer_debate_failure_category"] = dres.get("failure_category")
            p["proposer_debate_passed"] = passed
            p["proposer_debate_rounds_used"] = dres.get("rounds_used", dres.get("rounds"))
            p["proposer_debate_calls"] = dres.get("calls")
            p["proposer_debate_transcript"] = dres.get("transcript") or []
            p["early_exit_reason"] = dres.get("early_exit_reason")
            p["advocate_stance"] = dres.get("advocate_stance")
            p["critic_objection_strength"] = dres.get("critic_objection_strength")
            p["intervention_history"] = dres.get("intervention_history") or []
            p["referee_dossier_summary"] = dres.get("referee_dossier_summary")
            p["gated_by_proposer_debate"] = not passed
            if not passed:
                # Preserve Verifier status (balanced/rebalanced/repaired) on post-verifier steps
                p["gated_stage"] = "post_verifier"
        return props

    # ------------------------------------------------------------------ score_and_fix (nothing thrown out)
    def debate_score(self, target: str, props: List[Dict], debater, *, tier1_accept: float = 0.82,
                     tier1_reject: float = 0.35, join_threshold: float = 0.72, max_rounds: int = 2,
                     seed: int = 2026) -> List[Dict]:
        """score_and_fix: debate score for lines that only exist after the Balance Check (repair-turn lines). Every
        sane well-formed line without a score gets one (Referee screen, Advocate/Critic debate when unsure), judged
        as balanced. Nothing is gated: p_final is the line's score."""
        tgt = _flat_smi(canon(target) or target)
        jobs: List[tuple] = []
        for idx, p in enumerate(props):
            if p.get("_pd_evaluated") or p.get("replaced_by_repair"):
                continue
            if p.get("skip_debate"):
                p.setdefault("gate_tier", "skipped_heavy_precursor")
                p.setdefault("proposer_debate_verdict", "skipped_debate")
                p.setdefault("early_exit_reason", p.get("skip_debate_reason") or "heavy_precursor")
                continue
            if p.get("status") not in WELL_FORMED_STATUSES or not p.get("right_product"):
                continue
            precs = sorted({_flat_smi(canon(r) or r) for r in (p.get("reac") or []) if r} - {tgt})
            if not precs or step_sanity_problems(precs, self.is_leaf):
                continue
            eq = p.get("balanced_eq") or p.get("rxn") or f"{'.'.join(p['reac'])}>>{'.'.join(p['prod'])}"
            jobs.append((p, f"sf_{idx}_{tgt}", eq))

        def _run(job: tuple) -> Dict:
            p, row_id, eq = job
            try:
                return debater.tiered_gate(row_id=row_id, equation=eq, main_product=tgt, step_meta=p, seed=seed,
                                              tier1_accept=tier1_accept, tier1_reject=tier1_reject,
                                              join_threshold=join_threshold, max_rounds=max_rounds,
                                              require_balanced=True)
            except Exception as e:
                return {"p_final": None, "verdict": None, "deciding_argument": f"error: {e!r}",
                        "gate_tier": "error", "passed": False, "transcript": []}

        if not jobs:
            return props
        n_workers = max(1, min(int(getattr(self.cfg, "workers", 10) or 10), len(jobs)))
        with ThreadPoolExecutor(max_workers=n_workers) as ex:
            results = list(ex.map(_run, jobs))
        for (p, _rid, _eq), dres in zip(jobs, results):
            p_final = dres.get("p_final") if dres.get("p_final") is not None else dres.get("p_feasible")
            p["_pd_evaluated"] = True
            p["p_final"] = p_final
            p["gate_tier"] = dres.get("gate_tier")
            p["screen_p_feasible"] = dres.get("screen_p_feasible")
            p["debate_p_feasible"] = dres.get("debate_p_feasible")
            p["proposer_debate_p_feasible"] = p_final
            p["proposer_debate_verdict"] = dres.get("verdict")
            p["proposer_debate_deciding_argument"] = dres.get("deciding_argument")
            p["proposer_debate_failure_category"] = dres.get("failure_category")
            p["proposer_debate_passed"] = bool(dres.get("passed"))      # information only in score_and_fix
            p["proposer_debate_rounds_used"] = dres.get("rounds_used", dres.get("rounds"))
            p["proposer_debate_calls"] = dres.get("calls")
            p["proposer_debate_transcript"] = dres.get("transcript") or []
            p["early_exit_reason"] = dres.get("early_exit_reason")
            p["advocate_stance"] = dres.get("advocate_stance")
            p["critic_objection_strength"] = dres.get("critic_objection_strength")
            p["intervention_history"] = dres.get("intervention_history") or []
            p["referee_dossier_summary"] = dres.get("referee_dossier_summary")
            p["gated_by_proposer_debate"] = False
        return props

    @staticmethod
    def needs_fix(p: Dict, fix_threshold: float) -> bool:
        """A clear failure of the debate: p <= fix_threshold or verdict 'infeasible', and no fix tried yet.
        A fix that still scores low is itself fixed in the next round of the fix loop."""
        if p.get("skip_debate") or p.get("p_final") is None or p.get("fix_attempted"):
            return False
        return float(p["p_final"]) <= fix_threshold or str(p.get("proposer_debate_verdict") or "").strip().lower() == "infeasible"

    def _is_failed_skip_debate(self, p: Dict, tgt: str) -> bool:
        """True when a debate-skipped (heavy-precursor) proposal fails the deterministic checks."""
        if not p.get("skip_debate"):
            return False
        if p.get("status") not in WELL_FORMED_STATUSES or not p.get("right_product"):
            return True
        tgt_flat = _flat_smi(canon(tgt) or tgt)
        precs = sorted({_flat_smi(canon(r) or r) for r in (p.get("reac") or []) if r} - {tgt_flat})
        if not precs or step_sanity_problems(precs, self.is_leaf):
            return True
        return False

    @staticmethod
    def _raw_key(target: str, p: Dict) -> Optional[tuple]:
        """Identity of a raw proposed line (same grouping as the proposer-stage debate)."""
        reac, prod = p.get("reac"), p.get("prod")
        if not reac or not prod or any(x is None for x in list(reac) + list(prod)):
            return None
        return (tuple(sorted(_flat_smi(canon(x) or x) for x in reac)), tuple(sorted(_flat_smi(canon(x) or x) for x in prod)))

    def debate_raw(self, target: str, props: List[Dict], debater, **kw) -> List[Dict]:
        """score_and_fix, step 1: the proposer-stage tiered debate (Referee screen, Advocate/Critic when unsure) on
        the raw lines, identical lines grouped and scored once, as a scorer: nothing is gated or dropped."""
        _to_verify, gated = self.pre_verifier_tiered_debate_gate(target, props, debater, **kw)
        for p in gated:
            p["gated_by_proposer_debate"] = False
            for k in ("gated_stage", "status", "reason"):
                p.pop(k, None)
        return props

    def _propose_score_and_fix(self, targets: List[Dict], raw_by_smi: Dict[str, List[Dict]], debater, *,
                               seed: int, tier1_accept: float, tier1_reject: float, join_threshold: float,
                               max_rounds: int, fix_threshold: float) -> Dict[str, List[Dict]]:
        """Proposer -> Debate scores every raw line (nothing thrown out) -> Fix: the clear failures go back to GPT
        with the debate's objection, and every fix is debated too -> Balance Check on all lines -> repair turn for
        the lines that fail (GPT lines, and every proposer's lines when repair_scope = all); well-formed repairs
        get a debate score -> labels -> merge."""
        c = self.cfg
        clean_h = getattr(c, "clean_hints", True)
        kw = dict(tier1_accept=tier1_accept, tier1_reject=tier1_reject, join_threshold=join_threshold,
                  max_rounds=max_rounds, seed=seed)

        # 1. Debate right after the Proposer: score every raw line
        per = []
        for t in targets:
            props = list(raw_by_smi.get(t["smiles"], []))
            if debater is not None:
                self.debate_raw(t["smiles"], props, debater, **kw)
            per.append([t, props])

        # 2. Fix loop: each round, the clear failures not yet tried (one per group of identical lines, originals and
        #    earlier fixes alike) go back to GPT with the debate's objection; every new fix is debated. Up to
        #    fix_rounds rounds; stops early when no line is left to fix.
        if self.llm is not None and debater is not None:
            for rnd in range(1, max(1, int(getattr(c, "fix_rounds", 1))) + 1):
                todo = []
                for t, props in per:
                    seen, cand = set(), []
                    for p in sorted(props, key=self.rank_key):
                        if not self.needs_fix(p, fix_threshold):
                            continue
                        key = self._raw_key(t["smiles"], p)
                        if key in seen:
                            continue
                        seen.add(key)
                        cand.append(p)
                    if cand:
                        todo.append((t, cand))
                if not todo:
                    break
                fixes = R.fix_round(todo, self.llm, self.system_prompt, workers=c.workers)
                n_new = 0
                for t, props in per:
                    tried = {self._raw_key(t["smiles"], p) for p in props if p.get("fix_attempted")}
                    for p in props:                     # identical copies of a tried line count as tried
                        if self._raw_key(t["smiles"], p) in tried:
                            p["fix_attempted"] = True
                    existing = {self._raw_key(t["smiles"], p) for p in props}
                    new, seen_new = [], set()
                    for p in fixes.get(t["smiles"]) or []:
                        key = self._raw_key(t["smiles"], p)
                        if key is None or key in existing or key in seen_new:
                            continue   # a fix that repeats a line already proposed adds nothing new
                        seen_new.add(key)
                        p["fix_round"] = rnd
                        new.append(p)
                    if new and debater is not None:
                        self.debate_raw(t["smiles"], new, debater, **kw)
                    props.extend(new)
                    n_new += len(new)
                print(f"  [fix round {rnd}: {sum(len(x[1]) for x in todo)} lines sent, {n_new} new fixes]", flush=True)

        # 3. Balance Check on every line (originals and fixes)
        for t, props in per:
            S.check_proposals(t["smiles"], t["name"], props, [])

        # 4. Repair turn for the lines that fail it; repaired lines are new, so the well-formed ones get a score
        #    Repair loop: round 1 repairs GPT's lines in their own conversation and the other lines in a separate
        #    call; later rounds send every line that still fails and has not had a repair, repairs included.
        #    Up to repair_rounds rounds; stops early when no line is left.
        if c.repair and self.llm is not None:
            scope_all = str(getattr(c, "repair_scope", "llm")).lower() == "all"
            R.repair_round(per, self.llm, self.system_prompt, c.k, c.hints, self.stock, c.workers,
                           clean_hints=clean_h, calls=c.calls_per_molecule)
            if scope_all:
                R.repair_external(per, self.llm, self.system_prompt, workers=c.workers)
            for rnd in range(2, max(1, int(getattr(c, "repair_rounds", 1))) + 1):
                n_jobs = R.repair_external(per, self.llm, self.system_prompt, workers=c.workers,
                                           any_source=True, gpt_only=not scope_all)
                print(f"  [repair round {rnd}: {n_jobs} molecules with lines to repair]", flush=True)
                if not n_jobs:
                    break
            if debater is not None:
                for t, props in per:
                    reps = [p for p in props if str(p.get("source") or "").startswith("llm_repair")
                            and not p.get("_pd_evaluated")]
                    if reps:
                        self.annotate(t["smiles"], reps)
                        self.debate_score(t["smiles"], reps, debater, **kw)

        # 5. labels (thermo, DORAnet rule, CompleteRXN signal) and merge of identical equations
        # Debate-skipped heavy-precursor proposals that fail Balance Check / sanity are dropped outright.
        out: Dict[str, List[Dict]] = {}
        for t, props in per:
            final = [
                p for p in props
                if not p.get("replaced_by_repair") and not self._is_failed_skip_debate(p, t["smiles"])
            ]
            replaced = [p for p in props if p.get("replaced_by_repair")]
            self.annotate(t["smiles"], final + replaced)
            out[t["smiles"]] = self._canonical_merge(final, t["smiles"]) + replaced
        return out

    # ------------------------------------------------------------------ merge & skeleton
    def _canonical_merge(self, final: List[Dict], tgt: str) -> List[Dict]:
        """Two-tier canonical merge:
        1. Deduplicate identical stoichiometric equations (`exact_rxn_key`), keeping full provenance
           and proposer families (never inflating agreement from multiple LLM calls or `rule_match`).
        2. Annotate `skeleton_key` agreement across well-formed steps without collapsing distinct
           stoichiometric processes.
        """
        grouped: Dict[str, List[Dict]] = defaultdict(list)
        for idx, p in enumerate(final):
            grouped[exact_rxn_key(p, idx=idx)].append(p)

        model_name = getattr(self.cfg, "model", None)
        merged: List[Dict] = []
        _DEBATE_META_KEYS = (
            "_pd_evaluated", "p_final", "gate_tier", "screen_p_feasible", "debate_p_feasible",
            "proposer_debate_p_feasible", "proposer_debate_verdict",
            "proposer_debate_deciding_argument", "proposer_debate_failure_category",
            "proposer_debate_passed", "proposer_debate_rounds_used", "proposer_debate_calls",
            "proposer_debate_transcript", "early_exit_reason", "advocate_stance",
            "critic_objection_strength", "intervention_history", "referee_dossier_summary",
            "gated_by_proposer_debate", "gated_stage",
        )
        for _k, plist in grouped.items():
            plist_sorted = sorted(plist, key=self.rank_key)
            rep = dict(plist_sorted[0])
            best_deb = None
            for cand in plist_sorted:
                if not cand.get("_pd_evaluated"):
                    continue
                if best_deb is None:
                    best_deb = cand
                    continue
                c_pass = bool(cand.get("proposer_debate_passed"))
                b_pass = bool(best_deb.get("proposer_debate_passed"))
                c_p = float(cand.get("p_final") if cand.get("p_final") is not None else -1.0)
                b_p = float(best_deb.get("p_final") if best_deb.get("p_final") is not None else -1.0)
                if (c_pass and not b_pass) or (c_pass == b_pass and c_p > b_p):
                    best_deb = cand
            if best_deb is not None and best_deb is not plist_sorted[0]:
                for dk in _DEBATE_META_KEYS:
                    if dk in best_deb:
                        rep[dk] = best_deb[dk]
            provenance: List[Dict] = []
            families_set = set()
            calls_seen = set()
            also_from: List[str] = list(rep.get("also_from") or [])

            for pos, item in enumerate(plist_sorted):
                src = item.get("source")
                fam = proposer_family_of(src, model_name)
                families_set.add(fam)
                if fam == "llm":
                    if item.get("llm_call") is not None:
                        calls_seen.add(int(item["llm_call"]))
                    for cno in item.get("also_llm_calls") or []:
                        if cno is not None:
                            calls_seen.add(int(cno))
                provenance.append({
                    "family": fam,
                    "source": src,
                    "proposal_id": item.get("proposal_id"),
                    "rank": item.get("rank"),
                    "raw_rxn": item.get("rxn_original") or item.get("rxn"),
                    "process": item.get("process"),
                    "rule_id": item.get("doranet_rule_id") or item.get("rule_id"),
                })
                if pos > 0 and src:
                    also_from.append(src)

            proposer_families = sorted(families_set)
            rep["provenance"] = provenance
            rep["proposer_families"] = proposer_families
            rep["n_proposers_agree"] = len(proposer_families)
            rep["also_from"] = also_from
            rep["llm_calls_seen"] = sorted(calls_seen)
            rep["skip_debate"] = all(bool(item.get("skip_debate")) for item in plist_sorted)
            rep["oversized"] = all(bool(item.get("oversized")) for item in plist_sorted)
            if not rep["skip_debate"]:
                rep.pop("skip_debate_reason", None)
            merged.append(rep)

        merged.sort(key=self.rank_key)

        # Tier 2: skeleton agreement across well-formed steps (informational metadata; never collapses steps)
        try:
            step_skeleton_key = _step_skeleton_key
        except Exception:
            step_skeleton_key = None

        if step_skeleton_key is not None:
            skel_fams: Dict[str, set] = defaultdict(set)
            skel_keys: Dict[int, str] = {}
            for idx, p in enumerate(merged):
                if p.get("status") in WELL_FORMED_STATUSES and p.get("right_product") and p.get("reac"):
                    skey = step_skeleton_key(p["reac"], tgt)
                    skel_keys[idx] = skey
                    skel_fams[skey].update(p.get("proposer_families") or [])
            for idx, p in enumerate(merged):
                if idx in skel_keys:
                    skey = skel_keys[idx]
                    fams = sorted(skel_fams[skey])
                    p["skeleton_key"] = skey
                    p["skeleton_proposer_families"] = fams
                    p["n_skeleton_agree"] = len(fams)
                else:
                    p.setdefault("skeleton_proposer_families", list(p.get("proposer_families") or []))
                    p.setdefault("n_skeleton_agree", len(p["skeleton_proposer_families"]))
        return merged

    # ------------------------------------------------------------------ main
    def _collect_all_proposers(self, targets: List[Dict]) -> Dict[str, List[Dict]]:
        """Run all enabled proposers concurrently across the frontier batch `targets`."""
        c = self.cfg
        clean_h = getattr(c, "clean_hints", True)
        cache_only = bool(getattr(c, "replay", False))

        use_llm = self.llm is not None
        use_dn = _norm_onoff(getattr(c, "doranet", "on")) == "on"
        use_az = str(getattr(c, "aizynth", "off") or "off").strip().lower() != "off"
        use_ibm = _norm_onoff(getattr(c, "ibmrxn", "on")) == "on"
        use_rc = _norm_onoff(getattr(c, "retrochimera", "on")) == "on"
        use_rt5 = _norm_onoff(getattr(c, "reactiont5", "on")) == "on"

        by_proposer: Dict[str, Dict[str, List[Dict]]] = {}

        def _run_llm() -> Dict[str, List[Dict]]:
            R.prefetch(targets, "broad", self.llm, self.system_prompt, c.k, c.hints, self.stock, c.workers,
                       clean_hints=clean_h, calls=c.calls_per_molecule)
            return {
                t["smiles"]: R.propose_llm(
                    t, "broad", self.llm, self.system_prompt, c.k, c.hints, self.stock,
                    clean_hints=clean_h, calls=c.calls_per_molecule,
                )
                for t in targets
            }

        def _run_doranet() -> Dict[str, List[Dict]]:
            from .hints import propose_doranet
            raw_k_dn = getattr(c, "doranet_k", None)
            raw_mpc_dn = getattr(c, "doranet_max_per_class", None)
            k_dn = None if raw_k_dn is None else int(raw_k_dn)
            mpc_dn = None if raw_mpc_dn is None else int(raw_mpc_dn)
            out_dn: Dict[str, List[Dict]] = {}
            for t in targets:
                try:
                    out_dn[t["smiles"]] = propose_doranet(
                        t["smiles"], stock=self.stock, max_per_class=mpc_dn, k=k_dn, clean=clean_h,
                    )
                except Exception as exc:
                    print(f"  [DORAnet error for {t['smiles']}: {exc!r}]", flush=True)
                    out_dn[t["smiles"]] = []
            return out_dn

        def _run_aizynth() -> Dict[str, List[Dict]]:
            R.prefetch_aizynth([t["smiles"] for t in targets])
            raw_az_k = getattr(c, "az_k", None)
            k_az = None if raw_az_k is None else int(raw_az_k)
            return {
                t["smiles"]: R.propose_aizynth(t, c.aizynth, self.stock, k_az, dropped_log=self.az_dropped)
                for t in targets
            }

        def _run_ibmrxn() -> Dict[str, List[Dict]]:
            from .external import prefetch_ibmrxn, propose_ibmrxn
            raw_k_ibm = getattr(c, "ibmrxn_k", None)
            k_ibm = None if raw_k_ibm is None else int(raw_k_ibm)
            prefetch_ibmrxn([t["smiles"] for t in targets], topn=max(30, k_ibm if k_ibm is not None else 30), cache_only=cache_only)
            out_ibm: Dict[str, List[Dict]] = {}
            for t in targets:
                try:
                    out_ibm[t["smiles"]] = propose_ibmrxn(
                        t, k=k_ibm, mode="on", cache_only=cache_only, stock=self.stock,
                    )
                except Exception as exc:
                    print(f"  [IBM RXN error for {t['smiles']}: {exc!r}]", flush=True)
                    out_ibm[t["smiles"]] = []
            return out_ibm

        def _run_retrochimera() -> Dict[str, List[Dict]]:
            from .external import prefetch_retrochimera, propose_retrochimera
            raw_k_rc = getattr(c, "retrochimera_k", None)
            k_rc = None if raw_k_rc is None else int(raw_k_rc)
            prefetch_retrochimera([t["smiles"] for t in targets], topn=max(50, k_rc if k_rc is not None else 50), cache_only=cache_only)
            out_rc: Dict[str, List[Dict]] = {}
            for t in targets:
                try:
                    out_rc[t["smiles"]] = propose_retrochimera(
                        t, k=k_rc, mode="on", cache_only=cache_only, stock=self.stock,
                    )
                except Exception as exc:
                    print(f"  [RetroChimera error for {t['smiles']}: {exc!r}]", flush=True)
                    out_rc[t["smiles"]] = []
            return out_rc

        def _run_reactiont5() -> Dict[str, List[Dict]]:
            from .external import prefetch_reactiont5, propose_reactiont5
            raw_k_rt5 = getattr(c, "reactiont5_k", None)
            k_rt5 = None if raw_k_rt5 is None else int(raw_k_rt5)
            prefetch_reactiont5([t["smiles"] for t in targets], topn=max(30, k_rt5 if k_rt5 is not None else 30), cache_only=cache_only)
            out_rt5: Dict[str, List[Dict]] = {}
            for t in targets:
                try:
                    out_rt5[t["smiles"]] = propose_reactiont5(
                        t, k=k_rt5, mode="on", cache_only=cache_only, stock=self.stock,
                    )
                except Exception as exc:
                    print(f"  [ReactionT5 error for {t['smiles']}: {exc!r}]", flush=True)
                    out_rt5[t["smiles"]] = []
            return out_rt5

        tasks = []
        if use_llm:
            tasks.append(("llm", _run_llm))
        if use_dn:
            tasks.append(("doranet", _run_doranet))
        if use_az:
            tasks.append(("aizynth", _run_aizynth))
        if use_ibm:
            tasks.append(("ibmrxn", _run_ibmrxn))
        if use_rc:
            tasks.append(("retrochimera", _run_retrochimera))
        if use_rt5:
            tasks.append(("reactiont5", _run_reactiont5))

        if len(tasks) == 1:
            name, fn = tasks[0]
            by_proposer[name] = fn()
        elif tasks:
            with ThreadPoolExecutor(max_workers=len(tasks)) as pool:
                futs = {name: pool.submit(fn) for name, fn in tasks}
                for name, fut in futs.items():
                    by_proposer[name] = fut.result()

        order = ("llm", "doranet", "aizynth", "ibmrxn", "retrochimera", "reactiont5")
        combined: Dict[str, List[Dict]] = {}
        for t in targets:
            smi = t["smiles"]
            props: List[Dict] = []
            for pname in order:
                if pname in by_proposer:
                    props.extend(by_proposer[pname].get(smi, []))
            combined[smi] = props
        return combined

    def propose_many(
        self,
        smiles_list: List[str],
        debate_stage: str = "posthoc",
        proposer_debate_threshold: Optional[float] = None,
        proposer_debate_max_rounds: Optional[int] = None,
        debater=None,
        seed: int = 2026,
        tier1_accept: Optional[float] = None,
        tier1_reject: Optional[float] = None,
        join_threshold: Optional[float] = None,
        fix_threshold: Optional[float] = None,
    ) -> Dict[str, List[Dict]]:
        """All one-step proposals for each molecule, verified, canonically merged, rated, best first.
        Originals that the repair turn corrected are kept (flag `replaced_by_repair`), after
        the other lines and outside the duplicate removal."""
        from rxnet.config import search_defaults
        s_def = search_defaults()
        if proposer_debate_threshold is None:   # threshold defaults from rxnet.yaml
            proposer_debate_threshold = float(s_def["proposer_debate_threshold"])
        if proposer_debate_max_rounds is None:
            proposer_debate_max_rounds = int(s_def["proposer_debate_max_rounds"])
        if tier1_accept is None:
            tier1_accept = float(s_def["debate_tier1_accept"])
        if tier1_reject is None:
            tier1_reject = float(s_def["debate_tier1_reject"])
        if join_threshold is None:
            join_threshold = float(s_def["join_threshold"])

        targets, seen = [], set()
        for s in smiles_list:
            c = canon(s)
            if c and c not in seen:
                seen.add(c)
                targets.append({"name": self.name_of(c), "smiles": c, "known_sets": []})
        if not targets:
            return {}

        raw_by_smi = self._collect_all_proposers(targets)
        if debate_stage == "score_and_fix":
            if fix_threshold is None:
                fix_threshold = float(s_def["fix_threshold"])
            return self._propose_score_and_fix(
                targets, raw_by_smi, debater, seed=seed, tier1_accept=float(tier1_accept),
                tier1_reject=float(tier1_reject), join_threshold=float(join_threshold),
                max_rounds=int(proposer_debate_max_rounds), fix_threshold=float(fix_threshold))
        c = self.cfg
        clean_h = getattr(c, "clean_hints", True)

        per = []
        gated_by_smi: Dict[str, List[Dict]] = {}
        for t in targets:
            props = list(raw_by_smi.get(t["smiles"], []))
            if debate_stage == "proposer_tiered" and debater is not None:
                to_verify, gated = self.pre_verifier_tiered_debate_gate(
                    t["smiles"], props, debater,
                    tier1_accept=float(tier1_accept),
                    tier1_reject=float(tier1_reject),
                    join_threshold=float(join_threshold),
                    max_rounds=int(proposer_debate_max_rounds),
                    seed=seed,
                )
                S.check_proposals(t["smiles"], t["name"], to_verify, [])
                props = to_verify
                gated_by_smi[t["smiles"]] = gated
            elif debate_stage == "proposer" and debater is not None:
                to_verify, gated = self.pre_verifier_proposer_debate(
                    t["smiles"], props, debater,
                    threshold=proposer_debate_threshold,
                    max_rounds=proposer_debate_max_rounds,
                    seed=seed,
                )
                S.check_proposals(t["smiles"], t["name"], to_verify, [])
                props = to_verify + gated
            else:
                S.check_proposals(t["smiles"], t["name"], props, [])
            per.append([t, props])

        if c.repair and self.llm is not None:
            R.repair_round(per, self.llm, self.system_prompt, c.k, c.hints, self.stock, c.workers,
                           clean_hints=clean_h, calls=c.calls_per_molecule)
            if debater is not None and debate_stage in ("proposer_tiered", "proposer"):
                for entry in per:
                    t, props = entry
                    new_repairs = [
                        p for p in props
                        if str(p.get("source") or "") == "llm_repair"
                        and not p.get("_pd_evaluated")
                        and not p.get("replaced_by_repair")
                    ]
                    if not new_repairs:
                        continue
                    rep_set = {id(p) for p in new_repairs}
                    if debate_stage == "proposer_tiered":
                        re_pass, re_gated = self.pre_verifier_tiered_debate_gate(
                            t["smiles"],
                            new_repairs,
                            debater,
                            tier1_accept=float(tier1_accept),
                            tier1_reject=float(tier1_reject),
                            join_threshold=float(join_threshold),
                            max_rounds=int(proposer_debate_max_rounds),
                            seed=seed,
                        )
                        for p in re_gated:
                            p["gated_stage"] = "repair_redebate"
                        gated_by_smi.setdefault(t["smiles"], []).extend(re_gated)
                        entry[1] = [p for p in props if id(p) not in rep_set] + re_pass
                    else:
                        re_pass, re_gated = self.pre_verifier_proposer_debate(
                            t["smiles"],
                            new_repairs,
                            debater,
                            threshold=proposer_debate_threshold,
                            max_rounds=proposer_debate_max_rounds,
                            seed=seed,
                        )
                        for p in re_gated:
                            p["gated_stage"] = "repair_redebate"
                        entry[1] = [p for p in props if id(p) not in rep_set] + re_pass + re_gated

        out = {}
        for t, props in per:
            final = [
                p for p in props
                if not p.get("replaced_by_repair") and not self._is_failed_skip_debate(p, t["smiles"])
            ]
            replaced = [p for p in props if p.get("replaced_by_repair")]
            self.annotate(t["smiles"], final + replaced)
            merged = self._canonical_merge(final, t["smiles"])
            if debate_stage == "post_verifier_tiered" and debater is not None:
                self.post_verifier_debate_gate(
                    t["smiles"],
                    merged,
                    debater,
                    tier1_accept=float(tier1_accept),
                    tier1_reject=float(tier1_reject),
                    join_threshold=float(join_threshold),
                    max_rounds=int(proposer_debate_max_rounds),
                    seed=seed,
                )
            gated_list = gated_by_smi.get(t["smiles"]) or []
            merged_gated = self._canonical_merge(gated_list, t["smiles"]) if gated_list else []
            out[t["smiles"]] = merged + merged_gated + replaced
        return out

    def propose(self, smiles: str, **kwargs) -> List[Dict]:
        return self.propose_many([smiles], **kwargs).get(canon(smiles), [])

    @property
    def usd(self) -> float:
        return self.llm.usd if self.llm is not None else 0.0

_SMALL_REDOX_SPECIES = {canon(s) for s in ("O", "[H][H]", "O=O", "N#N") if canon(s)}


def _step_skeleton_key(reactants: List[str], target_smi: str) -> str:
    tgt = _flat_smi(canon(target_smi) or target_smi)
    precs = sorted({_flat_smi(canon(r) or r) for r in (reactants or []) if r} - {tgt})
    non_redox = [p for p in precs if p not in _SMALL_REDOX_SPECIES]
    return ".".join(non_redox if non_redox else precs) + ">>" + tgt
