"""One label vocabulary for every user-facing output of rxnet.

Internal status codes stay as they are (saved runs use them); everything a user reads (CLI,
report.md, CSV, Excel) goes through this module.
"""
from __future__ import annotations

from typing import Dict, Optional

# ----------------------------------------------------------------------------- step status (verifier = well-formedness check)
STATUS_DISPLAY: Dict[str, str] = {
    "balanced": "as written",
    "rebalanced": "rescaled",
    "repaired": "completed (CompleteRXN)",
    "unverified": "held back",
    "rejected": "rejected",
    "gated_by_proposer_debate": "rejected by debate",
    "gated_by_debate_v5": "rejected by debate",
}
REPLACED_BY_REPAIR = "replaced by repair"
WELL_FORMED = ("balanced", "rebalanced", "repaired")


def status_display(status: Optional[str], replaced_by_repair: bool = False) -> str:
    """User-facing name of a step's status. An original line that the repair turn corrected is shown as
    'replaced by repair' whatever its internal status was."""
    if replaced_by_repair:
        return REPLACED_BY_REPAIR
    s = str(status or "")
    return STATUS_DISPLAY.get(s, s or "unknown")


def step_status_display(step: Dict) -> str:
    return status_display(step.get("status"), bool(step.get("replaced_by_repair")))


def is_well_formed(status: Optional[str]) -> bool:
    return status in WELL_FORMED


WELL_FORMED_BADGE = "WELL-FORMED"

# ----------------------------------------------------------------------------- route labels
PLAUSIBLE, UNCERTAIN, CONTESTED = "plausible", "uncertain", "contested"
DISCOVERY_CANDIDATE = "discovery candidate"
NEEDS_ENERGY_INPUT = "needs energy input"
ROUTE_LABELS = (PLAUSIBLE, UNCERTAIN, CONTESTED)

# the referee's own bands (prompts: 0.35 / 0.65)
CONTESTED_BELOW = 0.35
PLAUSIBLE_FROM = 0.65


def feasibility_label(weakest_p: Optional[float]) -> str:
    """plausible >= 0.65, uncertain 0.35-0.65, contested < 0.35 (from the weakest route step's A3 mean p)."""
    if weakest_p is None:
        return UNCERTAIN
    p = float(weakest_p)
    if p < CONTESTED_BELOW:
        return CONTESTED
    if p >= PLAUSIBLE_FROM:
        return PLAUSIBLE
    return UNCERTAIN


# ----------------------------------------------------------------------------- energy classes
ENERGY_FAVOURABLE = "favourable"
ENERGY_EQUILIBRIUM = "equilibrium-limited"
ENERGY_NEEDS_INPUT = NEEDS_ENERGY_INPUT

# ----------------------------------------------------------------------------- literature status
LIT_FOUND, LIT_NOT_FOUND, LIT_NOT_CHECKED = "found", "not found", "not checked"

# ----------------------------------------------------------------------------- Post-hoc debate arms
ARM_DISPLAY: Dict[str, str] = {
    "A3": "debate (2 rounds)",
    "A3_nofacts": "debate (2 rounds), no CompleteRXN facts",
    "A6": "single referee",
    "S0": "CompleteRXN alone",
}


def arm_display(arm: Optional[str]) -> str:
    a = str(arm or "")
    return ARM_DISPLAY.get(a, a or "not judged")


# ----------------------------------------------------------------------------- proposal source
def source_display(p: Dict) -> str:
    """LLM call 1 / DORAnet / AiZynthFinder / IBM RXN / RetroChimera / ReactionT5v2 / repair of <id>."""
    src = str(p.get("source") or "")
    low = src.lower()
    if low.startswith("doranet"):
        return "DORAnet"
    if low.startswith("aizynth"):
        return "AiZynthFinder"
    if low.startswith("ibmrxn"):
        return "IBM RXN"
    if low.startswith("retrochimera"):
        return "RetroChimera"
    if low.startswith("reactiont5"):
        return "ReactionT5v2"
    if low.startswith("llm_fix"):
        return f"fix of {p.get('fixes_id')}" if p.get("fixes_id") is not None else "fix"
    if low.startswith("llm_repair") or p.get("fixes_id") is not None:
        return f"repair of {p.get('fixes_id')}" if p.get("fixes_id") is not None else "repair"
    if p.get("llm_call"):
        return f"LLM call {p['llm_call']}"
    return src or "unknown"


def route_score_label(gs: Dict) -> str:
    """Name of the target's best route value: product of step scores, or weakest step (bottleneck)."""
    return "best route p (product of steps)" if (gs or {}).get("route_score") == "product" else "best bottleneck p"


# ----------------------------------------------------------------------------- report notes
REPORT_NOTES = (
    "How to read this report. Six proposers run in parallel for each molecule: the LLM (with DORAnet rule-class "
    "hints), DORAnet, AiZynthFinder, IBM RXN, RetroChimera and ReactionT5v2. In this mode the debate runs before "
    "the Balance Check and acts as a gate. The referee screen accepts a line at p >= 0.82 and rejects it at "
    "p < 0.35, unless more than one proposer suggested it, and sends the rest to a debate between an advocate and "
    "a critic. Neither of them sees which proposer suggested the line or how many agreed. The referee also sees a "
    "dossier with the atom balance, the thermodynamics and an RDKit hazard list. Lines that pass the gate go "
    "through the Balance Check (atoms, charge, chemistry rules, CompleteRXN completion), and lines that fail it "
    "get a repair turn and are checked and scored again. Identical equations are merged, keeping every proposer "
    "that suggested them. Steps at or above the join threshold enter the network, which is searched best first "
    "under the run's budget cap. A fixed-point calculation over the joined steps gives target solvability, the "
    "best route value and the minimum number of steps to bought feedstocks (nodes.csv and edges.csv). "
    "'Needs energy input' means the best Gibbs energy over 298-1100 K and 0.2-30 bar is above +50 kJ/mol. It is a "
    "label, never a rejection. 'Matches a DORAnet rule' is information only and never counts as proposer agreement."
)

REPORT_NOTES_SCORE_AND_FIX = (
    "How to read this report. Six proposers run in parallel for each molecule: the LLM (several calls, with "
    "DORAnet rule-class hints), DORAnet, AiZynthFinder, IBM RXN, RetroChimera and ReactionT5v2. Identical lines "
    "are grouped, and the debate then scores every line without throwing any out. A referee screens each line, "
    "and an advocate and a critic debate the ones it is unsure about. Neither of them sees which proposer "
    "suggested the line or how many agreed. The referee also sees a dossier with the raw atom balance, the "
    "thermodynamics and an RDKit hazard list. Lines scored at or below the fix threshold, or judged infeasible, "
    "go back to the LLM with the debate's objection, to be corrected around the same main starting material. "
    "Every fix is debated too, and the original keeps its own score. Every line then goes through the Balance "
    "Check (atoms, charge, chemistry rules, CompleteRXN completion), and lines that fail it get a repair turn and "
    "are checked and scored again. Every well-formed scored line joins the network with its debate p as its "
    "score. A route's score is the product of its step scores, and the search expands best first under the run's "
    "budget cap. A fixed-point calculation over the joined steps gives target solvability, the best route value "
    "and the minimum number of steps to bought feedstocks (nodes.csv and edges.csv). 'Needs energy input' means "
    "the best Gibbs energy over 298-1100 K and 0.2-30 bar is above +50 kJ/mol. It is a label, never a rejection. "
    "'Matches a DORAnet rule' is information only and never counts as proposer agreement."
)


def report_notes(debate_stage: Optional[str]) -> str:
    """The 'how to read this report' note for the design the run used."""
    return REPORT_NOTES_SCORE_AND_FIX if debate_stage == "score_and_fix" else REPORT_NOTES
