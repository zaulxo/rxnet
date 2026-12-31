"""Prompt templates and parsers for the rxnet LLM proposer."""
from __future__ import annotations

import re
from typing import Dict, List, Optional

from rxnet.chem import canon


USER_BROAD = """Target: {name} (SMILES: {smiles})

Propose up to {k} distinct one-step reactions whose product is the target (the final step of a route), covering as many reaction classes as chemically possible (including direct C-H functionalization, coupling of raw bulk feedstocks, and speculative or uphill activation). Do not stop after only a few routes.
{hints}
Output one line per reaction, best first, and nothing else:
ROUTE <n>: <reactant SMILES joined by '.'>>{smiles} | <process name> | <one-line rationale>

Rules:
- The product of every reaction must be the target, {smiles}.
- Write every consumed reactant explicitly, including H2O, O2, H2, CO, CO2, NH3. Catalysts and solvents are not reactants.
"""

_OLD_TAG_WORDS = ("industrial", "literature", "hypothetical", "untagged")
_LINE = re.compile(r"ROUTE\s*\d+\s*:\s*(?P<rxn>[^|\n]+?)\s*(?:\|(?P<rest>[^\n]*))?$", re.I | re.M)


def _frags(side: str) -> Optional[List[str]]:
    out = []
    for frag in side.split("."):
        frag = frag.strip()
        if not frag:
            continue
        c = canon(frag)
        if c is None:
            m = re.match(r"^(\d+)\s*(.*)$", frag)
            if m:
                count = int(m.group(1))
                sub_c = canon(m.group(2))
                if sub_c is not None:
                    out.extend([sub_c] * count)
                    continue
            return None
        out.append(c)
    return out or None


def _split_side(side: str) -> Optional[List[str]]:
    return _frags(side.replace("`", ""))


def parse_broad(text: str) -> List[Dict]:
    out = []
    for rank, m in enumerate(_LINE.finditer(text or ""), 1):
        rxn = m.group("rxn").strip().strip("`")
        rest = [x.strip() for x in (m.group("rest") or "").split("|")]
        process = rest[0] if rest else ""
        more = rest[1:]
        if len(more) >= 2 and more[0].strip("` ").lower() in _OLD_TAG_WORDS:
            more = more[1:]
        rationale = " | ".join(more)
        reac = prod = None
        if ">>" in rxn:
            left, right = rxn.split(">>", 1)
            reac, prod = _split_side(left), _split_side(right)
        out.append({"rxn": rxn, "reac": reac, "prod": prod, "process": process, "rationale": rationale, "rank": rank})
    return out


def broad_messages(system_prompt: str, name: str, smiles: str, k: int, hints: str = "") -> List[Dict]:
    hint_txt = ("\n" + hints.strip() + "\n") if hints else ""
    return [{"role": "system", "content": system_prompt.strip()},
            {"role": "user", "content": USER_BROAD.format(name=name, smiles=smiles, k=k, hints=hint_txt)}]


REPAIR_USER = """A deterministic well-formedness check tested your reactions for {name} ({smiles}).
These lines did not pass (your original line number, the reaction, the reason):
{failures}

Correct each of these lines: fix the SMILES, the stoichiometry, or add the missing co-reactants and
co-products. Answer every listed line with its corrected version, using its original line number,
and nothing else:
FIX <original line number>: <reactant SMILES joined by '.'>>{smiles} | <process name> | <one-line rationale>
"""

_FIX = re.compile(r"(?:FIX|ROUTE)\s*(?P<n>\d+)\s*:\s*(?P<rxn>[^|\n]+?)\s*(?:\|(?P<rest>[^\n]*))?$", re.I | re.M)


def parse_repair(text: str) -> List[Dict]:
    out = []
    for i, m in enumerate(_FIX.finditer(text or ""), 1):
        line = f"ROUTE {m.group('n')}: {m.group('rxn')}" + (f" | {m.group('rest')}" if m.group("rest") else "")
        parsed = parse_broad(line)
        if not parsed:
            continue
        p = parsed[0]
        p["rank"] = i
        p["fixes_rank"] = int(m.group("n"))
        out.append(p)
    return out


def _plain_reason(reason: str) -> str:
    r = str(reason or "")
    if r == "wrong_product":
        return "the product is not the target"
    if r == "smiles_unparsable":
        return "a SMILES string could not be parsed"
    if "Unbalanced" in r or "unbalanced" in r:
        tail = r.split("Unbalanced:")[-1] if "Unbalanced:" in r else r
        return f"atoms do not balance ({tail.strip()[:60]})"
    if r.startswith("corrected by verifier"):
        return "only balances after the verifier guessed missing species: " + r.split(":", 1)[-1].strip()[:90]
    if r.startswith("completerxn "):
        return "unverified stoichiometric completion (write explicit balanced co-reactants and co-products): " + r[:90]
    return r[:120] or "failed a chemistry rule"


def repair_messages(first_messages: List[Dict], first_answer: str, name: str, smiles: str, failed: List[Dict]) -> List[Dict]:
    lines = [f"- line {p.get('rank')}: {p.get('rxn')}  -> {_plain_reason(p.get('reason'))}" for p in failed]
    return list(first_messages) + [
        {"role": "assistant", "content": first_answer},
        {"role": "user", "content": REPAIR_USER.format(name=name, smiles=smiles, failures="\n".join(lines))},
    ]


# ----------------------------------------------------------------------------- repair of other proposers' lines
REPAIR_EXT_USER = """Other retrosynthesis tools proposed the one-step reactions below to make {name} ({smiles}).
A deterministic well-formedness check did not accept them (line number, reaction, reason):
{failures}

Correct each line: fix the SMILES or the stoichiometry, add the missing co-reactants and co-products, or replace
laboratory reagents by the species that actually take part. Keep the chemistry of the line where you can.
Answer every listed line with its corrected version, using its line number, and nothing else:
FIX <line number>: <reactant SMILES joined by '.'>>{smiles} | <process name> | <one-line rationale>
"""


def repair_ext_messages(system_prompt: str, name: str, smiles: str, failed: List[Dict]) -> List[Dict]:
    lines = [f"- line {i}: {p.get('rxn')}  -> {_plain_reason(p.get('reason'))}" for i, p in enumerate(failed, 1)]
    return [{"role": "system", "content": system_prompt.strip()},
            {"role": "user", "content": REPAIR_EXT_USER.format(name=name, smiles=smiles, failures="\n".join(lines))}]


# ----------------------------------------------------------------------------- fix of lines the debate scored low
FIX_DEBATE_USER = """A panel of chemists debated proposed one-step reactions that should make {name} ({smiles}).
They judged the lines below unlikely to work as written. For each line you get the proposed reaction and the
panel's main objection:
{failures}

For each line, keep its main starting material (the reactant that supplies most of the target's carbon skeleton)
and correct the reaction around it so that it answers the objection: change the reagents or co-reactants, add
missing co-reactants and co-products, or change the conditions or what is formed so that the target is the
product. Do not replace the line by a different route from other starting materials; other routes are proposed
separately. Write every consumed reactant explicitly. If the line cannot be corrected around its main starting
material, answer NOFIX for it.
Answer every listed line, using its line number, and nothing else:
FIX <line number>: <reactant SMILES joined by '.'>>{smiles} | <process name> | <one-line rationale>
NOFIX <line number>: <one-line reason>
"""


def _objection(p: Dict) -> str:
    """The panel's main objection to a line: referee's deciding argument, else the critic's last objection."""
    arg = str(p.get("proposer_debate_deciding_argument") or "").strip()
    if not arg:
        for turn in reversed(p.get("proposer_debate_transcript") or []):
            if str(turn.get("role", "")).upper() == "CRITIC":
                arg = str(turn.get("text") or "").strip()
                break
    fc = str(p.get("proposer_debate_failure_category") or "").strip()
    out = (arg or "judged infeasible")[:400].replace("\n", " ")
    return out + (f" [category: {fc}]" if fc and fc != "none" else "")


_NOFIX = re.compile(r"^\s*NO\s*FIX\b.*$", re.I | re.M)


def parse_fix(text: str) -> List[Dict]:
    """FIX lines of a fix answer (NOFIX lines dropped first: 'NOFIX 3:' must not read as 'FIX 3:')."""
    return [p for p in parse_repair(_NOFIX.sub("", text or "")) if p.get("reac") and p.get("prod")]


def fix_messages(system_prompt: str, name: str, smiles: str, lines_in: List[Dict]) -> List[Dict]:
    lines = [f"- line {i}: {p.get('rxn') or p.get('balanced_eq')}  (p = {float(p.get('p_final') or 0):.2f})\n"
             f"    objection: {_objection(p)}" for i, p in enumerate(lines_in, 1)]
    return [{"role": "system", "content": system_prompt.strip()},
            {"role": "user", "content": FIX_DEBATE_USER.format(name=name, smiles=smiles, failures="\n".join(lines))}]
