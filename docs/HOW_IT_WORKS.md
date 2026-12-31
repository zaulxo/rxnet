# How rxnet works

This document describes exactly what one rxnet run does with the default settings (`rxnet.yaml`,
`debate_stage: score_and_fix`). Every number below is a setting or a constant in the code, and the file
that holds it is named so that you can check it.

![How one rxnet run works](img/pipeline.png)

## The idea in one paragraph

rxnet builds a **reaction network** backwards from a target chemical to a list of bought feedstocks. For each
molecule that still has to be made, six independent generators propose one-step reactions. An LLM debate
**scores** every proposal from 0 to 1 and never throws one out. Proposals it scores very low are sent back to
the LLM with the debate's objection, to be **fixed**, for up to 10 rounds. Code with no AI then checks that every reaction
is a real, balanced equation, and repairs what it can. Every well-formed reaction joins the network with its
score. The search always expands the most promising open molecule next, scoring a route as the **product of
its step scores**, until nothing is left or the money cap is reached. At the end, an exact calculation says
which molecules, and so which routes, can really be made from the feedstocks.

## 1. Start of a run

- **Target.** A name is turned into a SMILES by looking it up in the local lists (`stocks/*.csv`), then
  PubChem / OPSIN (`rxnet/names.py`). A SMILES is used as given.
- **Bought list.** The molecules that count as available (`stocks/bought.csv`, option `narrow`): 18 feedstocks
  (methane, ethane, ethylene, propylene, butane, 1,3-butadiene, isobutylene, benzene, toluene, o- and
  p-xylene, naphthalene, methanol, acetylene, nitric acid, sulfuric acid, hydroxylamine, hydrogen cyanide)
  and 10 co-reagents (water, hydrogen, oxygen, CO, CO₂, ammonia, nitrogen, HCl, chlorine, hydrogen peroxide).
  Other lists: `wide`, `renewable`, `ch4_co2`, or any CSV with `name, smiles, role`. The co-reagents are
  always added. Nothing else counts as bought.

## 2. The search loop

The target is the first **open** molecule. Each round:

1. **Pick.** The up-to-10 open molecules with the highest **lead value** (section 9) are expanded together
   (`search.parallel`).
2. **Propose → Group → Debate → Fix → Balance Check → Repair → Label and merge → Join**, described in
   sections 3 to 8, for all picked molecules at once.
3. The precursors of the joined steps that are not on the bought list become new open molecules.

The search stops when no open molecule is left (`search.min_lead` is 0, so every open molecule is eventually
expanded), when the depth limit is reached (`search.max_depth`, none by default), or when the money cap is
reached (`limits.ultimate_budget_usd`, $10). Because the most promising molecules are always expanded first,
stopping early still leaves the best part of the network explored.

## 3. Propose: six generators

All six run in parallel for each picked molecule (`rxnet/proposers/engine.py`).

| Generator | What it is | Lines per molecule | Filter |
|---|---|---|---|
| **GPT** (`gpt-6-luna`, medium effort) | 5 independent calls (`proposer.calls_per_molecule`), each asking for up to 40 one-step reactions (`proposer.k`) in the format `ROUTE n: reactants>>target \| process \| rationale`. The prompt (`rxnet/prompts/proposer.md`) includes **DORAnet hints**: up to 8 reaction classes whose rules fire on the target, with rule IDs and example precursors. | up to 5 × 40, and identical lines are merged across the calls | identical lines across calls merged |
| **DORAnet** | 386 hand-written SMARTS reaction rules applied backwards, with helper molecules (water, H₂, O₂, …) filling the other reactant slots | all valid (`doranet.k: null`) | no exotic elements the target lacks; precursors > 2 × target + 8 heavy atoms are sorted last, skip LLM debate & repair, and still go through Balance Check & logging; sorted by exact atom balance, then share of bought precursors |
| **AiZynthFinder** | USPTO expansion policy (template-based neural network), top 200 suggestions | all valid (`aizynth.az_k: null`) | re-ranked by 0.5 × (log10 prior + 6)/6 + 0.5 × share of precursors that are bought or small (≤ 4 heavy atoms) |
| **IBM RXN** | rxn-sandbox transformer trained on Pistachio (beam width ≥ 30) | all valid (`ibmrxn.k: null`) | drops the target among reactants and ≥ 3 copies of one species; strips inert solvents (DCM, THF, DMF, DMSO, MeCN, ether, toluene); oversized precursors (> 2 × target + 8 heavy atoms) are kept after normal ones, skip LLM debate & repair, and still go through Balance Check & logging |
| **RetroChimera** | Syntheseus RetroChimeraDeNovo (Microsoft, top-50) | all valid (`retrochimera.k: null`) | parse + de-duplicate |
| **ReactionT5** | `sagawa/ReactionT5v2-retrosynthesis` (HuggingFace, beam width ≥ 30) | all valid (`reactiont5.k: null`) | same as IBM RXN |

The trained models (AiZynthFinder, IBM RXN, RetroChimera, ReactionT5v2) learned from patent and
laboratory chemistry. They are at their best on drug-like molecules and much weaker on small bulk
chemicals, where many of their proposals do not survive the Balance Check. For bulk targets most of the
network comes from the LLM and from DORAnet.

## 4. Group

Proposals that describe the same reaction (same reactants and products after canonical SMILES, ignoring
stereochemistry) are grouped and scored once. The number of **different generators** that proposed it
(`n proposers agree`) is kept. Several GPT calls count as one generator.

## 5. Debate: scores every line, throws nothing out

Code: `rxnet/debate/engine.py` (`tiered_gate`), prompts in `rxnet/prompts/`. Every grouped proposal that
can be read and makes the target is scored.

**What the agents see.** The equation with molecular formulas and coefficients, which product is the
target, and that the atom balance has not been verified yet. The Referee also sees a **dossier**: whether
the raw equation balances, the reaction Gibbs energy if it already balances, and an RDKit hazard checklist.
**Nobody sees which generator proposed the line or how many agreed**, so the score is about the chemistry,
not the source.

**Tier 1, referee screen (one call, medium effort).** The referee returns p between 0 and 1, a verdict (feasible,
uncertain, infeasible) and its deciding argument.

- p ≥ 0.82 and feasible → that p is the score (`search.debate_tier1_accept`).
- p ≤ 0.35, infeasible, and only one generator proposed it → that p is the score
  (`search.debate_tier1_reject`).
- Anything else → Tier 2.

**Tier 2, debate (at most 2 rounds).** The Advocate argues for the reaction and the Critic argues against it
(both at low effort, and they see the equation only, not the dossier). The referee scores the exchange with the
dossier. The debate ends early when the Critic's objection is weak, when the Referee is confident
(p ≤ 0.35 or ≥ 0.80), when no new evidence comes up, when the Referee closes it, or when p changes by less
than 0.08 between rounds. If the Advocate concedes and only one generator proposed the line, the score is
0.08. If several did, the referee checks the concession.

The final p is the line's **score**. In the default design it never removes a line: a low score only means
the line is explored last. Verdicts are cached and reused across runs
(`post_debate.share_tool2_cache_across_runs`).

## 6. Fix: the debate's objections go back to GPT

Lines scored **p ≤ 0.35** or judged **infeasible** (`search.fix_threshold`) go into the fix loop. Each round, one GPT call
per molecule lists up to 15 of them, each with the debate's main objection (the Referee's deciding argument,
or the Critic's last objection). GPT must **keep the line's main starting material** (the reactant that
supplies most of the target's carbon skeleton) and correct the reaction around it (reagents, co-reactants,
co-products, conditions, what is formed), or answer NOFIX. It may not swap in a route from other starting
materials, which the generators propose anyway (`rxnet/proposers/prompts.py`, `FIX_DEBATE_USER`).

A fix that repeats a line already proposed is dropped. A new fix is debated like any other line. The
original keeps its own score. Each line is sent once, and a fix that still scores low is sent in the next
round. The loop runs up to `proposer.fix_rounds` rounds (10) and stops early when no low-scored line
is left. Every fix is debated as well, so more rounds cost more.

## 7. Balance Check: no LLM

Code: `rxnet/verifier/balance.py` (`verify`). Every line (originals and fixes) goes through these steps in
order:

1. **Readable and sensible.** All SMILES parse, ions are paired into salts, the target is among the
   products and not among the reactants, no H₂ with O₂, no oxidant with H₂, no ammonia formed next to an
   oxidant, species on both sides cancel, and "A to A" is rejected.
2. **Balanced as written** → `balanced`.
3. **Whole-number coefficients** (at most 8) on the species already written → `rebalanced`.
4. **CompleteRXN** (Vogel, Noordsij, Pidko and Weber, NeurIPS 2026, arXiv:2605.00222) fills in missing species with four methods:
   CRB and RB (transformer models) and SynRBL (two rule-based variants). A completion is admitted if at
   least two methods agree and one of them is CRB or RB, or if CRB alone gives a valid one → `repaired`.
   If only RB or only SynRBL gives one → `unverified`. If none does → `rejected`, with the exact atom
   imbalance as the reason. By default only lines that fail steps 2 and 3 reach this step. With
   `completerxn_scope: all` every line does, and an admitted completion that differs from the balanced or
   rescaled line replaces it (`repaired`).
5. **Chemistry rules** on admitted equations: charge, valence, Bredt's rule, ring strain, regiochemistry (via
   RXNMapper). Any rule that fires → `unverified`.
6. **Final atom and charge re-check** of the stored equation. A failure makes the line `rejected`.

`balanced`, `rebalanced` and `repaired` are **well-formed**. This check proves that the bookkeeping is right
(atoms and charge add up, the molecules exist). It does not prove that the reaction happens, which is what
the debate score estimates.

## 8. Repair, labels, merge, join

**Repair.** Lines that end `rejected` or `unverified` go into the repair loop (`proposer.repair`,
`proposer.repair_scope: all`). In round 1, GPT's own lines are repaired in the same conversation (up to 10 per
call); lines from the other generators and failed fixes are listed in a separate call (up to 15 per molecule).
Each later round sends, per molecule, up to 15 lines that still fail and were not sent yet, failed repairs
included. The loop runs up to `proposer.repair_rounds` rounds (10) and stops early when no line is left.
Repairs go through the Balance Check, and well-formed repairs get a debate score (now judged as balanced
equations, with the Balance Check result in the dossier). The original is kept in `steps.csv`, marked as
replaced, and never joins.

**Labels** (information only, never remove a line, `rxnet/thermo.py`, `rxnet/verifier/completerxn.py`):

- the reaction Gibbs energy at 298 K and at the best temperature (298 to 1100 K) and pressure (0.2 to 30 bar),
  with the energy class `favourable`, `equilibrium-limited` or `needs energy input` (best ΔG above +50 kJ/mol),
- whether a DORAnet rule reproduces the disconnection,
- the CompleteRXN signal: whether the four CompleteRXN methods agree with the equation.

**Merge.** Identical equations (after reducing coefficients, normalising salts and cancelling spectators) are
merged. The provenance of every generator is kept, and the merged line keeps the best debate result.

**Join.** A line joins the network if it is well-formed, has a debate score, and has no radicals (except NO,
NO₂, O₂), no bare atoms, and no charged species that are not bought. With `search.join_threshold: 0`, low
scores join too. The step's debate p is its score.

## 9. Lead value: what is expanded next

For each open molecule, the lead value is the best path quality from the target down to it
(`rxnet/search/network.py`, `lead_values`). The target starts at 1. Each step on the path contributes

  step quality = p × 0.85^(other open precursors of that step) × 0.5 (if the precursor is an isomer of the
  product) × max(0.5, 1 − 0.005 × heavy atoms of the precursor),

and with `search.route_score: product` a path's value is the **product** of its step qualities. The highest
lead values are expanded first. Long chains and weak steps are expanded late, but none is excluded.

## 10. After the search: the solvable network

An exact fixed-point calculation over the joined steps (`compute_solvable_subgraph`) works out:

- which molecules can be made from the bought list (a molecule is solvable if at least one joined step makes
  it and all of that step's precursors are solvable, and bought molecules are solvable by definition),
- the **best route p** of each molecule: the best value over the steps that make it, where a step's value is
  its p times the best route p of each precursor (the product over the whole synthesis tree),
- the minimum number of steps down to bought molecules.

The headline "TARGET SOLVABLE FROM BOUGHT LIST, best route p = …" is this calculation for the target. Listing
individual routes (`search.post_join_routes`), a second debate on whole routes (`post_debate.mode`) and a
literature check (`literature.check`) exist but are off by default.

## 11. What the numbers mean, and what they do not

- **p is an LLM's estimate** of how likely the step works as written. It is calibrated only by the prompts.
  Nobody has measured it against laboratory or literature truth for this design. Read it as a ranking, not as
  a probability you can quote.
- **Well-formed is not feasible.** The Balance Check guarantees atoms and charge add up. It cannot know whether
  a reaction runs.
- **Runs are not identical.** GPT samples its answers, so two runs of the same target share only part of
  their reactions. Caching makes repeated runs cheaper, and also makes them less independent.
- **No stereochemistry.** SMILES are compared without stereo, so two stereoisomers count as one molecule.
- **Thermodynamic data cover only some reactions.** They come from tabulated values and group contribution,
  and they are often missing for larger molecules.
- **The trained generators are weak for small molecules** (section 3).

## Code map

| Part | File |
|---|---|
| command line, menu, doctor | `rxnet/cli.py`, and the self-test in `rxnet/selftest.py` |
| settings | `rxnet.yaml`, `rxnet/config.py` |
| proposers, grouping, fix, repair, merge | `rxnet/proposers/engine.py`, `llm_proposer.py`, `prompts.py`, `hints.py` (DORAnet), `aizynth.py`, `external.py` (IBM RXN, RetroChimera, ReactionT5) |
| debate | `rxnet/debate/engine.py`, prompts in `rxnet/prompts/` |
| Balance Check | `rxnet/verifier/balance.py`, `completerxn.py`, `chem_rules.py` |
| labels | `rxnet/thermo.py`, `rxnet/labels.py` |
| search, solvable network, outputs | `rxnet/search/network.py`, `outputs.py`, `excel.py` |
| LLM client, cost guard, ledger | `rxnet/llm.py`, `rxnet/budget.py`, `rxnet/ledger.py`, `config/prices.yaml` |
| installer | `install.bat`, `setup_dependencies.py` |
