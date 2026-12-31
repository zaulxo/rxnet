# rxnet settings (`rxnet.yaml`)

All defaults live in [`rxnet.yaml`](../rxnet.yaml). Every run writes the settings it actually used to
`rxnet_effective.yaml` in its run folder. Command-line options (see the [user guide](USER_GUIDE.md)) change
one run only, and editing `rxnet.yaml` changes the default. To use a whole other settings file, set
`RXNET_CONFIG` to its path.

## proposer: the LLM generator

| Key | Default | Meaning |
|---|---|---|
| `model` | `gpt-6-luna` | the OpenAI model used for proposing, fixing, repairing and the debate. Token prices are in `config/prices.yaml` |
| `effort` | `medium` | reasoning effort of the proposer and the Referee |
| `system_prompt` | `rxnet/prompts/proposer.md` | the proposer's instructions |
| `k` | 40 | reactions asked for per call |
| `calls_per_molecule` | 5 | independent calls per molecule. Identical lines are merged |
| `hints` | true | add DORAnet reaction-class hints to the prompt |
| `clean_hints` | true | the hints give rule IDs and example precursors only, with no process names |
| `repair` | true | repair loop for lines that fail the Balance Check |
| `fix_rounds` | 10 | rounds of the fix loop. Each round, lines still scored low get one LLM fix, and the loop stops early when none is left |
| `repair_rounds` | 10 | rounds of the repair loop. Each round, lines still failing the Balance Check get one LLM repair |
| `repair_scope` | `all` | `all`: lines from every generator and failed fixes are repaired. `llm`: only the LLM's own lines |
| `workers` | 10 | parallel requests to the API |

## The other generators

| Key | Default | Meaning |
|---|---|---|
| `doranet.mode` | `"on"` | DORAnet rule generator on/off |
| `doranet.k` | null | at most this many DORAnet lines per molecule (null = every valid line) |
| `doranet.max_per_class` | null | at most this many lines per reaction class (null = no cap) |
| `aizynth.mode` | `reranked` | `off`, `raw` (policy order) or `reranked` (prior + share of bought precursors) |
| `aizynth.az_k` | null | AiZynthFinder lines kept per molecule, out of its top 200 (null = every valid line) |
| `ibmrxn.mode`, `ibmrxn.k` | `"on"`, null | IBM RXN on or off, and how many lines are kept after the filter (null = all of them) |
| `retrochimera.mode`, `retrochimera.k` | `"on"`, null | RetroChimera on or off, and how many lines are kept (null = all of them) |
| `reactiont5.mode`, `reactiont5.k` | `"on"`, null | ReactionT5v2 on or off, and how many lines are kept after the filter (null = all of them) |

Write `"on"` and `"off"` with quotes, otherwise YAML reads them as true and false.

## stock: what counts as bought

| Key | Default | Meaning |
|---|---|---|
| `stock.feedstock` | `narrow` | `narrow` (= `stocks/bought.csv`, 18 feedstocks), `wide`, `renewable`, `ch4_co2`, or a path to a CSV with `name, smiles, role` |
| `stock.bought_list` | `stocks/bought.csv` | the file whose `co-reagent` rows (water, H₂, O₂, CO, CO₂, NH₃, N₂, HCl, Cl₂, H₂O₂) are added to every option |

## completerxn

| Key | Default | Meaning |
|---|---|---|
| `completerxn` | `"on"` | the CompleteRXN agreement label on each step. The Balance Check uses CompleteRXN to complete equations whatever this says |
| `completerxn_scope` | `unbalanced` | `unbalanced`: CompleteRXN completes only the lines that do not balance as written or by rescaling. `all`: every line goes through CompleteRXN, and an admitted completion that differs replaces the line. If CompleteRXN gives none, the line stays as it was |
| `completerxn_batch.max_batch` | 32 | reactions per CRB/RB batch (lower it if memory runs out) |

## search: debate, fix, network and search

| Key | Default | Meaning |
|---|---|---|
| `debate_stage` | `score_and_fix` | `score_and_fix`: the debate scores every line right after the generators, low scores go into the fix loop and nothing is thrown out. `proposer_tiered`: the debate is a gate before the Balance Check. `post_verifier_tiered`, `proposer`, `posthoc` and `off` are other variants |
| `join_threshold` | 0.0 | lowest debate score that joins the network (0 = every well-formed scored line) |
| `fix_threshold` | 0.35 | a line with this score or less, or the verdict infeasible, goes into the fix loop |
| `route_score` | `product` | a route's score is the product of its step scores, or the score of its weakest step. It also decides what is expanded next |
| `debate_tier1_accept` | 0.82 | a screen score at or above this, with the verdict feasible, is final and there is no debate |
| `debate_tier1_reject` | 0.35 | a screen score at or below this, infeasible and from one generator only, is final and there is no debate |
| `proposer_debate_max_rounds` | 2 | maximum Advocate/Critic rounds |
| `proposer_debate_threshold` | 0.65 | only for `debate_stage: proposer` |
| `search_priority` | `a6` | only for `debate_stage: posthoc` |
| `min_lead` | 0.0 | open molecules with a lower lead value are not expanded (0 = all are, best first) |
| `parallel` | 10 | molecules expanded per round |
| `max_depth` | null | maximum steps back from the target (null = no limit) |
| `max_expansions` | null | maximum molecules expanded in total (null = no limit) |
| `post_join_routes` | false | also list complete routes after the search (otherwise: graph output only) |
| `beam`, `max_routes` | 8, 60 | when routes are listed: candidates kept per molecule, and routes kept in total |
| `objective_weights` | | only for `search_priority: objective` |
| `thresholds_note` | | free text copied into each run's settings |

## post_debate: optional second debate on finished routes

| Key | Default | Meaning |
|---|---|---|
| `mode` | `"off"` | `a6` (one Referee) or `a3` (debate) on routes after the search |
| `seeds` | [2026, 42, 137] | the judgement is repeated with these seeds and averaged |
| `judge_scope` | `routes` | judge the steps of routes only, or `all` steps |
| `debater_effort` | `low` | reasoning effort of the advocate and the critic, in this debate and in the main one |
| `share_tool2_cache_across_runs` | true | reuse debate verdicts from earlier runs. This is cheaper, but it makes repeated runs less independent |
| `debater_model` | null | another model for the advocate and the critic (null = the same one as the proposer) |

## literature

| Key | Default | Meaning |
|---|---|---|
| `check` | false | look each joined step up in Europe PMC or Crossref after the search |
| `source`, `max_steps` | `europepmc`, 40 | where to search, and how many steps at most |

## limits: money

| Key | Default | Meaning |
|---|---|---|
| `ultimate_budget_usd` | 10.0 | the budget cap of a run. When it is reached the run stops cleanly and writes its results |
| `max_usd_depth1`, `max_usd_network` | null | separate caps for `explore` and `network` (null = use the cap above) |

## Environment variables

| Variable | Meaning |
|---|---|
| `RXNET_HOME` | where the environments are installed (default `%LOCALAPPDATA%\rxnet`) |
| `RXNET_CONFIG` | another settings file instead of `rxnet.yaml` |
| `OPENAI_API_KEY` | normally read from `.env`. A variable of that name in the environment wins |
| `RXNET_SELFTEST_TRACE` | `1` shows the full errors in `rxnet.bat selftest` |
