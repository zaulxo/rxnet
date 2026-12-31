# rxnet user guide

This guide covers installing rxnet, checking that it works, running it, and reading the results.
For what happens inside a run, see [HOW_IT_WORKS.md](HOW_IT_WORKS.md). For every setting, see
[SETTINGS.md](SETTINGS.md).

## 1. Install (once per computer)

You need:

- **Windows** with **Python 3.11** ([python.org](https://www.python.org/downloads/release/python-3119/)).
  Tick "Add python.exe to PATH" during setup. Newer Python versions do not work with some of the models.
- **Git** ([git-scm.com](https://git-scm.com/download/win)).
- About **10 GB** of free disk space on `C:` and an internet connection.
- An **OpenAI API key** (platform.openai.com → API keys).

Then:

1. Get the code: `git clone https://github.com/zaulxo/rxnet.git`, or copy the folder from a stick.
2. Double-click **`install.bat`**. It takes 30 to 90 minutes. At the end it asks for your OpenAI key and
   stores it in `.env` next to `rxnet.bat`.
3. Run **`rxnet.bat selftest`**. Every line should say PASS (see section 2).

What the installer does:

| Part | Where it goes | Size |
|---|---|---|
| main Python environment (RDKit, thermo, DORAnet, CRB/RB models, ReactionT5 code) | `%LOCALAPPDATA%\rxnet\.venv` | 1.7 GB |
| ReactionT5 model weights | `%USERPROFILE%\.cache\huggingface` | 0.7 GB |
| CompleteRXN code, checkpoint and SynRBL environment | `%LOCALAPPDATA%\rxnet\external\CompleteRxn-Benchmarking`, `checkpoints`, `.venv_completerxn` | 0.9 GB |
| AiZynthFinder + USPTO models | `%LOCALAPPDATA%\rxnet\external\.venv_az`, `aizynth_data` | 1.8 GB |
| IBM RXN (rxn-sandbox, Pistachio model) | `%LOCALAPPDATA%\rxnet\external\rxn-sandbox` | 1.6 GB |
| RetroChimera (Syntheseus) and its weights | `%LOCALAPPDATA%\rxnet\external\.venv_retrochimera`, `syntheseus_cache` | 2.6 GB |
| paths of all of the above | `%LOCALAPPDATA%\rxnet\rxnet.env` | - |
| **total** | | **about 9.3 GB** |

The environments live on the computer and not in the code folder, because a Python environment only works
on the computer that created it. You can carry the code folder from one computer to another and run
`install.bat` once on each.

Installer options (`install.bat <option>`):

| Option | What it does |
|---|---|
| `--check` | shows what is installed, changes nothing |
| `--dry-run` | prints what it would do |
| `--core`, `--completerxn`, `--aizynth`, `--ibmrxn`, `--retrochimera`, `--reactiont5` | installs only that part (to repair one) |
| `--home <folder>` | installs somewhere else than `%LOCALAPPDATA%\rxnet` (or set `RXNET_HOME`) |
| `--no-prompt` | does not ask for the API key |

If one part fails to install, the others still install and rxnet runs without the missing generator.
The installer lists the failed parts at the end. Run it again with that part's option.

## 2. Check that it works

| Command | What it checks | Cost | Time |
|---|---|---|---|
| `rxnet.bat doctor` | that every part is installed and starts (one line per part: OK, WARN, FAIL) | free | ~1 min |
| `rxnet.bat selftest` | runs every tool once for real on ethyl acetate, with fresh caches | free | ~5 min |
| `rxnet.bat selftest --quick` | the same without the three slow model generators | free | ~2 min |
| `rxnet.bat selftest --gpt` | also sends one small request to the OpenAI API | under $0.01 | +5 s |

The first start of each model is the slow part (IBM RXN and RetroChimera take about 1.5 minutes each).

## 3. Run it

### Three ways to start

| Way | How |
|---|---|
| Menu | double-click `rxnet.bat` |
| Command line | `rxnet.bat <command> ...` (below) |

### Commands

| Command | What it does |
|---|---|
| `rxnet.bat network "styrene"` | builds the full reaction network for a target (the main use) |
| `rxnet.bat explore "acetone"` | one step back only: every proposer's suggestions with their Balance Check result, without the debate |
| `rxnet.bat routes app_runs\<run folder>` | lists complete routes from a finished network |
| `rxnet.bat runs` | lists past runs and opens their reports |
| `rxnet.bat doctor` / `selftest` | checks (section 2) |

The target can be a name (`"acetic acid"`, looked up in the local lists, then PubChem / OPSIN) or a SMILES
(`CC(=O)O`).

### Common options for `network`

| Option | Example | Meaning |
|---|---|---|
| `--depth N` | `--depth 2` | stop after N steps back from the target (default: no limit) |
| `--max-usd X` | `--max-usd 3` | budget cap for this run (default $10) |
| `--stock S` | `--stock wide` | feedstock list: `narrow` (default), `wide`, `renewable`, `ch4_co2`, or a CSV path |
| `--parallel N` | `--parallel 5` | molecules expanded per round (default 10) |
| `--doranet on/off`, `--aizynth off/raw/reranked`, `--ibmrxn on/off`, `--retrochimera on/off`, `--reactiont5 on/off` | `--ibmrxn off` | switch a generator off |
| `--calls-per-molecule N`, `--k N` | `--calls-per-molecule 2` | LLM calls per molecule, and reactions asked for per call |
| `--fix-threshold X` | `--fix-threshold 0.5` | debate score at or below which the LLM tries a fix |
| `--route-score product/weakest` | | how a route is scored |
| `--join-threshold X`, `--min-lead X` | | leave out low-scoring steps / stop expanding weak leads |
| `--debate-stage proposer_tiered` | | use the debate as a gate instead of a score, for this run |
| `--replay` | | use only answers already in the cache: free, but nothing new is asked |

Command-line options change one run only. To change a default, edit `rxnet.yaml` (see SETTINGS.md).

### Recipes

- **Quick look at one molecule:** `rxnet.bat explore "phenol"`.
- **A first network:** `rxnet.bat network "phenol" --depth 2 --max-usd 3`.
- **A full network:** `rxnet.bat network "phenol"`. It expands the most promising molecules first and runs
  until nothing is left or the budget cap is reached.
- **A smaller run:** `--calls-per-molecule 2 --parallel 5`, or switch off the generators that add little
  for small molecules (`--ibmrxn off --reactiont5 off`).

### Time and caching

- Each round takes a few minutes, and a whole network takes hours. **Keep the computer awake**, because a
  run slows to a crawl in standby.
- Answers are cached in `cache\`, so repeating a run is much cheaper, and debate verdicts are reused across
  runs as well.
- Every run that pays for calls adds a row to `runs_final\COST_LEDGER.csv`.

## 4. Read the results

Each run writes a folder `app_runs\<date>_<time>_<kind>_<target>\`:

| File | Content |
|---|---|
| `report.md` | readable summary: result, best steps, settings, notes (start here) |
| `network.png` | picture of the network: target, intermediates, feedstocks, open molecules |
| `rxnet_<target>.xlsx` | Excel: molecules, all reactions, settings, summary |
| `steps.csv` | one row per proposed reaction (also the ones that did not join) |
| `nodes.csv` | one row per molecule |
| `edges.csv` | one row per (step, precursor) link of the joined network |
| `network.json`, `network_raw.json` | everything, for programs (`raw` = before the final labelling) |
| `rxnet_effective.yaml` | the exact settings and feedstock list the run used |
| `llm_calls.jsonl` | every LLM request and answer, with its token counts |

### The headline

The console and `report.md` start with either

- **TARGET SOLVABLE FROM BOUGHT LIST**, with the **best route p** (product of the step scores along the
  best route, 0 to 1) and the minimum number of steps, or
- **TARGET NOT SOLVABLE FROM BOUGHT LIST**: no chain of joined steps reaches the feedstock list yet (often
  because the depth limit or the money cap stopped the search first).

### Columns of `steps.csv` (and the "All reactions" sheet)

| Column | Meaning |
|---|---|
| id, proposal id | step number, and which proposer line it came from (L1.3 = LLM call 1 line 3, F.… = fix of …, X.… or R… = repair of …) |
| molecule | the product this step makes |
| equation | the balanced equation (or the line as proposed if it could not be balanced) |
| source, proposer families, n proposers agree | who proposed it, and how many different generators proposed the same reaction |
| status | Balance Check result: `balanced`, `rebalanced`, `repaired` (CompleteRXN added species), `unverified`, `rejected` |
| reason | why, for anything not balanced |
| CompleteRXN signal | whether the CompleteRXN models agree with the equation (a label) |
| dG_298, dG_best, dG_best T/P, energy class | reaction Gibbs energy at 298 K and at the best temperature and pressure. `needs energy input` if dG_best > +50 kJ/mol (a label, never a rejection) |
| gate tier, screen p, p final | how the debate scored it (`screen_accept`, `screen_reject`, `debate_r1/r2`, `advocate_conceded`), the screen p, and the final score |
| verdict, deciding argument, failure category | the Referee's verdict and main reason |
| in network | whether the step joined the network |
| solvable from bought | whether the step lies on a route that reaches the feedstock list |

### `nodes.csv`

smiles, name, depth (steps from the target), leaf (on the feedstock list), expanded, number of
proposals, solvable from bought, **best route p** (best product of step scores down to the feedstocks),
min steps to bought.

## 5. Troubleshooting

| Problem | Fix |
|---|---|
| `rxnet is not installed on this computer yet` | run `install.bat` on this computer |
| `No Python at 'C:\Users\<someone else>\...'` | an environment made on another computer. Run `install.bat` here |
| `OPENAI_API_KEY not found` / doctor WARN "placeholder" | put `OPENAI_API_KEY=sk-...` in `.env` next to `rxnet.bat` |
| `STOP: the OpenAI API refused the key (HTTP 401)` | the key is wrong, expired or has no credit: make a new one |
| a generator shows FAIL in `doctor` | `install.bat --<generator>` (for example `--aizynth`), then `doctor` again |
| `[IBM RXN unavailable ...]` during a run | IBM RXN gave up after two failures and the run continues without it. Check it with `selftest` |
| the run is extremely slow | the computer went to standby, or many molecules are open. Use `--parallel 5` or `--depth` |
| `budget cap reached` | the budget cap stopped the run, and the results so far are written. Raise `--max-usd` if you need more |
| the target name is not found | give the SMILES instead |

Set `RXNET_SELFTEST_TRACE=1` before `selftest` to see full error messages.

## 6. Updating

`git pull` in the code folder. If `requirements.txt` or `setup_dependencies.py` changed, run `install.bat`
again: it reuses the environments that already work and installs what changed. Then run `rxnet.bat selftest`.
