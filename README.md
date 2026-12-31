<h1 align="center">rxnet</h1>

<p align="center">
  Reaction network discovery for bulk and specialty chemicals.<br>
  From a target molecule back to the feedstocks you can buy, with every step balanced and scored.
</p>

<p align="center">
  <img alt="Python 3.11" src="https://img.shields.io/badge/python-3.11-3776AB?logo=python&logoColor=white">
  <img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-0F766E">
  <img alt="Generators" src="https://img.shields.io/badge/generators-6-B45309">
  <img alt="CI" src="https://github.com/zaulxo/rxnet/actions/workflows/ci.yml/badge.svg">
</p>

<p align="center">
  <img src="docs/img/network.png" alt="A whole reaction network: about fifteen hundred small blue dots, each a molecule, joined by fine lines into fans around a single red dot in the middle, which is the target." width="880">
</p>
<p align="center"><sub>
  A network that <code>rxnet network</code> built for acetic acid. Every dot is a molecule, every hairline
  a reaction link, and the red dot in the middle is the target. Molecules closer to the target are drawn
  darker. Co-reagents such as water and oxygen are left out, because they link to almost everything.
</sub></p>

---

## What rxnet does

Give it a target, either a name such as `acetic acid` or a SMILES string. rxnet works backwards one step
at a time until every branch ends in a molecule on the bought list, and writes the whole network out as a
spreadsheet, as graph tables and as JSON.

- **Six generators propose reactions, not one.** An LLM with reaction-class hints, DORAnet's SMARTS rules,
  AiZynthFinder, IBM RXN, RetroChimera and ReactionT5v2 all run on every molecule. Identical proposals are
  merged, and each reaction remembers which generators found it.
- **Every reaction is scored by a blind debate.** A referee model scores each one, and the uncertain ones
  go to a short exchange between an advocate and a critic. None of them is told which generator proposed
  the reaction or how many agreed.
- **Weak reactions are sent back, not deleted.** A low score goes to the LLM together with the objection,
  which has to correct the reaction around the same main starting material or say that it cannot.
- **The chemistry is checked without an LLM.** Atoms and charge have to balance, missing co-reactants and
  co-products are completed with CompleteRXN, chemistry rules are applied, and every step gets a reaction
  Gibbs energy over realistic process conditions.
- **The search is best first and has a budget.** The most promising open molecules are expanded first, so
  a run that stops at its cap still leaves the best part of the network explored.
- **Everything is auditable.** Every proposal is written out, the failed ones as well, with the reason, the
  score, the verdict and the argument behind it.

## How one round works

<p align="center">
  <img src="docs/img/pipeline.png" alt="Diagram of one round: the target goes to six generators, then behind a blind wall to the debate that scores every reaction, then to the check without an LLM, after which the reactions join the network. Two loops go back to the LLM: a fix loop for low scores and a repair loop for failed checks, each up to ten rounds. A return line starts the next round with the most promising open molecules." width="860">
</p>
<p align="center"><sub>
  One round. Circles are LLM steps and squares are plain code. Well formed means the atoms and the charge
  add up, which is not the same as the reaction being possible. The details are in
  <a href="docs/HOW_IT_WORKS.md">docs/HOW_IT_WORKS.md</a>.
</sub></p>

1. **Propose.** The six generators run in parallel for the molecules picked this round.
2. **Score.** Identical reactions are grouped and scored once, between 0 and 1.
3. **Fix.** Reactions at or below the fix threshold, or judged infeasible, go back to the LLM, for up to
   ten rounds. Each fix is scored like any other reaction, and the original keeps its own score.
4. **Check.** The Balance Check reads the equation, pairs ions into salts, balances it as written or by
   rescaling, completes it with CompleteRXN when it has to, and applies the chemistry rules.
5. **Repair.** What fails the check goes back to the LLM, again for up to ten rounds, and is checked again.
6. **Join.** Every well-formed scored reaction joins the network with its score, and its precursors become
   the open molecules of the next round.

### What the numbers mean, and what they do not

- A score is a language model's estimate of how plausible a step is. Read it as a ranking. It has not been
  calibrated against laboratory or literature outcomes.
- The Balance Check proves the bookkeeping, not the chemistry. A balanced equation can still be a reaction
  that nobody can run.
- Two runs of the same target are not identical, because the LLM samples its answers. Caching makes
  repeated runs cheaper and also less independent.
- Stereochemistry is dropped, so two stereoisomers count as one molecule.
- The four trained generators learned from patent and laboratory chemistry, and they are much weaker on
  small bulk molecules than on drug-like ones.

## Installation

Once per computer. You need:

- **Python 3.11** (on Windows, tick "Add python.exe to PATH" and keep the `py` launcher). Newer versions
  do not work with some of the models.
- **Git**, about **10 GB** of free disk space and an internet connection.
- An **OpenAI API key** for the LLM generator, the debate, the fixes and the repairs.

Windows, by double-click or from a console:

```bat
install.bat
```

macOS and Linux:

```bash
python3.11 setup_dependencies.py
```

The first install downloads the models and takes 30 to 90 minutes. Useful options:

```bat
install.bat --check               REM show what is installed, change nothing
install.bat --dry-run             REM print the commands without running them
install.bat --core --aizynth      REM install only these parts
install.bat --home .              REM put the environments inside the code folder
```

If one part fails, the others still install and rxnet runs without that generator. The installer lists the
failed parts at the end, and you run it again with that part's option.

What gets installed where:

| Part | Where | Size |
|---|---|---|
| main environment (RDKit, thermo, DORAnet, CompleteRXN models, ReactionT5v2) | `%LOCALAPPDATA%\rxnet\.venv` | 1.7 GB |
| ReactionT5v2 weights | `%USERPROFILE%\.cache\huggingface` | 0.7 GB |
| CompleteRXN code, checkpoint and SynRBL environment | `%LOCALAPPDATA%\rxnet\external` | 0.9 GB |
| AiZynthFinder and the USPTO models | `%LOCALAPPDATA%\rxnet\external` | 1.8 GB |
| IBM RXN (rxn-sandbox, Pistachio model) | `%LOCALAPPDATA%\rxnet\external` | 1.6 GB |
| RetroChimera through Syntheseus | `%LOCALAPPDATA%\rxnet\external` | 2.6 GB |

The environments live outside the code folder, because a Python environment only works on the computer
that built it. On macOS and Linux they go to `~/.local/share/rxnet`, and `RXNET_HOME` overrides both. Your
API key is written to `.env` next to the code, which is never committed.

Check the install:

```bat
rxnet.bat doctor                  REM environments, API key, all six generators and CompleteRXN
rxnet.bat selftest                REM runs every local tool once for real, free, about five minutes
rxnet.bat selftest --quick --gpt  REM skip the slow models, and send one live API call
```

## Usage

| Task | Command |
| :--- | :--- |
| Menu | double-click **`rxnet.bat`** |
| One-step disconnections of one molecule | `rxnet.bat explore "acetic acid"` |
| Full network | `rxnet.bat network "acetic acid"` |
| Limit depth, spend or change the bought list | `rxnet.bat network "styrene" --depth 3 --max-usd 5 --stock wide` |
| Replay from the cache, paying for nothing new | `rxnet.bat network "acetaldehyde" --replay` |
| List the routes of a finished run | `rxnet.bat routes app_runs\<run folder>` |
| List past runs and open their reports | `rxnet.bat runs` |

On macOS and Linux, replace `rxnet.bat` with `~/.local/share/rxnet/.venv/bin/python -m rxnet`.

The command line prints plain text and nothing else:

```
Main Menu
---------
  [1] Explore a molecule         one-step disconnections across all active proposers
  [2] Build a reaction network   multi-step synthesis graph from feedstocks
  [3] Past runs                  browse saved runs and view reports
  [4] Settings                   configure model, proposers, gate & budget cap
  [5] Doctor                     check environment, API key & all 6 proposers
  [q] Quit
```

Every default in [`rxnet.yaml`](rxnet.yaml) can be overridden for a single run:

- **Search and budget:** `--depth`, `--parallel`, `--max-expansions`, `--max-usd`, `--min-lead`,
  `--join-threshold`, `--route-score`, `--post-join-routes`
- **Debate and fix:** `--debate-stage`, `--fix-threshold`
- **Generators:** `--model`, `--k`, `--calls-per-molecule`, `--hints`, `--repair`, `--doranet`,
  `--aizynth`, `--ibmrxn`, `--retrochimera`, `--reactiont5`
- **Bought list and replay:** `--stock {narrow,wide,ch4_co2,renewable,<file>.csv}`, `--replay`

## What a run writes

Each run gets its own folder, `app_runs\<date>_<time>_<kind>_<target>\`:

| File | What it holds |
| :--- | :--- |
| `rxnet_<target>.xlsx` | the workbook: every reaction with its generators, checks, score, verdict and the debate's reason, every molecule, the settings and a summary |
| `steps.csv` | every proposed reaction as one flat table, including the ones that were removed and why |
| `nodes.csv`, `edges.csv` | the network as graph tables, for Cytoscape, NetworkX or pandas |
| `network.json` | the whole network: molecules, steps, what can be made from the bought list, why the run stopped |
| `full_network.json` and its tables | every balanced step, including the oversized ones that skip the debate and are never expanded |
| `llm_calls.jsonl` | every LLM call with its prompt, its answer and its token counts |
| `report.md` | a readable summary: settings, stop reason, best steps |
| `network.png` | a drawing of the network |
| `rxnet_effective.yaml` | the exact settings and bought list the run used |

Run folders, caches and keys stay on your computer. They are not part of this repository.

## Settings and bought lists

Every default lives in [`rxnet.yaml`](rxnet.yaml): the model, five LLM calls per molecule with up to 40
reactions asked for in each, all six generators on, ten molecules expanded per round, every scored line
joining the network (`join_threshold: 0`), lines at or below 0.35 going into the fix loop, and a budget cap
for the run. Token prices are in [`config/prices.yaml`](config/prices.yaml), and
[`docs/SETTINGS.md`](docs/SETTINGS.md) explains every key.

The bought list decides what counts as available. `narrow` is [`stocks/bought.csv`](stocks/bought.csv),
18 feedstocks and 10 co-reagents, and `wide`, `ch4_co2` and `renewable` are the other lists in
[`stocks/`](stocks). Any CSV with the columns `name, smiles, role` works as well.

## Documentation

- [User guide](docs/USER_GUIDE.md): installing, running, reading the results, troubleshooting
- [How it works](docs/HOW_IT_WORKS.md): every step, rule and threshold, and what the numbers do not mean
- [Settings](docs/SETTINGS.md): every key in `rxnet.yaml`

The diagram above is drawn by [`docs/make_figures.py`](docs/make_figures.py), and the network picture
by [`docs/make_network_figure.py`](docs/make_network_figure.py) from a finished run folder.

## What rxnet builds on

DORAnet, AiZynthFinder, IBM RXN (rxn-sandbox), RetroChimera through Syntheseus,
`sagawa/ReactionT5v2-retrosynthesis`, CompleteRXN and SynRBL for the stoichiometry, RDKit, RXNMapper, and
the `thermo` and `chemicals` packages for the Gibbs energies. Names are resolved through PubChem and
OPSIN. Each of them keeps its own licence.

rxnet was written for a semester project, as research code rather than a product, with Claude as a pair
programmer and with every part read, run and corrected by hand.

## Licence

MIT, see [LICENSE](LICENSE).
