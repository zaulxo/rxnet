r"""AiZynthFinder expansion policy as a long-running worker, run by the Python 3.11 environment that has
aizynthfinder installed (.venv_aizynth). The main tool (any Python) talks to it over stdin/stdout:

    -> {"smiles": ["CC(=O)O", ...], "n": 200}        one JSON object per line
    <- {"CC(=O)O": [[["CO", "[C-]#[O+]"], 0.41], ...], ...}

Standalone on purpose: it only needs aizynthfinder + rdkit, nothing from this repository.

  .venv_aizynth\\Scripts\\python.exe rxnet\\proposers\\aizynth_worker.py <config.yml>
"""
import json
import sys


def main():
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    from aizynthfinder.aizynthfinder import AiZynthFinder
    from aizynthfinder.chem import TreeMolecule

    finder = AiZynthFinder(configfile=sys.argv[1])
    finder.expansion_policy.select("uspto")
    try:  # let the policy return up to 200 templates instead of its default cut-off
        pol = finder.expansion_policy[finder.expansion_policy.selection[0]]
        pol.cutoff_number = max(getattr(pol, "cutoff_number", 50), 200)
        pol.cutoff_cumulative = 0.9999
    except Exception:
        pass

    def canon(s):
        m = Chem.MolFromSmiles(s) if s else None
        return Chem.MolToSmiles(m) if m is not None else None

    def predict(smiles, n):
        mol = TreeMolecule(parent=None, smiles=smiles)
        actions, priors = finder.expansion_policy.get_actions([mol])
        tgt, seen, out = canon(smiles), set(), []
        for action, prior in zip(actions, priors):
            try:
                reactants = action.reactants
            except Exception:
                continue
            for outcome in reactants[:1]:
                cs = sorted({canon(m.smiles) for m in outcome} - {None})
                if not cs or tgt in cs or tuple(cs) in seen:
                    continue
                seen.add(tuple(cs))
                out.append([cs, float(prior)])
        out.sort(key=lambda x: -x[1])
        return out[:n]

    sys.stdout.write(json.dumps({"ready": True}) + "\n")
    sys.stdout.flush()
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        req = json.loads(line)
        res = {}
        for s in req.get("smiles", []):
            try:
                res[s] = predict(s, int(req.get("n", 200)))
            except Exception as e:  # one bad molecule must not kill the worker
                res[s] = {"error": repr(e)[:200]}
        sys.stdout.write(json.dumps(res) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
