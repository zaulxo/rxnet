"""Offline unit tests for rxnet core modules (no API keys or RDKit required)."""
from __future__ import annotations

import csv
import importlib
import io
import json
import os
import subprocess
import sys
import tempfile
import types
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _rdkit_stub_modules():
    """Minimal RDKit stub for importing pure-Python helpers in minimal CI environments."""
    fake_rdkit = types.ModuleType("rdkit")
    fake_chem = types.ModuleType("rdkit.Chem")
    fake_desc = types.ModuleType("rdkit.Chem.rdMolDescriptors")
    fake_allchem = types.ModuleType("rdkit.Chem.AllChem")
    fake_rdlogger = types.ModuleType("rdkit.RDLogger")
    fake_crx = types.ModuleType("completerxn")
    fake_crx_eq = types.ModuleType("completerxn.equivalence")
    fake_crx_eq.compare_reactions = lambda *_a, **_kw: False
    fake_crx.equivalence = fake_crx_eq
    fake_rdlogger.DisableLog = lambda *_a, **_kw: None
    fake_chem.MolFromSmiles = lambda s: s if s else None
    fake_chem.MolToSmiles = lambda m, **_kw: str(m)
    fake_chem.MolFromSmarts = lambda s: s
    fake_rdkit.Chem = fake_chem
    fake_rdkit.RDLogger = fake_rdlogger
    fake_chem.rdMolDescriptors = fake_desc
    fake_chem.AllChem = fake_allchem
    return {
        "rdkit": fake_rdkit,
        "rdkit.Chem": fake_chem,
        "rdkit.Chem.rdMolDescriptors": fake_desc,
        "rdkit.Chem.AllChem": fake_allchem,
        "rdkit.RDLogger": fake_rdlogger,
        "completerxn": fake_crx,
        "completerxn.equivalence": fake_crx_eq,
    }


class TestConfigAndStocks(unittest.TestCase):
    def test_load_rxnet_yaml(self):
        from rxnet import config as cfg

        doc = cfg.load()
        self.assertIn("proposer", doc)
        self.assertIn("search", doc)
        self.assertIn("stock", doc)
        self.assertIn("limits", doc)
        self.assertEqual(doc["stock"]["feedstock"], "narrow")

    def test_effective_overrides(self):
        from rxnet import config as cfg

        eff = cfg.effective({"search.max_depth": 3, "limits.ultimate_budget_usd": 5.0})
        self.assertEqual(eff["search"]["max_depth"], 3)
        self.assertEqual(eff["limits"]["ultimate_budget_usd"], 5.0)

    def test_all_stock_csvs_exist_and_parse(self):
        from rxnet import config as cfg

        for name in ("narrow", "wide", "ch4_co2", "renewable"):
            path = Path(cfg.feedstock_csv(name))
            self.assertTrue(path.is_file(), f"Missing stock CSV for {name}: {path}")
            with path.open(encoding="utf-8", newline="") as fh:
                rows = list(csv.DictReader(fh))
            self.assertGreater(len(rows), 0, f"Empty stock CSV: {path}")
            self.assertIn("smiles", rows[0])


class TestBudget(unittest.TestCase):
    def test_prices_yaml_loads_and_computes_cost(self):
        from rxnet import budget

        prices = budget.load_prices()
        self.assertIsInstance(prices, dict)
        self.assertGreater(len(prices), 0)
        model = next(iter(prices["models"]))
        usd = budget.call_cost(prices, model, input_tokens=1_000_000, cached_tokens=0, output_tokens=500_000)
        self.assertGreaterEqual(usd, 0.0)


class TestLabels(unittest.TestCase):
    def test_well_formed_statuses(self):
        from rxnet import labels

        self.assertTrue(labels.is_well_formed("balanced"))
        self.assertTrue(labels.is_well_formed("rebalanced"))
        self.assertTrue(labels.is_well_formed("repaired"))
        self.assertFalse(labels.is_well_formed("rejected"))
        self.assertFalse(labels.is_well_formed("unverified"))


class TestNamesResilience(unittest.TestCase):
    def test_pubchem_404_does_not_trip_offline_flag(self):
        with mock.patch.dict(sys.modules, _rdkit_stub_modules()):
            names = importlib.import_module("rxnet.names")

        with tempfile.TemporaryDirectory() as tmp:
            cache_path = os.path.join(tmp, "names.json")
            with mock.patch.object(names, "CACHE", cache_path), \
                 mock.patch.object(names, "_MEM", {}), \
                 mock.patch.dict(names._OFFLINE, {"flag": False, "failures": 0}):

                def fake_urlopen_404(req, timeout=4.0):
                    raise urllib.error.HTTPError(
                        req.full_url, 404, "Not Found", hdrs=None, fp=io.BytesIO(b"")
                    )

                with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen_404):
                    res = names.pubchem_name("INVALID_SMILES_TEST")
                self.assertIsNone(res)
                self.assertFalse(names._OFFLINE["flag"], "HTTP 404 must not disable PubChem for the session")

                class _FakeResp:
                    def __enter__(self):
                        return self
                    def __exit__(self, *args):
                        return False
                    def read(self):
                        return json.dumps({
                            "PropertyTable": {"Properties": [{"Title": "Acetic acid"}]}
                        }).encode("utf-8")

                with mock.patch("urllib.request.urlopen", return_value=_FakeResp()):
                    res2 = names.pubchem_name("CC(=O)O")
                self.assertEqual(res2, "Acetic acid")


class TestSolvableSubgraph(unittest.TestCase):
    def test_solvable_and_cycle_rejection(self):
        with mock.patch.dict(sys.modules, _rdkit_stub_modules()):
            net_mod = importlib.import_module("rxnet.search.network")

        class _StubEngine:
            def __init__(self, bought):
                self._bought = set(bought)
            def is_leaf(self, smi):
                return smi in self._bought

        net = {
            "target": "T",
            "params": {"route_score": "product"},
            "molecules": {
                "T": {"smiles": "T", "depth": 0, "leaf": False},
                "A": {"smiles": "A", "depth": 1, "leaf": True},
                "B": {"smiles": "B", "depth": 1, "leaf": False},
                "C": {"smiles": "C", "depth": 2, "leaf": True},
                "D": {"smiles": "D", "depth": 1, "leaf": False},
            },
            "steps": [
                {"in_network": True, "product": "T", "precursors": ["A", "B"], "p_final": 0.8, "search_priority": 0.8},
                {"in_network": True, "product": "B", "precursors": ["C"], "p_final": 0.5, "search_priority": 0.5},
                {"in_network": True, "product": "T", "precursors": ["D"], "p_final": 0.9, "search_priority": 0.9},
                {"in_network": True, "product": "D", "precursors": ["T"], "p_final": 0.9, "search_priority": 0.9},
            ],
        }
        res = net_mod.compute_solvable_subgraph(net, _StubEngine({"A", "C"}))
        self.assertTrue(res["target_solvable"])
        self.assertTrue(net["molecules"]["T"]["solvable_from_bought"])
        self.assertTrue(net["molecules"]["B"]["solvable_from_bought"])
        self.assertFalse(net["molecules"]["D"]["solvable_from_bought"])
        self.assertAlmostEqual(res["target_best_bottleneck_p"], 0.4, places=5)
        self.assertEqual(res["target_min_steps_to_bought"], 2)


class TestCLIHelp(unittest.TestCase):
    def test_module_help(self):
        proc = subprocess.run(
            [sys.executable, "-m", "rxnet", "--help"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=15,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("rxnet", proc.stdout.lower())


if __name__ == "__main__":
    unittest.main()
