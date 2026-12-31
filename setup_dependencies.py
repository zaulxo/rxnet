#!/usr/bin/env python3
"""rxnet installer (stdlib only). Run it once on every computer that will run rxnet.

What it installs, and where:
  <home>\\.venv               the main rxnet Python environment (requirements.txt)
  <home>\\external\\...         CompleteRXN, AiZynthFinder, IBM RXN (rxn-sandbox), RetroChimera,
                              each in its own Python environment, plus their model files
  <home>\\rxnet.env            the paths above, read automatically by rxnet
  HuggingFace cache          ReactionT5v2 weights

<home> is %LOCALAPPDATA%\\rxnet on Windows (~/.local/share/rxnet elsewhere), or --home / RXNET_HOME.
The code folder itself (the repo, e.g. on a USB stick) stays small and portable: Python environments are
tied to the computer they were created on, so they live on the computer, not next to the code.

Your OpenAI API key goes in `.env` next to this file (created from .env.example; the installer asks for it).

Usage:
  python setup_dependencies.py              install everything (about 10 GB, 30-90 min)
  python setup_dependencies.py --check      show what is installed, change nothing
  python setup_dependencies.py --dry-run    print the commands without running them
  python setup_dependencies.py --core --aizynth     install selected parts only
  python setup_dependencies.py --home .     install inside the code folder instead
"""
from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import traceback
from pathlib import Path
from typing import Dict, List, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parent

COMPLETERXN_URL = "https://github.com/Intelligent-molecular-systems/CompleteRxn-Benchmarking.git"
COMPLETERXN_COMMIT = "ff7f30311cc74913a7e39b85bf312c8b4dfba3db"
CRB_HF_REPO = "Intelligent-molecular-systems/completeRXN-CRB"
CRB_CKPT_REL = Path("random_seed42_rep0") / "model_step_50000.pt"
CRB_CKPT_SHA256 = "207ab1ef299e45253b3930d3e973662a3b37d4f571122bc2730cd4600c517dc4"

RXN_SANDBOX_URL = "https://github.com/rxn4chemistry/rxn-sandbox.git"
IBMRXN_HF_REPO = "rxn4chemistry/rxn-sandbox"
IBMRXN_CKPT_REL = "models/retrosynthesis/Pistachio2025Q2-Retro.ckpt"
IBMRXN_VOCAB_REL = "vocab/Pistachio2025Q2.txt"
IBMRXN_CKPT_SHA256 = "13d7fc03a9e4637ed19e18868de84dc86cdfc7764681604157d5a9796c30ba9c"
REACTIONT5_HF_ID = "sagawa/ReactionT5v2-retrosynthesis"

ENV_FILE_NAME = "rxnet.env"
KEY_PLACEHOLDER = "your_openai_api_key_here"


def default_home() -> Path:
    """Same rule as rxnet/__init__.py: RXNET_HOME, else the per-user application data folder."""
    env = os.environ.get("RXNET_HOME")
    if env:
        return Path(env)
    if os.name == "nt":
        base = os.environ.get("LOCALAPPDATA") or os.path.join(os.path.expanduser("~"), "AppData", "Local")
    else:
        base = os.environ.get("XDG_DATA_HOME") or os.path.join(os.path.expanduser("~"), ".local", "share")
    return Path(base) / "rxnet"


def _venv_python(venv_dir: Path) -> Path:
    win = venv_dir / "Scripts" / "python.exe"
    posix = venv_dir / "bin" / "python"
    if os.name == "nt":
        return win if win.exists() or not posix.exists() else posix
    return posix


def _run(cmd: Sequence[str], *, cwd: Optional[Path] = None, env: Optional[Dict[str, str]] = None,
         dry_run: bool = False) -> None:
    printable = " ".join(str(x) for x in cmd)
    loc = f" (cwd={cwd})" if cwd else ""
    print(f"  $ {printable}{loc}", flush=True)
    if dry_run:
        return
    merged_env = os.environ.copy()
    if env:
        merged_env.update(env)
    subprocess.run([str(x) for x in cmd], cwd=str(cwd) if cwd else None, env=merged_env, check=True)


def _python_works(py: Path) -> bool:
    try:
        return subprocess.run([str(py), "-c", "import sys"], capture_output=True, timeout=60).returncode == 0
    except Exception:
        return False


def _ensure_venv(base_python: str, venv_dir: Path, *, dry_run: bool = False) -> Path:
    vpy = _venv_python(venv_dir)
    if vpy.exists() and (dry_run or _python_works(vpy)):
        return vpy
    if vpy.exists():
        # created on another computer / by another Python: rebuild it in place
        print(f"  [warn] {venv_dir} does not start on this computer; recreating it.", flush=True)
        _run([base_python, "-m", "venv", "--clear", str(venv_dir)], dry_run=dry_run)
    else:
        _run([base_python, "-m", "venv", str(venv_dir)], dry_run=dry_run)
    _run([str(vpy), "-m", "pip", "install", "--upgrade", "pip", "setuptools<82", "wheel"], dry_run=dry_run)
    return vpy


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _clone_or_update(url: str, target_dir: Path, *, commit: Optional[str] = None,
                     lfs: bool = False, dry_run: bool = False) -> None:
    if not (target_dir / ".git").exists():
        if lfs and shutil.which("git"):
            try:
                _run(["git", "lfs", "install"], dry_run=dry_run)
            except Exception:
                print("  [warn] git-lfs not available; large .ckpt files will come from HuggingFace.", flush=True)
        _run(["git", "clone", url, str(target_dir)], dry_run=dry_run)
    if commit:
        _run(["git", "-C", str(target_dir), "fetch", "--all", "--tags"], dry_run=dry_run)
        _run(["git", "-C", str(target_dir), "checkout", commit], dry_run=dry_run)


# ----------------------------------------------------------------------------- component installers


def install_core(base_python: str, venv_dir: Path, *, dry_run: bool = False) -> Path:
    print("\n[core] Main rxnet environment (RDKit, DORAnet, thermo, torch, OpenAI client, ...)", flush=True)
    vpy = _ensure_venv(base_python, venv_dir, dry_run=dry_run)
    _run([str(vpy), "-m", "pip", "install", "--pre", "-r", str(REPO_ROOT / "requirements.txt")],
         cwd=REPO_ROOT, dry_run=dry_run)
    return vpy


def install_completerxn(base_python: str, core_py: Path, ext_dir: Path, *, dry_run: bool = False) -> None:
    print("\n[completerxn] CompleteRXN stoichiometry check (CRB model + SynRBL)", flush=True)
    crx_repo = ext_dir / "CompleteRxn-Benchmarking"
    _clone_or_update(COMPLETERXN_URL, crx_repo, commit=COMPLETERXN_COMMIT, dry_run=dry_run)

    ckpt_dir = ext_dir / "checkpoints"
    ckpt_path = ckpt_dir / CRB_CKPT_REL
    if not ckpt_path.exists():
        if not dry_run:
            ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        dl_code = (
            "from huggingface_hub import hf_hub_download; "
            f"hf_hub_download(repo_id={CRB_HF_REPO!r}, filename='random_seed42_rep0/model_step_50000.pt', "
            f"local_dir={str(ckpt_dir)!r})"
        )
        _run([str(core_py), "-c", dl_code], dry_run=dry_run)
    if ckpt_path.exists() and not dry_run:
        got = _sha256_file(ckpt_path)
        if got != CRB_CKPT_SHA256:
            print(f"  [warn] CRB checkpoint SHA-256 mismatch: {got} != {CRB_CKPT_SHA256}", flush=True)
        else:
            print(f"  [ok] Verified CRB checkpoint SHA-256: {ckpt_path}", flush=True)

    pydeps = ext_dir / "crb_pydeps"
    if not (pydeps / "torchtext").is_dir():
        if not dry_run:
            pydeps.mkdir(parents=True, exist_ok=True)
        _run([
            str(core_py), "-m", "pip", "install", "--no-deps", "--target", str(pydeps),
            "torchtext==0.3.1", "configargparse", "future", "six",
        ], dry_run=dry_run)

    crx_venv = ext_dir / ".venv_completerxn"
    crx_py = _ensure_venv(base_python, crx_venv, dry_run=dry_run)
    _run([str(crx_py), "-m", "pip", "install", "synrbl==1.0.5", "rdkit==2025.9.5"], dry_run=dry_run)
    _run([str(crx_py), "-m", "pip", "install", "--no-deps", "-e", str(crx_repo)], dry_run=dry_run)


def install_aizynth(base_python: str, ext_dir: Path, *, dry_run: bool = False) -> Path:
    print("\n[aizynth] AiZynthFinder + public USPTO models", flush=True)
    az_venv = ext_dir / ".venv_az"
    az_py = _ensure_venv(base_python, az_venv, dry_run=dry_run)
    # pyarrow>=22 needs NumPy 2, but aizynthfinder 4.4.1 pins NumPy 1.26: without this pin the worker cannot import
    _run([str(az_py), "-m", "pip", "install", "aizynthfinder==4.4.1", "pyarrow<22"], dry_run=dry_run)
    _run([str(az_py), "-c", "import aizynthfinder.aizynthfinder"], dry_run=dry_run)

    az_data = ext_dir / "aizynth_data"
    if not (az_data / "uspto_model.onnx").exists():
        if not dry_run:
            az_data.mkdir(parents=True, exist_ok=True)
        dl_exe = az_py.parent / ("download_public_data.exe" if os.name == "nt" else "download_public_data")
        if dl_exe.exists():
            _run([str(dl_exe), str(az_data)], dry_run=dry_run)
        else:
            _run([str(az_py), "-m", "aizynthfinder.tools.download_public_data", str(az_data)], dry_run=dry_run)
    return az_py


def _patch_rxn_sandbox(repo_dir: Path, *, dry_run: bool = False) -> None:
    target = repo_dir / "worker" / "model_loading.py"
    if dry_run or not target.exists():
        return
    text = target.read_text(encoding="utf-8")
    old = "outputs.sequences_scores"
    if old in text and "getattr(outputs, \"sequences_scores\", None)" not in text:
        patched = text.replace(
            old,
            "(getattr(outputs, \"sequences_scores\", None) "
            "if getattr(outputs, \"sequences_scores\", None) is not None "
            "else torch.zeros(outputs.sequences.shape[0], device=outputs.sequences.device))",
        )
        target.write_text(patched, encoding="utf-8")
        print("  [ok] Applied greedy-decoding sequences_scores guard to worker/model_loading.py", flush=True)


def install_ibmrxn(base_python: str, core_py: Path, ext_dir: Path, *, dry_run: bool = False) -> Path:
    print("\n[ibmrxn] IBM RXN retrosynthesis model (rxn-sandbox, Pistachio checkpoint)", flush=True)
    sb_dir = ext_dir / "rxn-sandbox"
    _clone_or_update(RXN_SANDBOX_URL, sb_dir, lfs=True, dry_run=dry_run)
    _patch_rxn_sandbox(sb_dir, dry_run=dry_run)
    if shutil.which("git") and (sb_dir / ".git").exists():
        try:
            _run(["git", "-C", str(sb_dir), "lfs", "pull"], dry_run=dry_run)
        except Exception:
            print("  [warn] git lfs pull failed; falling back to HuggingFace Hub.", flush=True)

    ckpt_file = sb_dir / IBMRXN_CKPT_REL
    vocab_file = sb_dir / IBMRXN_VOCAB_REL
    needs_hf = dry_run or (not ckpt_file.exists()) or (ckpt_file.stat().st_size < 1_000_000) or (not vocab_file.exists())
    if needs_hf:
        dl_code = (
            "from huggingface_hub import hf_hub_download; "
            f"hf_hub_download(repo_id={IBMRXN_HF_REPO!r}, filename={IBMRXN_CKPT_REL!r}, local_dir={str(sb_dir)!r}); "
            f"hf_hub_download(repo_id={IBMRXN_HF_REPO!r}, filename={IBMRXN_VOCAB_REL!r}, local_dir={str(sb_dir)!r})"
        )
        _run([str(core_py), "-c", dl_code], dry_run=dry_run)
    if ckpt_file.exists() and not dry_run and ckpt_file.stat().st_size >= 1_000_000:
        got = _sha256_file(ckpt_file)
        if got != IBMRXN_CKPT_SHA256:
            print(f"  [warn] Pistachio checkpoint SHA-256 mismatch: {got} != {IBMRXN_CKPT_SHA256}", flush=True)
        else:
            print(f"  [ok] Verified Pistachio checkpoint SHA-256: {ckpt_file}", flush=True)

    sb_venv = sb_dir / ".venv"
    sb_py = _ensure_venv(base_python, sb_venv, dry_run=dry_run)
    req = sb_dir / "worker" / "requirements.txt"
    if req.exists():
        _run([str(sb_py), "-m", "pip", "install", "-r", str(req)], dry_run=dry_run)
    else:
        _run([str(sb_py), "-m", "pip", "install", "torch", "transformers", "OpenNMT-py", "rdkit"], dry_run=dry_run)
    return sb_py


def install_retrochimera(base_python: str, ext_dir: Path, *, dry_run: bool = False) -> Path:
    print("\n[retrochimera] RetroChimeraDeNovo (Syntheseus)", flush=True)
    rc_venv = ext_dir / ".venv_retrochimera"
    rc_py = _ensure_venv(base_python, rc_venv, dry_run=dry_run)
    _run([
        str(rc_py), "-m", "pip", "install",
        "torch==2.2.2", "torchvision==0.17.2",
        "--index-url", "https://download.pytorch.org/whl/cpu",
    ], dry_run=dry_run)
    _run([
        str(rc_py), "-m", "pip", "install",
        "dgl==2.2.1", "-f", "https://data.dgl.ai/wheels/torch-2.2/repo.html",
    ], dry_run=dry_run)
    _run([
        str(rc_py), "-m", "pip", "install",
        "numpy==1.26.4", "scipy==1.11.4",
        "dgllife==0.3.2", "localmapper==0.1.5",
        "pytorch-lightning", "torchdata==0.7.1",
        "syntheseus==0.9.0", "retrochimera==1.3.0", "syntheseus-chemformer==0.3.0",
        "rdkit", "pandas", "pyarrow<22",   # pyarrow>=22 needs NumPy 2; this env is pinned to NumPy 1.26
    ], dry_run=dry_run)

    cache_dir = ext_dir / "syntheseus_cache"
    if not dry_run:
        cache_dir.mkdir(parents=True, exist_ok=True)
    warm_code = (
        f"import os; os.environ['SYNTHESEUS_CACHE_DIR'] = {str(cache_dir)!r}; "
        "from syntheseus.reaction_prediction.inference import RetroChimeraDeNovoModel; "
        "RetroChimeraDeNovoModel(); print('RetroChimera weights cached')"
    )
    _run([str(rc_py), "-c", warm_code], dry_run=dry_run)
    return rc_py


def install_reactiont5(core_py: Path, *, dry_run: bool = False) -> None:
    print("\n[reactiont5] ReactionT5v2 weights (HuggingFace cache)", flush=True)
    warm_code = (
        "from transformers import AutoTokenizer, AutoModelForSeq2SeqLM; "
        f"AutoTokenizer.from_pretrained({REACTIONT5_HF_ID!r}); "
        f"AutoModelForSeq2SeqLM.from_pretrained({REACTIONT5_HF_ID!r}); "
        "print('ReactionT5v2 cached')"
    )
    _run([str(core_py), "-c", warm_code], dry_run=dry_run)


# ----------------------------------------------------------------------------- env files & status


def path_settings(home: Path, ext_dir: Path) -> Dict[str, str]:
    return {
        "RXNET_HOME": str(home),
        "RXNET_EXTERNAL_ROOT": str(ext_dir),
        "RXNET_CRB_CHECKPOINT": str(ext_dir / "checkpoints" / CRB_CKPT_REL),
        "RXNET_AZ_PYTHON": str(_venv_python(ext_dir / ".venv_az")),
        "RXNET_AZ_DATA": str(ext_dir / "aizynth_data"),
        "RXN_SANDBOX_ROOT": str(ext_dir / "rxn-sandbox"),
        "RXNET_IBMRXN_PYTHON": str(_venv_python(ext_dir / "rxn-sandbox" / ".venv")),
        "RXNET_RETROCHIMERA_PYTHON": str(_venv_python(ext_dir / ".venv_retrochimera")),
        "SYNTHESEUS_CACHE_DIR": str(ext_dir / "syntheseus_cache"),
    }


def write_machine_env(home: Path, ext_dir: Path, *, dry_run: bool = False) -> None:
    """<home>/rxnet.env: where this computer's environments and models are. Rewritten on every install."""
    env_path = home / ENV_FILE_NAME
    lines = ["# Written by setup_dependencies.py for this computer. Re-run the installer instead of editing."]
    lines += [f"{k}={v}" for k, v in path_settings(home, ext_dir).items()]
    print(f"\n[paths] Writing {env_path}", flush=True)
    if not dry_run:
        home.mkdir(parents=True, exist_ok=True)
        env_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _read_key(env_path: Path) -> Optional[str]:
    if not env_path.exists():
        return None
    for line in env_path.read_text(encoding="utf-8", errors="replace").splitlines():
        s = line.strip()
        if s.startswith("OPENAI_API_KEY="):
            return s.split("=", 1)[1].strip().strip('"').strip("'")
    return None


def ensure_api_key_file(*, dry_run: bool = False, ask: bool = True) -> None:
    """`.env` next to the code holds the API key, so it travels with the code (it is git-ignored)."""
    env_path = REPO_ROOT / ".env"
    if not env_path.exists() and not dry_run:
        example = REPO_ROOT / ".env.example"
        env_path.write_text(example.read_text(encoding="utf-8") if example.exists()
                            else f"OPENAI_API_KEY={KEY_PLACEHOLDER}\n", encoding="utf-8")
        print(f"\n[key] Created {env_path}", flush=True)
    key = _read_key(env_path)
    if key and KEY_PLACEHOLDER not in key:
        print(f"\n[key] OpenAI API key found in {env_path}", flush=True)
        return
    if dry_run:
        return
    if ask and sys.stdin and sys.stdin.isatty():
        try:
            typed = input("\nPaste your OpenAI API key (starts with sk-), or press Enter to add it later: ").strip()
        except EOFError:
            typed = ""
        if typed:
            text = env_path.read_text(encoding="utf-8", errors="replace").splitlines()
            out, done = [], False
            for line in text:
                if line.strip().startswith("OPENAI_API_KEY="):
                    out.append(f"OPENAI_API_KEY={typed}")
                    done = True
                else:
                    out.append(line)
            if not done:
                out.append(f"OPENAI_API_KEY={typed}")
            env_path.write_text("\n".join(out) + "\n", encoding="utf-8")
            print(f"[key] Saved to {env_path}", flush=True)
            return
    print(f"[key] No OpenAI API key yet: open {env_path} and replace {KEY_PLACEHOLDER}.", flush=True)


def print_status(home: Path, ext_dir: Path) -> None:
    print(f"rxnet code      : {REPO_ROOT}")
    print(f"rxnet home      : {home}")
    print(f"external root   : {ext_dir}")
    checks = [
        ("Core .venv", _venv_python(home / ".venv")),
        ("Path settings", home / ENV_FILE_NAME),
        ("API key file", REPO_ROOT / ".env"),
        ("CompleteRXN repo", ext_dir / "CompleteRxn-Benchmarking" / "models" / "constrained_reaction_balancer" / "translate.py"),
        ("CRB checkpoint", ext_dir / "checkpoints" / CRB_CKPT_REL),
        ("CRB pydeps", ext_dir / "crb_pydeps" / "torchtext"),
        ("SynRBL .venv", _venv_python(ext_dir / ".venv_completerxn")),
        ("AiZynth .venv", _venv_python(ext_dir / ".venv_az")),
        ("AiZynth USPTO", ext_dir / "aizynth_data" / "uspto_model.onnx"),
        ("rxn-sandbox repo", ext_dir / "rxn-sandbox" / "worker" / "prediction.py"),
        ("rxn-sandbox .venv", _venv_python(ext_dir / "rxn-sandbox" / ".venv")),
        ("RetroChimera .venv", _venv_python(ext_dir / ".venv_retrochimera")),
        ("Syntheseus cache", ext_dir / "syntheseus_cache"),
    ]
    for label, path in checks:
        state = "OK" if path.exists() else "MISSING"
        print(f"  [{state:7s}] {label:<20s} {path}")


def _check_base_python(py: str) -> Optional[str]:
    try:
        out = subprocess.run([py, "-c", "import sys; print('%d.%d' % sys.version_info[:2])"],
                             capture_output=True, text=True, timeout=60).stdout.strip()
    except Exception as exc:
        return f"cannot start {py}: {exc}"
    if out != "3.11":
        return (f"{py} is Python {out or '?'}; rxnet and its model environments need Python 3.11.\n"
                "  Install it from https://www.python.org/downloads/release/python-3119/ and run\n"
                "  install.bat (Windows) or `python3.11 setup_dependencies.py`.")
    return None


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Install rxnet's Python environments and external models on this computer.")
    ap.add_argument("--all", action="store_true", help="Install all components (default when no component flag is set)")
    ap.add_argument("--core", action="store_true", help="Main rxnet environment from requirements.txt")
    ap.add_argument("--completerxn", action="store_true", help="CompleteRXN repo + CRB checkpoint + SynRBL environment")
    ap.add_argument("--aizynth", action="store_true", help="AiZynthFinder environment + USPTO public models")
    ap.add_argument("--ibmrxn", action="store_true", help="rxn-sandbox + IBM RXN worker environment")
    ap.add_argument("--retrochimera", action="store_true", help="RetroChimeraDeNovo / Syntheseus worker environment")
    ap.add_argument("--reactiont5", action="store_true", help="Download ReactionT5v2 weights into the HuggingFace cache")
    ap.add_argument("--home", default=None, help=f"Install folder (default: {default_home()})")
    ap.add_argument("--external-dir", default=None, help="Folder for the external tools (default: <home>/external)")
    ap.add_argument("--python", default=sys.executable, help="Base Python 3.11 used to create the environments")
    ap.add_argument("--check", action="store_true", help="Show what is installed; change nothing")
    ap.add_argument("--dry-run", action="store_true", help="Print commands without executing them")
    ap.add_argument("--no-prompt", action="store_true", help="Do not ask for the OpenAI API key")
    args = ap.parse_args(argv)

    home = Path(args.home).resolve() if args.home else default_home()
    ext_dir = Path(args.external_dir).resolve() if args.external_dir else home / "external"
    if args.check:
        print_status(home, ext_dir)
        return 0

    problem = _check_base_python(args.python)
    if problem:
        print(f"[error] {problem}", flush=True)
        return 2

    selected = any((args.core, args.completerxn, args.aizynth, args.ibmrxn, args.retrochimera, args.reactiont5))
    do_all = args.all or not selected
    print(f"Installing rxnet environments into {home}\n(code stays in {REPO_ROOT})", flush=True)
    if not args.dry_run:
        ext_dir.mkdir(parents=True, exist_ok=True)

    core_py = _venv_python(home / ".venv")
    failed: List[str] = []

    def step(name: str, fn, *a) -> None:
        try:
            fn(*a, dry_run=args.dry_run)
        except Exception as exc:
            failed.append(name)
            print(f"\n[FAILED] {name}: {exc}", flush=True)
            traceback.print_exc()
            print(f"  -> the rest of the install continues; retry later with: python setup_dependencies.py --{name}",
                  flush=True)

    if do_all or args.core:
        step("core", install_core, args.python, home / ".venv")
    if not core_py.exists() and not args.dry_run:
        print("\n[error] The main environment is missing, so the model downloads cannot run.", flush=True)
        return 1

    if do_all or args.completerxn:
        step("completerxn", install_completerxn, args.python, core_py, ext_dir)
    if do_all or args.aizynth:
        step("aizynth", install_aizynth, args.python, ext_dir)
    if do_all or args.ibmrxn:
        step("ibmrxn", install_ibmrxn, args.python, core_py, ext_dir)
    if do_all or args.retrochimera:
        step("retrochimera", install_retrochimera, args.python, ext_dir)
    if do_all or args.reactiont5:
        step("reactiont5", install_reactiont5, core_py)

    write_machine_env(home, ext_dir, dry_run=args.dry_run)
    ensure_api_key_file(dry_run=args.dry_run, ask=not args.no_prompt)

    print("\nRunning the self-check (rxnet doctor)...", flush=True)
    try:
        _run([str(core_py), "-m", "rxnet", "doctor"], cwd=REPO_ROOT,
             env={"RXNET_HOME": str(home)}, dry_run=args.dry_run)
    except Exception:
        print("  [warn] doctor reported problems (see above).", flush=True)

    print("\n" + "=" * 70)
    if failed:
        print(f"Install finished with problems in: {', '.join(failed)}.")
        print("rxnet still runs; those proposers are skipped until they are installed.")
    else:
        print("Install finished.")
    print("Start rxnet with rxnet.bat.")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
