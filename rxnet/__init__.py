"""rxnet: reaction network discovery for bulk chemicals.

On import, rxnet reads two small settings files (values already in the environment always win):
  <home>/rxnet.env   where THIS computer's Python environments and models are (written by setup_dependencies.py)
  <code>/.env        your API keys; travels with the code (git-ignored)
<home> is RXNET_HOME, else %LOCALAPPDATA%\\rxnet on Windows (~/.local/share/rxnet elsewhere).
"""
import os as _os

__version__ = "1.0.0"

REPO_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))


def default_home() -> str:
    env = _os.environ.get("RXNET_HOME")
    if env:
        return env
    if _os.name == "nt":
        base = _os.environ.get("LOCALAPPDATA") or _os.path.join(_os.path.expanduser("~"), "AppData", "Local")
    else:
        base = _os.environ.get("XDG_DATA_HOME") or _os.path.join(_os.path.expanduser("~"), ".local", "share")
    return _os.path.join(base, "rxnet")


def _load_env_file(path: str) -> None:
    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            lines = fh.read().splitlines()
    except OSError:
        return
    for line in lines:
        s = line.strip()
        if not s or s.startswith("#") or "=" not in s:
            continue
        key, val = s.split("=", 1)
        key, val = key.strip(), val.strip().strip('"').strip("'")
        if key and key not in _os.environ:
            _os.environ[key] = val


HOME = default_home()
_load_env_file(_os.path.join(HOME, "rxnet.env"))        # this computer's paths (installer)
_load_env_file(_os.path.join(REPO_ROOT, "rxnet.env"))   # paths of an install inside the code folder (--home .)
_load_env_file(_os.path.join(REPO_ROOT, ".env"))        # API keys

# Earlier versions of the installer wrote these variables with another prefix. Accept those too.
for _k, _v in list(_os.environ.items()):
    if _k.startswith("DEPTH1_"):
        _os.environ.setdefault("RXNET_" + _k[7:], _v)
