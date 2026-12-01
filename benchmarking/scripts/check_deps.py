#!/usr/bin/env python3
"""Check the external checkouts this repository expects.

Run this first on a new machine:

    python scripts/check_deps.py

`robust_kernelbench` is required for KernelBench evaluation and must be pulled
manually — it is imported, not vendored. AlgoTune and OpenEvolve are only needed
for their own benchmarks.
"""

import importlib
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]

CHECKS = [
    {
        "module": "robust_kernelbench",
        "env": "ROBUST_KERNELBENCH_ROOT",
        "default": "$HOME/robust_kernelbench",
        "repo": "https://github.com/ai-nikolai/robust_kernelbench",
        "required": True,
        "why": "KernelBench evaluation (imported by tasks/kernelbench/evaluate.py)",
        "install": "pip install -e $HOME/robust_kernelbench",
        "min_features": [("evaluate_single", "error_kind"),
                        ("evaluate_single", "is_reference_copy"),
                        ("utils.utils_data", "improved")],
    },
    {
        "module": "AlgoTuneTasks",
        "env": "ALGOTUNE_ROOT",
        "default": "$HOME/AlgoTune",
        "repo": "https://github.com/oripress/AlgoTune",
        "required": False,
        "why": "AlgoTune task implementations",
        "install": "# no install needed; the checkout is used via ALGOTUNE_ROOT",
    },
    {
        "module": "openevolve",
        "env": "OPENEVOLVE_ROOT",
        "default": "$HOME/openevolve",
        "repo": "https://github.com/ai-nikolai/openevolve",
        "required": False,
        "why": "OpenEvolve competitor baselines",
        "install": "pip install -e $HOME/openevolve",
    },
]


def check_agent() -> bool:
    try:
        import optimizer_agent
    except Exception as exc:  # noqa: BLE001
        print(f"[FAIL] optimizer_agent        {type(exc).__name__}: {exc}")
        print("       pip install -e .")
        return False
    print(f"[ok]   optimizer_agent        {optimizer_agent.__file__}")
    return True


def _resolve_root(spec: dict) -> Path:
    """Return the configured checkout path, falling back to the default.

    The default is written as ``$HOME/...`` in the spec; expand it so a fresh
    machine works without exporting every variable first.
    """
    env = os.environ.get(spec["env"])
    if env:
        return Path(env).expanduser()
    return Path(spec["default"].replace("$HOME", str(Path.home()))).expanduser()


def _module_source(root: Path, package: str, mod_name: str) -> str:
    """Read a module's source without importing it.

    Importing ``robust_kernelbench.evaluate_single`` pulls in torch, which is
    not importable on a login node (missing ``libatomic``). The feature check
    only needs the text, so read the checkout directly and fall back to an
    import for non-editable installs.
    """
    rel = Path(package) / Path(*mod_name.split("."))
    for candidate in (root / rel.with_suffix(".py"), root / rel / "__init__.py"):
        if candidate.exists():
            return candidate.read_text(errors="replace")
    try:
        target = importlib.import_module(f"{package}.{mod_name}")
        return Path(target.__file__).read_text(errors="replace")
    except Exception:  # noqa: BLE001
        return ""


def check(spec: dict) -> bool:
    root = _resolve_root(spec)
    if root.exists() and str(root) not in sys.path:
        sys.path.insert(0, str(root))

    label = spec["module"]
    try:
        module = importlib.import_module(label)
    except Exception as exc:  # noqa: BLE001
        level = "FAIL" if spec["required"] else "warn"
        print(f"[{level}] {label:22s} not importable ({type(exc).__name__})")
        print(f"       needed for: {spec['why']}")
        print(f"       git clone {spec['repo']} {spec['default']}")
        print(f"       export {spec['env']}={spec['default']}")
        print(f"       {spec['install']}")
        return not spec["required"]

    module_file = getattr(module, "__file__", None)
    if module_file is None:
        # A namespace package here usually means the checkout root shadows the
        # installed package (e.g. importing robust_kernelbench from $HOME).
        print(
            f"[warn] {label:22s} resolved as a namespace package (no __file__); "
            "run from the repository root, not $HOME"
        )
        return True
    path = Path(module_file)
    version = getattr(module, "__version__", "")
    print(f"[ok]   {label:22s} {version:8s} {path}")

    missing = []
    for mod_name, attr in spec.get("min_features", []):
        source = _module_source(root, label, mod_name)
        if attr not in source:
            missing.append(attr)
    if missing:
        print(
            f"[warn] {label}: checkout predates required features "
            f"({', '.join(missing)}); use v2 or newer."
        )
    return True


def main() -> int:
    print(f"repository: {REPO}")
    ok = check_agent()
    for spec in CHECKS:
        ok = check(spec) and ok
    print()
    if ok:
        print("required dependencies present")
    else:
        print("missing required dependencies — see AGENTS.md §2")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
