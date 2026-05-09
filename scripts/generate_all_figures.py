"""Regenerate every figure used in the paper and supplement.

Runs each ``generate_figureXX.py`` script in sequence so a single command
refreshes ``paper/figures/``. Slow scripts (e.g. coverage sweeps) print
progress as they run.
"""

from __future__ import annotations

import importlib.util
import sys
import time
from pathlib import Path

SCRIPTS: tuple[str, ...] = (
    "generate_figure01.py",
    "generate_figureS1.py",
    "generate_figureS2.py",
    "generate_figureS3.py",
)


def _run_script(path: Path) -> None:
    spec = importlib.util.spec_from_file_location(path.stem, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load {path}.")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    if hasattr(module, "main"):
        module.main()


def main() -> None:
    here = Path(__file__).resolve().parent
    total_start = time.time()
    for name in SCRIPTS:
        script_path = here / name
        print(f"\n=== {name} ===", flush=True)
        start = time.time()
        _run_script(script_path)
        print(f"--- {name} done in {time.time() - start:.1f}s")
    print(f"\nAll figures generated in {time.time() - total_start:.1f}s.")


if __name__ == "__main__":
    main()
