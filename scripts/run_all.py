"""Run the experiments and store the results in data/ (a few minutes on a laptop).

    python scripts/run_all.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from georad2d import experiments as E  # noqa: E402


def main(out=ROOT / "data"):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    E.save(E.exp_dichotomy(), out / "dichotomy.npz")
    print(f"dichotomy   {time.time() - t0:6.1f} s", flush=True)
    E.save(E.exp_curved(), out / "curved.npz")
    print(f"curved      {time.time() - t0:6.1f} s", flush=True)
    E.save(E.exp_tracefree(), out / "tracefree.npz")
    print(f"tracefree   {time.time() - t0:6.1f} s", flush=True)
    (out / "convergence.json").write_text(json.dumps(E.exp_convergence(), indent=2))
    print(f"convergence {time.time() - t0:6.1f} s", flush=True)


if __name__ == "__main__":
    main(*(sys.argv[1:2] or []))
