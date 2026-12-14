"""Make the figures from data/ (written by run_all.py).

    python scripts/make_figures.py [data_dir] [figures_dir]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from georad2d import experiments as E  # noqa: E402
from georad2d import plotting as P  # noqa: E402


def build(data: Path, out: Path):
    out.mkdir(parents=True, exist_ok=True)
    e1, e2, e3 = (E.load(data / f"{n}.npz") for n in ("dichotomy", "curved", "tracefree"))
    conv = json.loads((data / "convergence.json").read_text())
    figs = {"dichotomy": P.fig_dichotomy(e1), "curved": P.fig_curved(e2),
            "tracefree": P.fig_tracefree(e3), "convergence": P.fig_convergence(conv)}
    P.make_gif(e3["t"], e3["x"], e3["u0"], e3["cones"], out / "radiation.gif",
               disc=(e3["centre"], e3["radius"]), cmap="RdBu_r", vmin=-1.5, vmax=1.5,
               xlim=(-np.pi / 2 - 0.3, np.pi / 2 + 0.3),
               title="Conformal radiation from a localized trace-free source (de Sitter, n = 2)")
    P.make_gif(e2["t"], e2["x"], e2["u"], e2["cones"], out / "fronts.gif",
               points=e2["points"],
               title="Point sources in a perturbed de Sitter metric: fronts on the null geodesics")
    return figs


def main():
    data = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data"
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "figures"
    for name, fig in build(data, out).items():
        fig.savefig(out / f"{name}.png")
        plt.close(fig)
        print("wrote", out / f"{name}.png")


if __name__ == "__main__":
    main()
