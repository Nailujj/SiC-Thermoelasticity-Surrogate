"""Interactive supplement: the three-panel comparison (FEM | surrogate | error)
of the 3D gallery specimen, built with scripts/view_sample_3d.py's compare
mode, restyled to the paper palette and pointed at the equivariant GNN (as in the
gallery and parity figures).

Run from the repo root:  .venv/bin/python paper/make_supplement.py
Writes supplement/index.html (self-contained, ~20 MB), deployed to GitHub Pages.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

import plot_sample_3d as p3  # noqa: E402
import view_sample_3d as vs  # noqa: E402

R3D = 8803
OUT = ROOT / "supplement" / "index.html"

# the same arm as in the gallery and parity plots (the equivariant GNN)
vs.RUNS3D["energy"] = ("3d-energy-e3nnv3-l5", "surrogate")
vs.RUNS3D["dissip"] = ("3d-dissip-e3nnv3-l5", "surrogate")
vs.RUNS3D["edge_dissip"] = ("3d-edge_dissip-e3nnv3-l5", "surrogate")

# paper palette: viridis for the fields, blue-white-red for the error
ERR = LinearSegmentedColormap.from_list("err", ["#2e6db4", "#f7f6f2", "#c0392b"])
_get_cmap = plt.get_cmap


def get_cmap(name, *a, **k):
    return ERR if name == "RdBu_r" else _get_cmap(name, *a, **k)


p3._trim = lambda name, lo=0.0, hi=1.0: _get_cmap("viridis")
plt.get_cmap = get_cmap


def main():
    sample = vs.load_sample(R3D)
    preds = vs.load_test_preds(sample)
    fig, payload = vs.build_compare_figure(sample, preds, n_shells=vs.N_SHELLS, shrink=0.8)
    fig.update_layout(font=dict(family="Georgia, 'Times New Roman', serif", color="#2b2b2b"),
                      paper_bgcolor="white")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(OUT, include_plotlyjs=True, full_html=True,
                   post_script=vs.COMPARE_JS.replace("__DATA__", json.dumps(payload)))
    print(f"wrote {OUT} ({OUT.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
