"""Build the specimen manifests for scripts/evaluate_tensors.py from the caches.

A manifest lists the paper's test realizations that have a DNS reference
tensor, with the identity fields the evaluator cross-checks (cache index,
source row, seed, grain count) and the normalization measure of the cell.

    python scripts/make_tensor_specimens.py \
        --references-2d data/tensors/2d/apparent_tensor_inputs.tar.gz \
        --references-3d data/tensors/3d/3d_homogenization_tensors.tar.gz \
        --out-dir data/tensors

Writes data/tensors/2d/specimens_2d.csv and data/tensors/3d/specimens_3d.csv.

2D: the cache index equals the archive's source row; the area is the reference
archive's own value (the 10 um square, 1e-10 m^2). 3D: cache index equals
source row (audited property of the release); the archive carries no volume,
so the nominal 10 um cube, 1e-15 m^3, is used. Summed grain volumes differ
from it by at most 6e-6 relative. Source row 4768 is excluded by the evaluator
and never falls in the test split anyway.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from poly.data import make_split  # noqa: E402
from poly.homogenization.references import read_reference_archive  # noqa: E402

CUBE_VOLUME_3D_M3 = 1e-15
DEFAULT_CACHES = {2: REPO_ROOT / "data" / "cache", 3: REPO_ROOT / "data" / "3D" / "cache"}


def build_manifest(dimension: int, archive: Path, cache_dir: Path) -> pd.DataFrame:
    refs = read_reference_archive(archive, dimension)
    n_real = int(json.loads((cache_dir / "manifest.json").read_text())["n_realizations"])
    seed = np.load(cache_dir / "seed.npy")
    ngrains = np.load(cache_dir / "ngrains.npy")
    test = np.where(make_split(n_real)[2])[0]
    rows = []
    for i in test:
        ref = refs.get(int(i))
        if ref is None:
            continue
        row = {"cache_index": int(i), "source_row_index": int(i),
               "seed": int(seed[i]), "ngrains": int(ngrains[i])}
        if dimension == 2:
            if ref.seed != row["seed"] or ref.ngrains != row["ngrains"]:
                raise ValueError(f"2D identity mismatch at row {i}: cache {row}, archive "
                                 f"seed={ref.seed} ngrains={ref.ngrains}")
            row["area_m2"] = float(ref.area_m2)
        else:
            row["volume_m3"] = CUBE_VOLUME_3D_M3
        rows.append(row)
    frame = pd.DataFrame(rows)
    if frame.empty:
        raise ValueError(f"no {dimension}D test realization has a reference tensor")
    return frame


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--references-2d", type=Path, required=True)
    parser.add_argument("--references-3d", type=Path, required=True)
    parser.add_argument("--cache-2d", type=Path, default=DEFAULT_CACHES[2])
    parser.add_argument("--cache-3d", type=Path, default=DEFAULT_CACHES[3])
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "data" / "tensors")
    args = parser.parse_args()
    for dim, archive, cache in ((2, args.references_2d, args.cache_2d),
                                (3, args.references_3d, args.cache_3d)):
        frame = build_manifest(dim, archive, cache)
        out = args.out_dir / f"{dim}d" / f"specimens_{dim}d.csv"
        out.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(out, index=False)
        print(f"{out}: {len(frame)} specimens")


if __name__ == "__main__":
    main()
