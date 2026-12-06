#!/usr/bin/env python3
"""Regenerate the FEM meshes behind the training data, exactly.

The original pipeline (summit_driver.py, provided by the data producers)
deleted every mesh after solving. Because the pipeline is deterministic
given the per-realization (seed, ngrains) stored in
realization_metadata.csv, the meshes can be regenerated bit-for-bit:

  1. neper -T -n <ngrains> -dim 2 -id <seed> -format geo,tess
           -domain "square(1e-5,1e-5)"
  2. gmsh poly.geo -2 -format msh -clmin d/30 -clmax d/3,
     with d = 1e-4/sqrt(ngrains)

Both steps are invoked through the verbatim copies of the producer
scripts in this directory (summit_driver.generate_neper / run_gmsh /
convert_msh_to_yaml), so the recipe cannot drift from the reference.

Every regenerated mesh is validated against the stored dataset: the
.msh is converted to the solver YAML form, run through mesh_analysis
(areas, centroids, adjacency), and compared to the realization's rows in
grain_centroids.csv and edges.csv. Edges must match exactly; float
diffs are recorded in the manifest.

Artifacts per realization (gzipped, deterministic mtime=0):
  <store>/meshes/<idx//1000:03d>/r<idx:06d>.{tess,geo,msh}.gz
plus one manifest row in <store>/mesh_manifest.csv.

The intermediate solver YAML is NOT stored; rederive it with:
  python meshgen/mesh_converters.py gmsh2yaml poly.msh poly.mesh.yaml
  (+ the post-edits in summit_driver.convert_msh_to_yaml)

Resumable: realizations whose manifest row is 'ok' and whose three
artifacts exist are skipped.
"""

import argparse
import csv
import gzip
import math
import os
import sys
import tempfile
import time
from multiprocessing import Pool
from pathlib import Path

MESHGEN_DIR = Path(__file__).resolve().parent
DATA_DIR = MESHGEN_DIR.parent
DEFAULT_STORE = Path("/data/NFS/potato/juschmid/psaap-iv/thermo_elasticity_meshes")
DEFAULT_TOOLS = Path("/data/NFS/potato/juschmid/psaap-iv/tools")
DEFAULT_NEPER = DEFAULT_TOOLS / "local/bin/neper"
DEFAULT_GMSH = DEFAULT_TOOLS / "gmsh-4.15.2-Linux64/bin/gmsh"

sys.path.insert(0, str(MESHGEN_DIR))
import mesh_analysis  # noqa: E402
import summit_driver  # noqa: E402

MANIFEST_FIELDS = [
    "idx", "seed", "ngrains", "status", "n_nodes", "n_elems", "n_edges",
    "edges_match", "max_area_diff", "max_cx_diff", "max_cy_diff",
    "size_tess", "size_geo", "size_msh", "wall_s", "error",
]

# summit_driver.convert_msh_to_yaml shells out to bare "python3";
# make sure that resolves to this interpreter (which has PyYAML).
os.environ["PATH"] = os.path.dirname(sys.executable) + os.pathsep + os.environ["PATH"]
# neper links GSL/muparser/NLopt from the local prefix.
os.environ["LD_LIBRARY_PATH"] = ":".join(
    [str(DEFAULT_TOOLS / "local/lib"), str(DEFAULT_TOOLS / "local/lib64"),
     os.environ.get("LD_LIBRARY_PATH", "")])


def load_metadata():
    with open(DATA_DIR / "realization_metadata.csv") as f:
        rows = list(csv.DictReader(f))
    return [(int(r["seed"]), int(r["ngrains"])) for r in rows]


def read_row(path, idx, cast):
    """Row `idx` of a headerless variable-width CSV as a list of `cast`."""
    with open(path) as f:
        for i, line in enumerate(f):
            if i == idx:
                line = line.strip()
                return [cast(v) for v in line.split(",")] if line else []
    raise IndexError(f"row {idx} not in {path}")


def gzip_write(src: Path, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    with open(src, "rb") as fin, open(tmp, "wb") as fout:
        with gzip.GzipFile(fileobj=fout, mode="wb", mtime=0) as gz:
            gz.write(fin.read())
    tmp.rename(dst)
    return dst.stat().st_size


def shard_paths(store: Path, idx: int):
    shard = store / "meshes" / f"{idx // 1000:03d}"
    stem = f"r{idx:06d}"
    return {ext: shard / f"{stem}.{ext}.gz" for ext in ("tess", "geo", "msh")}


_worker_cfg = {}


def worker_init(cfg, logdir):
    _worker_cfg.update(cfg)
    # neper/gmsh write chatty stdout; keep it out of the parent's terminal
    # but preserved per worker for debugging.
    log = open(Path(logdir) / f"worker-{os.getpid()}.log", "a")
    os.dup2(log.fileno(), 1)
    os.dup2(log.fileno(), 2)


def generate_one(task):
    idx, seed, ngrains = task
    cfg = _worker_cfg
    t0 = time.time()
    row = {k: "" for k in MANIFEST_FIELDS}
    row.update(idx=idx, seed=seed, ngrains=ngrains)
    try:
        with tempfile.TemporaryDirectory(dir=cfg["tmp"], prefix=f"r{idx:06d}-") as td:
            wd = Path(td)
            geo = summit_driver.generate_neper(cfg["neper"], wd, ngrains, seed)
            tess = geo.with_suffix(".tess")

            avg_diameter = 1e-4 / math.sqrt(ngrains)
            msh = summit_driver.run_gmsh(
                cfg["gmsh"], geo,
                clmin=avg_diameter / 30, clmax=avg_diameter / 3)

            yaml_mesh = wd / "poly.mesh.yaml"
            summit_driver.convert_msh_to_yaml(cfg["converter"], msh, yaml_mesh)

            dim, nodes, elems, n_regions = mesh_analysis.read_polycrystal_mesh(yaml_mesh)
            grain_data = mesh_analysis.compute_grain_properties(nodes, elems, n_regions)
            edges = mesh_analysis.compute_adjacency(elems, n_regions)

            row.update(n_nodes=len(nodes), n_elems=len(elems), n_edges=len(edges))

            status = "ok"
            if n_regions != ngrains:
                status = "mismatch"

            ref_edges = read_row(DATA_DIR / "edges.csv", idx, int)
            got_edges = [v for e in edges for v in e]
            row["edges_match"] = int(got_edges == ref_edges)
            if not row["edges_match"]:
                status = "mismatch"

            ref_cent = read_row(DATA_DIR / "grain_centroids.csv", idx, float)
            got_cent = [v for (_, a, cx, cy) in grain_data for v in (a, cx, cy)]
            if len(ref_cent) != len(got_cent):
                status = "mismatch"
                row["max_area_diff"] = row["max_cx_diff"] = row["max_cy_diff"] = "len"
            else:
                diffs = [[], [], []]
                for k, (r, g) in enumerate(zip(ref_cent, got_cent)):
                    diffs[k % 3].append(abs(r - g))
                row["max_area_diff"] = f"{max(diffs[0]):.3e}"
                row["max_cx_diff"] = f"{max(diffs[1]):.3e}"
                row["max_cy_diff"] = f"{max(diffs[2]):.3e}"
                scale = 1e-5  # domain edge; centroid diffs beyond 1e-9·L ⇒ not the same mesh
                if max(max(diffs[1]), max(diffs[2])) > 1e-9 * scale:
                    status = "mismatch"

            paths = shard_paths(cfg["store"], idx)
            row["size_tess"] = gzip_write(tess, paths["tess"])
            row["size_geo"] = gzip_write(geo, paths["geo"])
            row["size_msh"] = gzip_write(msh, paths["msh"])
            row["status"] = status
    except Exception as e:  # noqa: BLE001 — isolate per-realization failures
        row["status"] = "error"
        row["error"] = repr(e)[:200]
    row["wall_s"] = f"{time.time() - t0:.2f}"
    return row


def load_done(manifest: Path, store: Path):
    done = set()
    if manifest.exists():
        with open(manifest) as f:
            for r in csv.DictReader(f):
                if r["status"] == "ok":
                    idx = int(r["idx"])
                    if all(p.exists() for p in shard_paths(store, idx).values()):
                        done.add(idx)
    return done


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--store", type=Path, default=DEFAULT_STORE)
    ap.add_argument("--neper", type=Path, default=DEFAULT_NEPER)
    ap.add_argument("--gmsh", type=Path, default=DEFAULT_GMSH)
    ap.add_argument("--workers", type=int, default=56)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--count", type=int, default=None)
    ap.add_argument("--indices", type=str, default=None,
                    help="explicit comma-separated realization indices (overrides start/count)")
    args = ap.parse_args()

    meta = load_metadata()
    if args.indices:
        indices = [int(i) for i in args.indices.split(",")]
    else:
        end = len(meta) if args.count is None else args.start + args.count
        indices = list(range(args.start, min(end, len(meta))))

    store = args.store
    manifest = store / "mesh_manifest.csv"
    tmp = store.parent / "tmp"
    logdir = tmp / "logs"
    for d in (store / "meshes", tmp, logdir):
        d.mkdir(parents=True, exist_ok=True)

    done = load_done(manifest, store)
    tasks = [(i, *meta[i]) for i in indices if i not in done]
    print(f"{len(indices)} requested, {len(indices) - len(tasks)} already ok, "
          f"{len(tasks)} to generate; {args.workers} workers")
    if not tasks:
        return

    cfg = dict(neper=str(args.neper), gmsh=str(args.gmsh),
               converter=str(MESHGEN_DIR / "mesh_converters.py"),
               store=store, tmp=str(tmp))

    new_file = not manifest.exists()
    n_ok = n_bad = 0
    with open(manifest, "a", newline="") as mf:
        w = csv.DictWriter(mf, fieldnames=MANIFEST_FIELDS)
        if new_file:
            w.writeheader()
        with Pool(args.workers, initializer=worker_init, initargs=(cfg, logdir)) as pool:
            for k, row in enumerate(pool.imap_unordered(generate_one, tasks, chunksize=4)):
                w.writerow(row)
                mf.flush()
                if row["status"] == "ok":
                    n_ok += 1
                else:
                    n_bad += 1
                    print(f"  !! idx {row['idx']}: {row['status']} {row['error']}")
                if (k + 1) % 500 == 0:
                    print(f"  {k + 1}/{len(tasks)} ({n_ok} ok, {n_bad} not ok)")
    print(f"finished: {n_ok} ok, {n_bad} not ok (of {len(tasks)} generated)")


if __name__ == "__main__":
    main()
