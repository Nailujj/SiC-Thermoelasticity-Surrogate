#!/usr/bin/env python
"""Held-out test evaluation and diagnostics for a checkpoint.

Used two ways:
  - called by train.py at the end of a run (evaluate_model)
  - standalone CLI:  python -m poly.evaluate --ckpt checkpoints/<dataset>/X.pt --gpu 2
    (any dataset and model, including the 3D e3nn models; --gpu -1 for CPU)

Test realizations are read only here; training and model selection never see them.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from poly import data as dataio
from poly.diagnostics import (
    edge_vs_random_corr,
    linegraph_vs_random_corr,
    save_preds,
    scatter_plot,
)
from poly.metrics import full_metrics, realization_means

RESULTS = ROOT / "results" / "cubic"


def predict_test(model, c, data, device, torch, batch_nodes: int = 50_000):
    """Model predictions over all TEST grains, in realization order.
    Returns predictions in the primary target space (log W/m or J)."""
    from poly.train import Batcher, to_device

    _, _, test = data["splits"]
    test_ids = np.where(test)[0]
    batcher = Batcher(c, data, test_ids, batch_nodes)
    zs = []
    model.eval()
    with torch.no_grad():
        for batch in batcher:
            x, g, ef, src, dst, inv_deg, _, _ = to_device(batch, device, torch)
            zs.append(model(x, g, ef, src, dst, inv_deg).cpu().numpy())
    z = np.concatenate(zs).astype(np.float64)
    if data.get("level", "node") == "edge":
        mask = test[c.edge_rep_idx()]
    else:
        mask = dataio.grain_mask(c, test)
    y_pred = data["baseline"][mask] + z * data["resid_std"] * data["scale"][mask]
    return y_pred


def evaluate_model(model, c, data, device, torch, run_name: str, wandb_run=None,
                   batch_nodes: int = 50_000, results_dir=None) -> dict:
    results_dir = Path(results_dir) if results_dir is not None else RESULTS
    results_dir.mkdir(parents=True, exist_ok=True)
    target = data["target"]
    _, _, test = data["splits"]
    if data.get("level", "node") == "edge":
        gmask = test[c.edge_rep_idx()]
        sizes = np.asarray(c.nedges)[test].astype(np.int64)
    else:
        gmask = dataio.grain_mask(c, test)
        sizes = dataio.subset_sizes(c, test)
    y_test = data["y"][gmask]
    base_test = data["baseline"][gmask]

    y_pred = predict_test(model, c, data, device, torch, batch_nodes)
    m = full_metrics(y_test, y_pred, sizes)
    mb = full_metrics(y_test, base_test, sizes)
    out = {f"{k}": v for k, v in m.items()}
    out["baseline_mse"] = mb["mse"]
    out["frac_baseline_err_removed"] = 1.0 - m["mse"] / mb["mse"]

    if target == "edge_dissip":
        out["exp_rmse_typical_factor"] = float(np.exp(np.sqrt(m["mse"])))
        # line-graph residual-correlation diagnostic for the per-edge target
        resid = y_test - y_pred
        evr = linegraph_vs_random_corr(c, resid, test)
        out.update(evr)
        png = scatter_plot(y_test, y_pred, f"{run_name} (held-out)",
                           results_dir / f"scatter_{run_name}.png")
        save_preds(y_test, y_pred, results_dir / f"preds_{run_name}.npy")
        if wandb_run is not None:
            import wandb
            wandb_run.log({f"scatter/{run_name}": wandb.Image(str(png))})
        with open(results_dir / f"eval_{run_name}.json", "w") as f:
            json.dump(out, f, indent=2, default=float)
        return out

    if target == "dissip":
        out["exp_rmse_typical_factor"] = float(np.exp(np.sqrt(m["mse"])))
        resid_for_graph = y_test - y_pred
        scatter_y, scatter_p = y_test, y_pred
    else:
        area_test = np.asarray(c.area, dtype=np.float64)[gmask]
        md = full_metrics(y_test / area_test, y_pred / area_test, sizes)
        out.update({f"density_{k}": v for k, v in md.items()})
        scale_r = realization_means(np.abs(y_test), sizes)
        rel = realization_means(np.abs(y_test - y_pred), sizes) / scale_r
        out["rel_err_median"] = float(np.median(rel))
        # energy graph diagnostics use density residuals (energy / grain area)
        resid_for_graph = (y_test - y_pred) / area_test
        scatter_y, scatter_p = y_test, y_pred

    evr = edge_vs_random_corr(c, resid_for_graph, test)
    out.update(evr)

    png = scatter_plot(scatter_y, scatter_p, f"{run_name} (held-out)",
                       results_dir / f"scatter_{run_name}.png")
    save_preds(y_test, y_pred, results_dir / f"preds_{run_name}.npy")

    if wandb_run is not None:
        import wandb

        wandb_run.log({f"scatter/{run_name}": wandb.Image(str(png))})

    with open(results_dir / f"eval_{run_name}.json", "w") as f:
        json.dump(out, f, indent=2, default=float)
    return out


def main():
    ap = argparse.ArgumentParser(
        description="Re-evaluate a saved checkpoint on the held-out test set. "
                    "Everything that defines the run (dataset, target, model, "
                    "feature flags, architecture) is read from the checkpoint.")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--gpu", type=int, required=True,
                    help="CUDA device index; -1 runs on the CPU")
    ap.add_argument("--cache", default=None,
                    help="cache directory (default: the checkpoint dataset's "
                         "own cache under data/)")
    ap.add_argument("--out-dir", default=None,
                    help="where eval_/preds_/scatter_<run> go (default: "
                         "results/<dataset>/, whose eval_/preds_/scatter_ files "
                         "are overwritten)")
    ap.add_argument("--batch-nodes", type=int, default=50_000)
    args = ap.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    import torch

    torch.set_num_threads(8)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    ckpt = torch.load(args.ckpt, map_location=device)
    from poly.train import (CONFIG_DEFAULTS, build_model_for, is_e3nn_model,
                            load_cache_for, prepare_graph_data)

    # older checkpoints predate some config keys; the defaults are the
    # values those runs used
    targs = dict(CONFIG_DEFAULTS) | ckpt["args"]
    dataset = targs["dataset"]
    c = load_cache_for(dataset, args.cache)
    # forward EVERY feature flag: any one of them changes the feature width, and
    # silently rebuilding the wrong set gives a shape error at best and a wrong
    # number at worst
    data = prepare_graph_data(
        c, targs["target"],
        targs["ablate_orientation"],
        targs["ablate_boundary"],
        targs["canonical"],
        targs["parity"],
        labframe=targs["labframe"],
        dataset=dataset,
        e3nn=is_e3nn_model(targs["model"]),
    )
    model = build_model_for(targs, data, torch).to(device)
    model.load_state_dict(ckpt["model"])
    print(f"{Path(args.ckpt).name}: {targs['model']} ({model.num_params():,} params), "
          f"dataset {dataset}, target {targs['target']}, "
          f"best epoch {ckpt.get('epoch')}, device {device}")

    run_name = Path(args.ckpt).stem
    out_dir = Path(args.out_dir) if args.out_dir else ROOT / "results" / dataset
    out = evaluate_model(model, c, data, device, torch, run_name,
                         batch_nodes=args.batch_nodes, results_dir=out_dir)
    print(json.dumps(out, indent=2, default=float))


if __name__ == "__main__":
    main()
