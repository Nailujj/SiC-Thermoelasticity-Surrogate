"""Evaluate the paper's tensor cases and regenerate its two figures.

run_study: archive references -> probe prediction/fits -> tensors -> metrics -> plots.
Use the plot subcommand to regenerate figures from saved tensors without inference.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from poly.homogenization import TensorEvaluator
from poly.homogenization.metrics import (
    relative_frobenius_errors, mean_relative_frobenius_error, tensor_subgroups,
    subgroup_component_mae, subgroup_error_contributions,
)
from poly.homogenization.references import (
    ReferenceTensor, read_reference_archive, read_specimens, aligned_references,
)

PAPER_TASKS = [{'key': '2D_C',
  'dimension': '2D',
  'tensor': 'Stiffness',
  'title': '2D c-SiC',
  'quantity': 'Elasticity',
  'symbol': 'C',
  'units': 'GPa',
  'n': 4945,
  'axes': ['11', '22', '12'],
  'cases': ['energy-mpnn-h128-l5',
            'energy-mpnn-h128-l5-augment',
            'energy-mpnn-h128-l5-canon-so2',
            'energy-mpnn-h128-l5-canon-parity'],
  'labels': ['Lab', 'Augmented', 'Invariant', 'Parity']},
 {'key': '2D_K',
  'dimension': '2D',
  'tensor': 'Thermal k',
  'title': '2D c-SiC',
  'quantity': 'Conductivity',
  'symbol': 'K',
  'units': 'W/(m K)',
  'n': 4945,
  'axes': ['x', 'y'],
  'cases': ['cubic-conductivity-mpnn-h128-l5-labframe',
            'cubic-conductivity-mpnn-h128-l5-labframe-augment',
            'cubic-conductivity-mpnn-h128-l5-invariant',
            'cubic-conductivity-mpnn-h128-l5-parity'],
  'labels': ['Lab', 'Augmented', 'Invariant', 'Parity']},
 {'key': '3D_C',
  'dimension': '3D',
  'tensor': 'Stiffness',
  'title': '3D h-SiC',
  'quantity': 'Elasticity',
  'symbol': 'C',
  'units': 'GPa',
  'n': 2047,
  'axes': ['11', '22', '33', '23', '13', '12'],
  'cases': ['3d-energy-mpnn-h128-l5',
            '3d-energy-mpnn-h128-l5-augment',
            '3d-energy-mpnn-h128-l5-canon',
            '3d-energy-e3nnv3-l5'],
  'labels': ['Lab', 'Augmented', 'Invariant', 'e3nn']},
 {'key': '3D_K',
  'dimension': '3D',
  'tensor': 'Thermal k',
  'title': '3D h-SiC',
  'quantity': 'Conductivity',
  'symbol': 'K',
  'units': 'W/(m K)',
  'n': 2047,
  'axes': ['x', 'y', 'z'],
  'cases': ['3d-conductivity-mpnn-h128-l5-labframe',
            '3d-conductivity-mpnn-h128-l5-labframe-augment',
            '3d-conductivity-mpnn-h128-l5-invariant',
            '3d-conductivity-e3nnv3-l5'],
  'labels': ['Lab', 'Augmented', 'Invariant', 'e3nn']}]

PAPER_CHECKPOINTS = {'energy-mpnn-h128-l5': {'energy': 'cubic/energy-mpnn-h128-l5.pt'},
 'energy-mpnn-h128-l5-augment': {'energy': 'cubic/energy-mpnn-h128-l5-augment.pt'},
 'energy-mpnn-h128-l5-canon-so2': {'energy': 'cubic/energy-mpnn-h128-l5-canon-so2.pt'},
 'energy-mpnn-h128-l5-canon-parity': {'energy': 'cubic/energy-mpnn-h128-l5-canon-parity.pt'},
 'cubic-conductivity-mpnn-h128-l5-labframe': {'bulk': 'cubic/dissip-mpnn-h128-l5-labframe.pt',
                                              'interface': 'cubic/interface-mpnn-h128-l5-labframe.pt'},
 'cubic-conductivity-mpnn-h128-l5-labframe-augment': {'bulk': 'cubic/dissip-mpnn-h128-l5-labframe-augment.pt',
                                                      'interface': 'cubic/interface-mpnn-h128-l5-labframe-augment.pt'},
 'cubic-conductivity-mpnn-h128-l5-invariant': {'bulk': 'cubic/dissip-mpnn-h128-l5.pt',
                                               'interface': 'cubic/interface-mpnn-h128-l5.pt'},
 'cubic-conductivity-mpnn-h128-l5-parity': {'bulk': 'cubic/dissip-mpnn-h128-l5-parity.pt',
                                            'interface': 'cubic/interface-mpnn-h128-l5-parity.pt'},
 '3d-energy-mpnn-h128-l5': {'energy': '3d/3d-energy-mpnn-h128-l5.pt'},
 '3d-energy-mpnn-h128-l5-augment': {'energy': '3d/3d-energy-mpnn-h128-l5-augment.pt'},
 '3d-energy-mpnn-h128-l5-canon': {'energy': '3d/3d-energy-mpnn-h128-l5-canon.pt'},
 '3d-energy-e3nnv3-l5': {'energy': '3d/3d-energy-e3nnv3-l5.pt'},
 '3d-conductivity-mpnn-h128-l5-labframe': {'bulk': '3d/3d-dissip-mpnn-h128-l5-labframe.pt',
                                           'interface': '3d/3d-edge_dissip-mpnn-h128-l5-labframe.pt'},
 '3d-conductivity-mpnn-h128-l5-labframe-augment': {'bulk': '3d/3d-dissip-mpnn-h128-l5-labframe-augment.pt',
                                                   'interface': '3d/3d-edge_dissip-mpnn-h128-l5-labframe-augment.pt'},
 '3d-conductivity-mpnn-h128-l5-invariant': {'bulk': '3d/3d-dissip-mpnn-h128-l5.pt',
                                            'interface': '3d/3d-edge_dissip-mpnn-h128-l5.pt'},
 '3d-conductivity-e3nnv3-l5': {'bulk': '3d/3d-dissip-e3nnv3-l5.pt',
                               'interface': '3d/3d-edge_dissip-e3nnv3-l5.pt'}}

@dataclass
class ModelCase:
    case_id: str
    task: str                         # 2D_C, 2D_K, 3D_C, or 3D_K
    cache_path: Path
    energy_checkpoint: Path | None = None
    bulk_checkpoint: Path | None = None
    interface_checkpoint: Path | None = None


@dataclass
class CaseResult:
    case_id: str
    task: str
    cache_indices: np.ndarray
    source_row_indices: np.ndarray
    measures: np.ndarray
    predicted: np.ndarray             # C in GPa, K in the solver convention
    reference: np.ndarray             # C in GPa, symmetric FLUX-derived K
    diagnostics: dict | None = None


def run_study(cases, *, reference_archives, specimen_tables,
              output_dir, device="cpu", feature_chunk=256, batch_nodes=50_000,
              diagnostics=False):
    """Run all paper cases using shared tensor fits, then regenerate both final figures.

    reference_archives and specimen_tables map '2D'/'3D' to input paths.
    Specimen tables supply audited cache/source identities and reference
    area_m2 or volume_m3; the 3D tensor archive itself contains no volumes.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    references, specimens = {}, {}
    for domain in ("2D", "3D"):
        references[domain] = read_reference_archive(reference_archives[domain], int(domain[0]))
        specimens[domain] = read_specimens(specimen_tables[domain], int(domain[0]))

    results = []
    for case in cases:
        print(f"Evaluating {case.case_id}", flush=True)
        result = evaluate_case(
            case, specimens[case.task[:2]], references[case.task[:2]],
            device=device, feature_chunk=feature_chunk,
            batch_nodes=batch_nodes, diagnostics=diagnostics,
        )
        save_case_result(result, output_dir / "tensors")
        results.append(result)

    figures = regenerate_figures(results, output_dir=output_dir)
    return results, figures


def evaluate_case(case, specimens, references, *, device="cpu", feature_chunk=256,
                   batch_nodes=50_000, diagnostics=False):
    """Use TensorEvaluator to predict probes AND fit one checkpoint case."""
    if case.task not in {"2D_C", "2D_K", "3D_C", "3D_K"}:
        raise ValueError("Unknown tensor task")
    dimension, symbol = int(case.task[0]), case.task[-1]
    ids = specimens["cache_index"].to_numpy(dtype=int)
    source_rows = specimens["source_row_index"].to_numpy(dtype=int)
    # This is an audited property of the original 3D release, not a general
    # assumption that arbitrary cache and CSV positions are interchangeable.
    if dimension == 3 and not np.array_equal(ids, source_rows):
        raise ValueError("The paper's original 3D cache requires matching cache/source row IDs")
    if dimension == 3 and np.any(source_rows == 4768):
        raise ValueError("Source row 4768 is a training fixture, not a paper test reference")
    reference = aligned_references(specimens, references, symbol)
    measure_column = "area_m2" if dimension == 2 else "volume_m3"
    measures = specimens[measure_column].to_numpy(dtype=float)

    evaluator = TensorEvaluator.load(
        case.cache_path, energy_checkpoint=case.energy_checkpoint,
        bulk_checkpoint=case.bulk_checkpoint, interface_checkpoint=case.interface_checkpoint,
        device=device,
    )
    predictor = evaluator.predictor
    if predictor.dimension != dimension:
        raise ValueError("Checkpoint dimension differs from the case task")
    if np.any(ids < 0) or np.any(ids >= predictor.specimen_count):
        raise ValueError("Specimen manifest contains an invalid cache index")
    cache = predictor.full_cache
    for field in ("seed", "ngrains"):
        if not np.array_equal(np.asarray(getattr(cache, field))[ids], specimens[field].to_numpy()):
            raise ValueError(f"Cache {field} does not match the specimen manifest")
    if not predictor.splits[2][ids].all():
        raise ValueError("Paper evaluation requires reconstructed test specimens")

    # This is the shared inference + tensor-fitting call, not a new fitter.
    fitted = evaluator.evaluate(
        ids, reference_measures=measures, probes="plots", diagnostics=diagnostics,
        feature_chunk=feature_chunk, batch_nodes=batch_nodes,
    )
    predicted = fitted.stiffness_gpa if symbol == "C" else fitted.conductivity
    if predicted is None:
        raise ValueError("The case did not supply the checkpoint(s) for its tensor kind")
    details = None
    if fitted.diagnostics is not None:
        details = fitted.diagnostics["stiffness" if symbol == "C" else "conductivity"]
    return CaseResult(case.case_id, case.task, ids,
                      specimens["source_row_index"].to_numpy(dtype=int),
                      measures, predicted, reference, details)


def save_case_result(result, directory):
    """Retain compact tensors so future metric/figure changes need no inference."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    arrays = dict(case_id=result.case_id, task=result.task,
                  cache_indices=result.cache_indices, source_row_indices=result.source_row_indices,
                  measures=result.measures, predicted=result.predicted, reference=result.reference)
    for key, value in (result.diagnostics or {}).items():
        if value is not None:
            arrays[f"diagnostic__{key}"] = value
    path = directory / f"{result.case_id}.npz"
    np.savez_compressed(path, **arrays)
    return path


def load_case_result(path):
    with np.load(path, allow_pickle=False) as data:
        diagnostics = {key.removeprefix("diagnostic__"): data[key] for key in data.files
                       if key.startswith("diagnostic__")}
        return CaseResult(str(data["case_id"].item()), str(data["task"].item()),
                          data["cache_indices"], data["source_row_indices"], data["measures"],
                          data["predicted"], data["reference"], diagnostics or None)


def _figure_inputs(results, tasks):
    """Recompute every scientific quantity consumed by the approved renderers."""
    by_id = {result.case_id: result for result in results}
    required = {case_id for task in tasks for case_id in task["cases"]}
    if len(by_id) != len(results) or set(by_id) != required:
        raise ValueError("The two paper figures require exactly their 16 named cases")
    errors, shares, maes, matrices = [], [], [], {}
    for task in tasks:
        dimension, symbol = int(task["dimension"][0]), task["symbol"]
        groups = tensor_subgroups(dimension, symbol)
        first = by_id[task["cases"][0]]
        first_order = np.argsort(first.cache_indices)
        if len(first.cache_indices) != task["n"]:
            raise ValueError(f"{task['key']} expects {task['n']} specimens")
        matrices[task["key"]] = dict(signed_mean=first.reference.mean(axis=0).tolist(),
                                     mean_absolute=np.abs(first.reference).mean(axis=0).tolist())
        for case_id in task["cases"]:
            case = by_id[case_id]
            order = np.argsort(case.cache_indices)
            if case.task != task["key"] or not np.array_equal(case.cache_indices[order], first.cache_indices[first_order]):
                raise ValueError("Compared models must use identical specimen cohorts")
            if not np.array_equal(case.reference[order], first.reference[first_order]):
                raise ValueError("Compared models must use identical reference tensors")
            errors.append(dict(case_id=case_id, task=task["key"], n=len(case.cache_indices),
                               mean_error_pct=mean_relative_frobenius_error(case.predicted, case.reference)))
            for row in subgroup_error_contributions(case.predicted, case.reference, groups):
                shares.append(dict(case_id=case_id, task=task["key"], **row))
            for group_id, value in subgroup_component_mae(case.predicted, case.reference, groups).items():
                maes.append(dict(case_id=case_id, task=task["key"], group_id=group_id, raw_mae=value))
    return dict(tasks=tasks, errors=pd.DataFrame(errors), shares=pd.DataFrame(shares),
                mae=pd.DataFrame(maes), matrices=matrices)

def paper_cases(checkpoint_root, cache_paths):
    """checkpoint_root contains cubic/ and 3d/ from the checkpoint releases."""
    cases = []
    for task in PAPER_TASKS:
        for case_id in task["cases"]:
            paths = {role: Path(checkpoint_root)/path for role, path in PAPER_CHECKPOINTS[case_id].items()}
            cases.append(ModelCase(case_id, task["key"], Path(cache_paths[task["dimension"]]),
                                   paths.get("energy"), paths.get("bulk"), paths.get("interface")))
    return cases


def regenerate_figures(results, *, output_dir):
    """All scientific inputs are recomputed; plotting has no workshop dependencies."""
    from paper.fig_tensors import render_figures

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    data = _figure_inputs(results, PAPER_TASKS)
    for name, table in [("mean_relative_frobenius", data["errors"]),
                        ("subgroup_contributions", data["shares"]), ("subgroup_mae", data["mae"])]:
        table.to_csv(output_dir/f"{name}.csv", index=False)
    (output_dir/"reference_mean_matrices.json").write_text(json.dumps(data["matrices"], indent=2)+"\n")
    return render_figures(data, output_dir)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    evaluate = commands.add_parser("evaluate", help="Run released models against archive references")
    evaluate.add_argument("--checkpoint-root", required=True, type=Path)
    for dimension in (2, 3):
        evaluate.add_argument(f"--cache-{dimension}d", required=True, type=Path)
        evaluate.add_argument(f"--references-{dimension}d", required=True, type=Path)
        evaluate.add_argument(f"--specimens-{dimension}d", required=True, type=Path)
    evaluate.add_argument("--device", default="cpu")
    evaluate.add_argument("--feature-chunk", type=int, default=256)
    evaluate.add_argument("--batch-nodes", type=int, default=50_000)
    evaluate.add_argument("--fit-diagnostics", action="store_true")
    evaluate.add_argument("--output", required=True, type=Path)
    plot = commands.add_parser("plot", help="Reduce metrics and plot saved tensor NPZs")
    plot.add_argument("--tensors", required=True, type=Path)
    plot.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.command == "plot":
        results = [load_case_result(path) for path in sorted(args.tensors.glob("*.npz"))]
        paths = regenerate_figures(results, output_dir=args.output)
    else:
        cache_paths = {"2D": args.cache_2d, "3D": args.cache_3d}
        _, paths = run_study(
            paper_cases(args.checkpoint_root, cache_paths),
            reference_archives={"2D": args.references_2d, "3D": args.references_3d},
            specimen_tables={"2D": args.specimens_2d, "3D": args.specimens_3d},
            output_dir=args.output, device=args.device,
            feature_chunk=args.feature_chunk, batch_nodes=args.batch_nodes,
            diagnostics=args.fit_diagnostics,
        )
    for name, path in paths.items():
        print(f"{name}: {path}")


if __name__ == "__main__":
    main()
