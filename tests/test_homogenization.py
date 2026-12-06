"""Portable NumPy tests for the workflow, fitters, and shared batching loop."""

import unittest
from unittest.mock import patch
import warnings

import numpy as np

from poly.homogenization import ProbeSet, TensorEvaluator, default_probes
from poly.homogenization.prediction import (
    mechanical_loads, thermal_loads, predict_probe_totals,
)
from scripts import evaluate_tensors as figures
import pandas as pd


def specimen_measures(dimension, ids):
    return (1e-6 if dimension == 2 else 1e-9) * (1 + np.asarray(ids) / 4)


def known_stiffness(dimension, ids):
    width = 3 if dimension == 2 else 6
    base = np.diag(np.arange(width) * 20 + 400.0) + 15
    return (1 + np.asarray(ids)[:, None, None] / 10) * base


def known_conductivity(dimension, ids):
    base = np.diag(np.arange(dimension) * 20 + 300.0) + 7
    return (1 + np.asarray(ids)[:, None, None] / 10) * base


class SyntheticCache:
    def __init__(self, dimension, ids):
        self.dimension, self.ids = dimension, np.asarray(ids, dtype=int)
        self.Nr = len(self.ids)
        self.ngrains, self.nedges = 3 + self.ids, 2 + self.ids
        self.G, self.E = int(self.ngrains.sum()), int(self.nedges.sum())
        self.inputs = np.zeros((self.Nr, 6 if dimension == 2 else 10))

    def rep_idx(self):
        return np.repeat(np.arange(self.Nr), self.ngrains)

    def edge_rep_idx(self):
        return np.repeat(np.arange(self.Nr), self.nedges)


class AnalyticPredictor:
    """Supply known physical responses through the real graph-chunking loop."""

    def __init__(self, dimension):
        self.dimension = dimension
        self.cache = SyntheticCache(dimension, np.arange(5))
        self.specimen_count = 5
        self.has_energy_model = self.has_conductivity_models = True
        self.canonical_2d_energy = False
        self.splits = (np.array([1, 1, 0, 0, 0], bool), np.array([0, 0, 1, 0, 0], bool),
                       np.array([0, 0, 0, 1, 1], bool))
        self.feature_chunk_sizes = []
        self.node_budgets = []

    def _subset(self, cache, ids):
        self.feature_chunk_sizes.append(len(ids))
        return SyntheticCache(self.dimension, cache.ids[ids])

    def _physical_items(self, cache, target, node_budget):
        self.node_budgets.append(node_budget)
        dimension, ids = self.dimension, cache.ids
        measures = specimen_measures(dimension, ids)
        if target == "energy":
            if dimension == 2:
                strains = cache.inputs[:, [0, 2, 1]].copy()
            else:
                strains = cache.inputs[:, :6].copy()
            strains[:, dimension:] *= 2
            tensors_pa = known_stiffness(dimension, ids) * 1e9
            total = 0.5 * measures * np.einsum("ni,nij,nj->n", strains, tensors_pa, strains)
            total += (ids + 1) * 1e-9 + strains @ np.arange(1, strains.shape[1] + 1) * 1e-4
            return np.repeat(total / cache.ngrains, cache.ngrains)
        gradients = cache.inputs[:, -dimension:]
        total = 0.5 * measures * np.einsum(
            "ni,nij,nj->n", gradients, known_conductivity(dimension, ids), gradients
        )
        if target == "bulk":
            return np.repeat(0.7 * total / cache.ngrains, cache.ngrains)
        return np.repeat(0.3 * total / cache.nedges, cache.nedges)

    def _totals(self, ids, loads, target, batching):
        def predict_items(cache, node_budget):
            return self._physical_items(cache, target, node_budget)

        return predict_probe_totals(
            self.cache, ids, loads, subset_cache=self._subset, predict_items=predict_items,
            item_kind="interfaces" if target == "interface" else "grains", batching=batching,
        )

    def predict_energy(self, ids, strains, batching):
        return self._totals(ids, mechanical_loads(strains, self.dimension), "energy", batching)

    def predict_bulk_dissipation(self, ids, gradients, batching):
        return self._totals(ids, thermal_loads(gradients, self.dimension), "bulk", batching)

    def predict_interface_dissipation(self, ids, gradients, batching):
        return self._totals(ids, thermal_loads(gradients, self.dimension), "interface", batching)


class EvaluatorTests(unittest.TestCase):
    def test_preset_counts(self):
        expected = {("dns", 2): (13, 0, 6, 0), ("dns", 3): (43, 1, 12, 1),
                    ("plots", 2): (25, 0, 12, 2), ("plots", 3): (85, 2, 48, 2)}
        for (preset, dimension), counts in expected.items():
            probes = default_probes(dimension, preset)
            actual = (probes.strain_fit.sum(), (~probes.strain_fit).sum(),
                      probes.gradient_fit.sum(), (~probes.gradient_fit).sum())
            self.assertEqual(actual, counts)

    def test_single_set_and_chunk_equivalence(self):
        ids = [4, 1, 3]
        for dimension in (2, 3):
            predictor = AnalyticPredictor(dimension)
            evaluator = TensorEvaluator(predictor)
            measures = specimen_measures(dimension, ids)
            for preset in ("dns", "plots"):
                many = evaluator.evaluate(ids, reference_measures=measures, probes=preset,
                                          feature_chunk=17, batch_nodes=13, diagnostics=True,
                                          return_responses=True)
                one = evaluator.evaluate(4, reference_measures=measures[0], probes=preset,
                                         feature_chunk=1, batch_nodes=3)
                together = evaluator.evaluate(ids, reference_measures=measures, probes=preset,
                                              feature_chunk=10_000, batch_nodes=50_000)
                np.testing.assert_array_equal(many.cache_indices, ids)
                np.testing.assert_allclose(many.stiffness_gpa, known_stiffness(dimension, ids), rtol=1e-10, atol=1e-8)
                np.testing.assert_allclose(many.conductivity, known_conductivity(dimension, ids), rtol=1e-10, atol=1e-8)
                for name in ("stiffness_gpa", "conductivity"):
                    np.testing.assert_allclose(getattr(one, name)[0], getattr(many, name)[0], rtol=1e-11, atol=1e-8)
                    np.testing.assert_allclose(getattr(together, name), getattr(many, name), rtol=1e-11, atol=1e-8)
                self.assertEqual(many.responses.total_energy.shape[0], len(ids))
                self.assertLess(np.max(many.diagnostics["stiffness"]["fit_residual_relative"]), 1e-10)
            predictor.feature_chunk_sizes.clear()
            evaluator.evaluate("test", reference_measures=specimen_measures(dimension, [3, 4]),
                               feature_chunk=7, batch_nodes=19)
            self.assertLessEqual(max(predictor.feature_chunk_sizes), 7)
            self.assertEqual(predictor.node_budgets[-1], 19)
            np.testing.assert_array_equal(predictor.cache.inputs, 0)

    def test_named_sets_and_reference_mapping(self):
        evaluator = TensorEvaluator(AnalyticPredictor(3))
        mapping = {i: float(specimen_measures(3, i)) for i in range(5)}
        for name, ids in [("train", [0, 1]), ("validation", [2]), ("test", [3, 4]), ("all", list(range(5)))]:
            result = evaluator.evaluate(name, reference_measures=mapping)
            np.testing.assert_array_equal(result.cache_indices, ids)

    def test_custom_heldout_and_one_tensor_kind(self):
        predictor = AnalyticPredictor(2)
        evaluator = TensorEvaluator(predictor)
        defaults = default_probes(2)
        probes = ProbeSet(strains=np.vstack([defaults.strains, [1.23e-4, -0.7e-4, 0.4e-4]]),
                          strain_fit=np.r_[defaults.strain_fit, False])
        predict_energy = predictor.predict_energy

        def with_bad_heldout(ids, strains, batching):
            responses = predict_energy(ids, strains, batching)
            responses[:, -1] += 1
            return responses

        predictor.predict_energy = with_bad_heldout
        result = evaluator.evaluate([3, 1], reference_measures=specimen_measures(2, [3, 1]),
                                    probes=probes, diagnostics=True)
        np.testing.assert_allclose(result.stiffness_gpa, known_stiffness(2, [3, 1]), rtol=1e-10, atol=1e-8)
        self.assertIsNone(result.conductivity)
        self.assertTrue(np.all(result.diagnostics["stiffness"]["heldout_residual_relative"] > 0.9))
        thermal = evaluator.evaluate(0, reference_measures=1e-6,
                                     probes=ProbeSet(gradients=defaults.gradients, gradient_fit=defaults.gradient_fit))
        self.assertIsNone(thermal.stiffness_gpa)

    def test_warning_and_load_conventions(self):
        predictor = AnalyticPredictor(2)
        evaluator = TensorEvaluator(predictor)
        with warnings.catch_warnings(record=True) as observed:
            warnings.simplefilter("always")
            evaluator.evaluate(0, reference_measures=1e-6, probes="dns")
        self.assertFalse(observed)
        predictor.canonical_2d_energy = True
        with self.assertWarnsRegex(UserWarning, "Equal-biaxial"):
            evaluator.evaluate(0, reference_measures=1e-6, probes="dns")
        np.testing.assert_array_equal(mechanical_loads(np.array([[1, 2, 3.0]]), 2), [[1, 1.5, 2, 0, 0, 0]])

    def test_invalid_inputs_fail_before_prediction(self):
        predictor = AnalyticPredictor(3)
        evaluator = TensorEvaluator(predictor)
        for ids in ([], [1, 1], [-1], [5], [1.5]):
            with self.assertRaises(ValueError):
                evaluator.evaluate(ids, reference_measures=1e-9)
        with self.assertRaises(ValueError):
            evaluator.evaluate(0, reference_measures=-1)
        with self.assertRaises(ValueError):
            evaluator.evaluate(0, reference_measures=1e-9, probes=ProbeSet(strains=np.zeros((30, 6))))
        with self.assertRaisesRegex(ValueError, "nonzero gradients"):
            gradients = np.vstack([np.eye(3), [1, 1, 0], [1, 0, 1], [0, 1, 1], [0, 0, 0]])
            evaluator.evaluate(0, reference_measures=1e-9, probes=ProbeSet(gradients=gradients))
        self.assertFalse(predictor.feature_chunk_sizes)


class FigureMetricTests(unittest.TestCase):
    def test_mean_relative_error_counts_both_mirrors(self):
        reference = np.eye(2)
        predicted = reference + np.array([[0, 0.1], [0.1, 0]])
        self.assertAlmostEqual(figures.mean_relative_frobenius_error(predicted, reference), 10.0)
        with self.assertRaises(ValueError):
            figures.relative_frobenius_errors(predicted, np.zeros((2, 2)))

    def test_current_mean_error_share_not_old_squared_share(self):
        reference = np.repeat(np.eye(2)[None], 2, axis=0)
        errors = np.array([
            [[np.sqrt(0.2), np.sqrt(0.8)], [np.sqrt(0.8), np.sqrt(0.2)]],
            [[np.sqrt(7.2), np.sqrt(1.8)], [np.sqrt(1.8), np.sqrt(7.2)]],
        ])
        groups = figures.tensor_subgroups(2, "K")
        contributions = figures.subgroup_error_contributions(reference + errors, reference, groups)
        diagonal = next(row for row in contributions if row["group_id"] == 5)
        # r=[1,3], diagonal fractions=[.2,.8]: current=65%, old=74%.
        self.assertAlmostEqual(diagonal["mean_relative_error_share_pct"], 65.0)
        self.assertAlmostEqual(diagonal["mean_relative_error_allocation_pct"], 130.0)
        total = sum(row["mean_relative_error_allocation_pct"] for row in contributions)
        self.assertAlmostEqual(total, figures.mean_relative_frobenius_error(reference + errors, reference))
        zero = figures.subgroup_error_contributions(reference, reference, groups)
        self.assertTrue(all(row["mean_relative_error_share_pct"] == 0 for row in zero))

    def test_subgroups_partition_each_tensor(self):
        for dimension in (2, 3):
            for symbol in ("C", "K"):
                groups = figures.tensor_subgroups(dimension, symbol)
                coverage = sum(mask.astype(int) for mask in groups.values())
                np.testing.assert_array_equal(coverage, 1)
                matrix = np.eye(len(coverage))
                mae = figures.subgroup_component_mae(matrix + 0.2, matrix, groups)
                self.assertTrue(all(abs(value - 0.2) < 1e-12 for value in mae.values()))

    def test_case_runner_uses_v2_fits_and_source_identity(self):
        predictor = AnalyticPredictor(3)
        predictor.full_cache = predictor.cache
        predictor.cache.seed = np.arange(5) + 100
        ids = np.array([4, 3])
        metadata = pd.DataFrame(dict(
            cache_index=ids, source_row_index=ids, seed=predictor.cache.seed[ids],
            ngrains=predictor.cache.ngrains[ids], volume_m3=specimen_measures(3, ids),
        ))
        references = {
            i: figures.ReferenceTensor(i, known_stiffness(3, [i])[0], known_conductivity(3, [i])[0])
            for i in ids
        }
        case = figures.ModelCase("synthetic", "3D_C", "unused_cache", energy_checkpoint="unused.pt")
        with patch.object(figures.TensorEvaluator, "load", return_value=TensorEvaluator(predictor)):
            result = figures.evaluate_case(case, metadata, references, feature_chunk=7, batch_nodes=19)
        np.testing.assert_allclose(result.predicted, result.reference, rtol=1e-10, atol=1e-8)
        np.testing.assert_array_equal(result.source_row_indices, [4, 3])
        with patch.object(figures.TensorEvaluator, "load") as load_model:
            bad_metadata = metadata.copy()
            bad_metadata.loc[0, "source_row_index"] = 4768
            with self.assertRaises(ValueError):
                figures.evaluate_case(case, bad_metadata, references)
            load_model.assert_not_called()


if __name__ == "__main__":
    unittest.main()
