import unittest

import numpy as np

from cellnova.gateway import align_genes
from cellnova.pipeline import fit_camlc
from cellnova.quality import apply_quality
from cellnova.scenarios import make_scenario
from cellnova.types import ExpressionBatch


def _prepare(bundle):
    from cellnova.evaluate import _prepare as prepare

    return prepare(bundle)


class QualityTests(unittest.TestCase):
    def test_counts_are_normalized_and_failed_cells_drop(self):
        batch = ExpressionBatch(
            name="counts",
            expression=np.array([[0, 0, 0], [8, 1, 1], [4, 4, 2]], dtype=float),
            factors={
                "lab": np.array(["L1", "L1", "L1"]),
                "platform": np.array(["10x-v3", "10x-v3", "10x-v3"]),
                "protocol": np.array(["fresh", "fresh", "fresh"]),
                "batch": np.array(["B1", "B1", "B1"]),
            },
            pair_id=np.array([-1, -1, -1]),
            gene_ids=["A", "B", "C"],
            cell_ids=np.array(["c0", "c1", "c2"]),
            response=np.array([0.1, 0.2, 0.3]),
            matrix_kind="counts",
        )
        cleaned = apply_quality(batch, mito_fraction=np.array([0.4, 0.05, 0.05]))
        self.assertEqual(cleaned.n_cells, 2)
        self.assertEqual(cleaned.matrix_kind, "log_normalized")
        self.assertGreater(cleaned.expression[0, 0], 0)
        self.assertTrue(cleaned.provenance_id)

    def test_gene_alignment_reorders_columns(self):
        batch = ExpressionBatch(
            name="swap",
            expression=np.array([[1.0, 2.0, 3.0]]),
            factors={
                "lab": np.array(["L1"]),
                "platform": np.array(["10x-v3"]),
                "protocol": np.array(["fresh"]),
                "batch": np.array(["B1"]),
            },
            pair_id=np.array([-1]),
            gene_ids=["G1", "G0", "G2"],
            cell_ids=np.array(["c0"]),
        )
        aligned = align_genes(batch, ["G0", "G1", "G2"])
        self.assertEqual(aligned.expression[0].tolist(), [2.0, 1.0, 3.0])


class CamlcTests(unittest.TestCase):
    def test_execution_order_and_cross_lab_acceptance(self):
        bundle = make_scenario("A", 11)
        cleaned, public, _truth = _prepare(bundle)
        model = fit_camlc(
            cleaned["source"],
            cleaned["anchor_fit"],
            cleaned["anchor_offset"],
            cleaned["anchor_conformal"],
            bundle.pathway_gene_sets,
        )
        log = " ".join(model.execution_log)
        self.assertLess(log.index("1. quality"), log.index("3. paired"))
        self.assertLess(log.index("3. paired"), log.index("6. source"))
        self.assertLess(log.index("6. source"), log.index("8. local"))
        self.assertLess(model.distance_after, model.distance_before * 0.85)
        output = model.predict(public)
        self.assertTrue(output.cohort_accepted)
        self.assertTrue(np.isfinite(output.released).any())
        self.assertIn("technical", model.objective)

    def test_unseen_platform_releases_nothing(self):
        bundle = make_scenario("D", 11)
        cleaned, public, _truth = _prepare(bundle)
        model = fit_camlc(
            cleaned["source"],
            cleaned["anchor_fit"],
            cleaned["anchor_offset"],
            cleaned["anchor_conformal"],
            bundle.pathway_gene_sets,
        )
        output = model.predict(public)
        self.assertFalse(output.cohort_accepted)
        self.assertTrue(np.isnan(output.released).all())
        self.assertTrue(np.isfinite(output.y_hat).all())
        self.assertTrue(any(reason.startswith("UNSEEN_COVARIATE") for reason in output.reasons))

    def test_sealed_labels_are_rejected(self):
        bundle = make_scenario("A", 11)
        cleaned, public, _truth = _prepare(bundle)
        model = fit_camlc(
            cleaned["source"],
            cleaned["anchor_fit"],
            cleaned["anchor_offset"],
            cleaned["anchor_conformal"],
            bundle.pathway_gene_sets,
        )
        public.response = np.zeros(public.n_cells)
        with self.assertRaises(RuntimeError):
            model.predict(public)


if __name__ == "__main__":
    unittest.main()
