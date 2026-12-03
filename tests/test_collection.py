"""Verify the collection and the board used before training."""

from collections import Counter
import json
from pathlib import Path
import tempfile
import unittest

from data.loader import contexts, load_cases, select_cases
from data.synthetic import synthetic_collection
from lab4_core.losses.rl.graph_loss import Evaluator, fit_graph, predict
from lab4_core.network.graph import Graph, INPUTS, NODE_START
from lab4_core.reports.slideshow import write_reference_board
from train import select_validation_candidate


ROOT = Path(__file__).resolve().parents[1]


class CollectionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = load_cases(ROOT / "data/prepared")

    def test_synthetic_holdout_has_unseen_structures_with_the_same_mask(self):
        train, holdout = synthetic_collection()
        self.assertEqual((len(train), len(holdout)), (14, 6))
        self.assertEqual(len({case["name"] for case in [*train, *holdout]}), 20)
        schemas = {(case["inputs"], case["outputs"], case["parameter_names"])
                   for case in [*train, *holdout]}
        self.assertEqual(schemas, {(("x", "y"), ("f",), ("a", "b"))})
        train_signatures = {frozenset(case["reference"].signature_edges()) for case in train}
        self.assertEqual(len(train_signatures), len(train))
        trained_structures = train_signatures | {
            frozenset(case["reference"].signature_edges()) for case in self.cases
        }
        holdout_signatures = {frozenset(case["reference"].signature_edges()) for case in holdout}
        self.assertEqual(len(holdout_signatures), len(holdout))
        self.assertTrue(holdout_signatures.isdisjoint(trained_structures))

    def test_synthetic_interventions_target_inputs_used_by_the_reference(self):
        train, holdout = synthetic_collection()
        for case in [*train, *holdout]:
            with self.subTest(case=case["name"]):
                used_inputs = case["reference"].live().intersection(range(len(INPUTS)))
                zero_columns = case["zero_columns"]
                self.assertTrue(set(zero_columns).issubset(used_inputs))
                self.assertEqual(bool(zero_columns), len(used_inputs) > 1)

    def test_candidate_selection_uses_validation_observations(self):
        _, holdout = synthetic_collection()
        case = next(case for case in holdout if case["name"] == "synthetic_holdout_product")
        product = case["reference"]
        y = INPUTS.index("y")
        identity = Graph((("ID", y, -1),), (NODE_START,))
        test_inputs, _ = case["splits"]["test"]
        splits = dict(case["splits"], test=(test_inputs, test_inputs[:, y:y + 1]))
        misleading = dict(case, reference=identity, splits=splits)
        evaluator = Evaluator(misleading, (1., .002, 0., 100.), 32, 20.)
        selected, validation_mse = select_validation_candidate(evaluator, [identity, product])
        self.assertEqual(selected, product)
        self.assertLess(validation_mse, 1e-5)

    def test_active_cases_have_low_reference_error(self):
        main = select_cases(self.cases, "lab1")
        self.assertEqual([case["topic"] for case in main], list(range(1, 12)))
        self.assertEqual(Counter(case["kind"] for case in main),
                         {"measurement": 4, "simulation": 5, "analytic": 2})
        self.assertEqual(len(select_cases(self.cases, "controls")), 3)
        self.assertEqual(len({case["title"] for case in self.cases}), 14)
        self.assertEqual(contexts(self.cases, 24).shape, (14, 255, 24))
        for case in main:
            with self.subTest(case=case["name"]):
                graph = case["reference"]
                fit, reason = fit_graph(graph, *case["splits"]["train"], require_identifiable=True)
                self.assertIsNone(reason)
                for split in ("validation", "test"):
                    x, y = case["splits"][split]
                    predicted, reason = predict(graph, x, fit)
                    self.assertIsNone(reason)
                    error = ((predicted - y) ** 2).sum() / (y ** 2).sum()
                    self.assertLessEqual(error, .1 ** 2)

    def test_reference_board_uses_only_reference_graphs(self):
        with tempfile.TemporaryDirectory() as output:
            path = write_reference_board(self.cases, Path(output) / "reference.html")
            embedded = path.read_text().split('id="data">', 1)[1].split("</script>", 1)[0]
            contents = json.loads(embedded)
        self.assertEqual(contents["modes"], [])
        for case, task in zip(self.cases, contents["tasks"], strict=True):
            self.assertEqual(task["title"], case["title"])
            self.assertEqual(task["runs"], {})
            expected, labels = case["reference"].matrix(case["outputs"],
                                                        parameter_names=case["parameter_names"])
            compact, full = task["reference"]["matrices"]
            self.assertEqual(compact["labels"], labels)
            self.assertEqual(compact["edges"], [list(edge) for edge in zip(*expected.nonzero())])
            self.assertGreaterEqual(len(full["labels"]), len(labels))
