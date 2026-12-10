"""Reproduce the numerical checks used in the report. Run with unittest."""

import unittest
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from PIL import Image
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tasks import plot_regions

ROOT = Path(__file__).resolve().parent


class ReportChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.iris = load_iris()
        cls.y = cls.iris.target
        cls.train, cls.val = train_test_split(
            np.arange(len(cls.y)), test_size=0.3, stratify=cls.y, random_state=42
        )
        X = cls.iris.data[:, 2:4]
        cls.Z = StandardScaler().fit(X[cls.train]).transform(X)

    def test_direct_class_boundary(self):
        xx, yy = np.meshgrid([0.0, 1.0], [0.0, 1.0])
        labels = np.array([[0, 2], [0, 2]])
        ax = Figure().subplots()
        plot_regions(ax, xx, yy, labels, np.array([[0, 0], [1, 1]]), [0, 2])
        mesh = ax.collections[0]
        np.testing.assert_array_equal(mesh.get_array().reshape(2, 2), labels)
        np.testing.assert_allclose(ax.get_xlim(), (0, 1))
        np.testing.assert_allclose(ax.get_ylim(), (0, 1))

    def test_validation_errors(self):
        for model, expected in [
            (LogisticRegression(max_iter=500), [[15, 0, 0], [0, 14, 1], [0, 3, 12]]),
            (RandomForestClassifier(n_estimators=100, random_state=42),
             [[15, 0, 0], [0, 14, 1], [0, 1, 14]]),
        ]:
            with self.subTest(model=type(model).__name__):
                model.fit(self.Z[self.train], self.y[self.train])
                np.testing.assert_array_equal(model.classes_, [0, 1, 2])
                pred = model.predict(self.Z[self.val])
                np.testing.assert_array_equal(confusion_matrix(self.y[self.val], pred), expected)

    def test_binary_probes(self):
        keep = self.y > 0
        model = LogisticRegression(max_iter=1000).fit(
            self.iris.data[keep, 1:4], self.y[keep]
        )
        np.testing.assert_array_equal(model.classes_, [1, 2])
        probes = [[2.9, 4.95, width] for width in (1.30, 1.60, 1.90)]
        np.testing.assert_allclose(
            model.predict_proba(probes)[:, 1], [0.324, 0.499, 0.674], atol=0.002
        )

    def test_replay_changes(self):
        with np.load(ROOT / "data/learning_states.npz") as states:
            scores = self.Z @ states["weights"] + states["biases"][:, None, :]
        pred = scores[:, self.val].argmax(axis=2)
        change_epochs, change_rows = np.where(np.diff(pred[150:], axis=0))
        np.testing.assert_array_equal(change_epochs + 151, [156, 165, 172, 286])
        np.testing.assert_array_equal(self.val[change_rows], [133, 56, 134, 106])

    def test_deliverables(self):
        for stem in ("logistic_regions", "forest_regions", "logistic_probabilities",
                     "forest_probabilities", "boundary_3d", "probability_3d",
                     "learning_accuracy"):
            with Image.open(ROOT / "outputs" / (stem + ".png")) as image:
                image.verify()
        for epoch in (0, 15, 300):
            with Image.open(ROOT / f"epoch_{epoch}.png") as image:
                image.verify()
        with Image.open(ROOT / "learning_replay.gif") as gif:
            self.assertEqual(gif.n_frames, 301)
            gif.seek(300)
            gif.load()


if __name__ == "__main__":
    unittest.main()
