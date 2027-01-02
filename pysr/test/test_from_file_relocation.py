from __future__ import annotations

import os
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from pysr import PySRRegressor


class TestFromFileRelocatedCheckpoint(unittest.TestCase):
    @staticmethod
    def _create_saved_run(
        root: Path,
        *,
        run_id: str = "run_orig",
        nout: int = 1,
        clear_equations: bool = False,
    ) -> Path:
        run_dir = root / "original_parent" / run_id
        run_dir.mkdir(parents=True, exist_ok=True)

        model = PySRRegressor(
            binary_operators=["+", "-", "*", "/"],
            unary_operators=["cos", "sin"],
        )
        model.nout_ = nout
        model.n_features_in_ = 2
        model.feature_names_in_ = np.array(["x0", "x1"])
        model.display_feature_names_in_ = np.array(["x0", "x1"])
        model.selection_mask_ = np.ones(2, dtype=np.bool_)
        model.output_directory_ = str(run_dir.parent)
        model.run_id_ = run_id

        eq_df = pd.DataFrame(
            {
                "complexity": [1, 3, 5],
                "loss": [1.0, 0.2, 0.001],
                "equation": ["1.0", "x0 + x1", "cos(x0) + x1**2"],
            }
        )
        if nout == 1:
            eq_df.to_csv(run_dir / "hall_of_fame.csv", index=False)
            model.refresh()
            if clear_equations:
                model.equations_ = None
        else:
            for i in range(1, nout + 1):
                out_df = eq_df.copy()
                out_df["equation"] = [f"{i}.0", f"{i} * (x0 + x1)", f"{i} * x0"]
                out_df.to_csv(run_dir / f"hall_of_fame_output{i}.csv", index=False)
            model.refresh()
            if clear_equations:
                model.equations_ = None

        checkpoint_path = model.get_pkl_filename()
        import pickle

        with open(checkpoint_path, "wb") as f:
            pickle.dump(model, f)
        return run_dir

    def test_relocated_checkpoint_supports_exports_and_refresh(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            orig_dir = self._create_saved_run(root, run_id="run_orig")

            moved_dir = root / "relocated_parent" / "run_moved"
            shutil.move(str(orig_dir), str(moved_dir))

            model = PySRRegressor.from_file(run_directory=moved_dir)
            self.assertEqual(model.output_directory_, str(moved_dir.parent))
            self.assertEqual(model.run_id_, "run_moved")
            self.assertEqual(model.get_equation_file(), moved_dir / "hall_of_fame.csv")

            # All export/refresh methods must resolve the moved directory
            self.assertEqual(
                str(model.sympy()), str(model.equations_.iloc[-1]["sympy_format"])
            )
            self.assertIn("x_{0}", model.latex())
            refreshed = model.get_hof()
            self.assertEqual(len(refreshed), 3)

            X = np.array([[0.5, 2.0], [1.0, -0.5]])
            np.testing.assert_allclose(model.predict(X), np.cos(X[:, 0]) + X[:, 1] ** 2)

    def test_relocated_checkpoint_with_backup_csv_and_trailing_slash(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            orig_dir = self._create_saved_run(root, run_id="run_bak")
            (orig_dir / "hall_of_fame.csv").rename(orig_dir / "hall_of_fame.csv.bak")

            moved_dir = root / "moved_bak" / "run_bak"
            shutil.move(str(orig_dir), str(moved_dir))

            model = PySRRegressor.from_file(run_directory=str(moved_dir) + os.sep)
            self.assertEqual(model.run_id_, "run_bak")
            self.assertEqual(str(model.sympy(1)), "x0 + x1")

    def test_relocated_checkpoint_without_equations_loaded(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            orig_dir = self._create_saved_run(
                root, run_id="run_empty_eq", clear_equations=True
            )

            moved_dir = root / "new_home" / "run_rebuilt"
            shutil.move(str(orig_dir), str(moved_dir))

            model = PySRRegressor.from_file(run_directory=moved_dir)
            self.assertIsNotNone(model.equations_)
            self.assertEqual(len(model.equations_), 3)
            self.assertEqual(str(model.sympy(2)), "x1**2 + cos(x0)")

    def test_relocated_checkpoint_without_csv_still_predicts(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            orig_dir = self._create_saved_run(root, run_id="pkl_only")
            (orig_dir / "hall_of_fame.csv").unlink()

            moved_dir = root / "pkl_only_moved"
            shutil.move(str(orig_dir), str(moved_dir))

            model = PySRRegressor.from_file(run_directory=moved_dir)
            X = np.array([[0.0, 3.0], [np.pi / 2, 1.0]])
            np.testing.assert_allclose(model.predict(X), np.cos(X[:, 0]) + X[:, 1] ** 2)

    def test_relocated_multi_output_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            orig_dir = self._create_saved_run(root, run_id="multi_run", nout=2)

            moved_dir = root / "moved_multi" / "multi_run"
            shutil.move(str(orig_dir), str(moved_dir))

            model = PySRRegressor.from_file(run_directory=moved_dir)
            self.assertEqual(model.output_directory_, str(moved_dir.parent))
            self.assertEqual(model.run_id_, "multi_run")
            self.assertEqual(
                [str(s) for s in model.sympy(index=[1, 1])],
                ["1*(x0 + x1)", "2*(x0 + x1)"],
            )
            self.assertEqual(len(model.get_hof()), 2)
