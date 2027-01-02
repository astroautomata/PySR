from __future__ import annotations

import copy
import pickle
import unittest
import warnings
from typing import Literal
from unittest.mock import patch

import numpy as np
import pandas as pd
import sympy  # type: ignore

from pysr import PySRRegressor
from pysr.export_numpy import CallableEquation, sympy2numpy
from pysr.export_sympy import pysr2sympy
from pysr.sr import idx_model_selection


class TestCallableEquation(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.RandomState(0)
        self.feature_names = ["x0", "x1", "x2"]
        self.symbols = sympy.symbols(self.feature_names)
        self.X_pos = self.rng.uniform(0.2, 1.5, size=(32, 3))
        self.X_signed = self.rng.uniform(-0.8, 0.8, size=(32, 3))

    def test_compiled_lambda_is_reused_across_calls(self):
        eq = pysr2sympy("square(x0) + sin(x1)", feature_names_in=self.feature_names)
        fn = sympy2numpy(eq, self.symbols)
        with patch(
            "pysr.export_numpy.lambdify",
            wraps=sympy.lambdify,
        ) as mock_lambdify:
            out1 = fn(self.X_signed)
            out2 = fn(self.X_signed)
            self.assertEqual(mock_lambdify.call_count, 1)
            np.testing.assert_allclose(out1, out2)

    def test_exact_equivalence_across_operators(self):
        cases = [
            ("1", self.X_signed),
            ("1.5", self.X_signed),
            ("-2.5", self.X_signed),
            ("pi", self.X_signed),
            ("x0", self.X_signed),
            ("x0 + x1 - x2", self.X_signed),
            ("x0 * x1 / x2", self.X_pos),
            ("square(x0) + cube(x1) + x2**4", self.X_signed),
            ("1 / x0 + 1 / x1**2 + sqrt(x2) + 1 / sqrt(x2)", self.X_pos),
            (
                "sin(x0) + cos(x1) + tan(x2) + exp(x0) + log(x1) + log10(x2) + log1p(x0)",
                self.X_pos,
            ),
            (
                "abs(x0) + sign(x1) + floor(x2) + ceil(x0) + round(x1) + cbrt(x2)",
                self.X_signed,
            ),
            ("log_abs(x0) + log10_abs(x1) + sqrt_abs(x2)", self.X_signed),
            ("max(x0, x1, x2) + min(x0, x1, x2) + mod(x0, x2)", self.X_pos),
            (
                "greater(x0, x1) + less(x0, x1) + greater_equal(x0, x1) + less_equal(x0, x1)",
                self.X_signed,
            ),
            (
                "relu(x0) + cond(x1, x2) + logical_or(x0, x1) + logical_and(x0, x1)",
                self.X_signed,
            ),
            ("clamp(x0, -0.5, 0.5) + clamp(x1, x2, x0)", self.X_signed),
        ]
        for eq_str, X in cases:
            with self.subTest(equation=eq_str):
                eq = pysr2sympy(eq_str, feature_names_in=self.feature_names)
                fn = sympy2numpy(eq, self.symbols)
                got = fn(X)
                ref = sympy.lambdify(self.symbols, eq)(*X.T) * np.ones((X.shape[0],))
                self.assertEqual(got.shape, (X.shape[0],))
                self.assertEqual(got.dtype, ref.dtype)
                np.testing.assert_allclose(
                    got, ref, rtol=1e-12, atol=1e-12, equal_nan=True
                )

    def test_bare_symbol_output_does_not_alias_input(self):
        eq = pysr2sympy("x0", feature_names_in=self.feature_names)
        fn = sympy2numpy(eq, self.symbols)
        X = self.X_signed.copy()
        out = fn(X)
        out[0] = 999.0
        self.assertEqual(X[0, 0], self.X_signed[0, 0])

    def test_dataframe_input_and_column_order(self):
        eq = pysr2sympy("x0 - 2.0 * x2", feature_names_in=self.feature_names)
        fn = sympy2numpy(eq, self.symbols)
        df_reordered = pd.DataFrame(
            {
                "x2": self.X_signed[:, 2],
                "x0": self.X_signed[:, 0],
                "x1": self.X_signed[:, 1],
            }
        )
        got = fn(df_reordered)
        expected = self.X_signed[:, 0] - 2.0 * self.X_signed[:, 2]
        np.testing.assert_allclose(got, expected)

        df_missing = pd.DataFrame(
            {"x0": self.X_signed[:, 0], "x1": self.X_signed[:, 1]}
        )
        with self.assertRaises(KeyError):
            fn(df_missing)

    def test_selection_mask_filtering(self):
        selected_symbols = sympy.symbols(["x0", "x2"])
        eq = pysr2sympy("x0 + x2", feature_names_in=["x0", "x2"])
        mask = np.array([True, False, True, False], dtype=np.bool_)
        fn = sympy2numpy(eq, selected_symbols, selection=mask)
        X_full = self.rng.randn(16, 4)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            out = fn(X_full)
        self.assertEqual(len(caught), 1)
        np.testing.assert_allclose(out, X_full[:, 0] + X_full[:, 2])

    def test_pickle_deepcopy_and_legacy_state_compat(self):
        eq = pysr2sympy("square(x0) + x1", feature_names_in=self.feature_names)
        mask = np.array([True, True, True], dtype=np.bool_)
        fn = sympy2numpy(eq, self.symbols, selection=mask)
        expected = fn(self.X_signed)

        restored = pickle.loads(pickle.dumps(fn))
        np.testing.assert_allclose(restored(self.X_signed), expected)

        copied = copy.deepcopy(fn)
        np.testing.assert_allclose(copied(self.X_signed), expected)

        # Simulate unpickling a legacy checkpoint lacking internal attributes
        legacy_state = {
            "_sympy": eq,
            "_sympy_symbols": self.symbols,
            "_selection": mask,
        }
        legacy_obj = CallableEquation.__new__(CallableEquation)
        legacy_obj.__setstate__(legacy_state)
        np.testing.assert_allclose(legacy_obj(self.X_signed), expected)


class TestPredictAndSelection(unittest.TestCase):
    @staticmethod
    def _build_model(
        equations: list[str],
        losses: list[float],
        feature_names: list[str] | None = None,
        selection_mask: np.ndarray | None = None,
        model_selection: Literal["best", "accuracy", "score"] = "best",
        nout: int = 1,
    ) -> PySRRegressor:
        if feature_names is None:
            feature_names = ["x0", "x1", "x2"]
        model = PySRRegressor(model_selection=model_selection)
        model.nout_ = nout
        model.n_features_in_ = len(feature_names)
        model.feature_names_in_ = np.array(feature_names, dtype=object)
        model.display_feature_names_in_ = model.feature_names_in_.copy()
        model.selection_mask_ = (
            np.ones(len(feature_names), dtype=np.bool_)
            if selection_mask is None
            else selection_mask
        )
        df = pd.DataFrame(
            {
                "equation": equations,
                "loss": losses,
                "complexity": list(range(1, len(equations) + 1)),
                "score": [0.0] + [1.0 / (i + 1) for i in range(1, len(equations))],
            }
        )
        from pysr.export import add_export_formats

        exports = add_export_formats(
            df,
            feature_names_in=model.feature_names_in_,
            selection_mask=model.selection_mask_,
        )
        full = pd.concat([df, exports], axis=1)
        model.equations_ = full if nout == 1 else [full.copy() for _ in range(nout)]
        return model

    def test_predict_ndarray_and_dataframe_paths(self):
        rng = np.random.RandomState(42)
        X = rng.randn(25, 3)
        model = self._build_model(
            ["1.0", "x0", "square(x0) - 2.0 * x1 + relu(x2)"],
            [5.0, 2.0, 0.01],
        )
        expected = X[:, 0] ** 2 - 2.0 * X[:, 1] + np.maximum(X[:, 2], 0.0)

        np.testing.assert_allclose(model.predict(X), expected)
        np.testing.assert_allclose(model.predict(X.tolist()), expected)
        np.testing.assert_allclose(
            model.predict(X.astype(np.float32)), expected, rtol=1e-6
        )

        # RangeIndex DataFrame leaves caller columns untouched
        df_range = pd.DataFrame(X)
        np.testing.assert_allclose(model.predict(df_range), expected)
        self.assertIsInstance(df_range.columns, pd.RangeIndex)

        # Named DataFrame with reordered columns and spaces
        model_named = self._build_model(
            ["1.0", "feat_0", "square(feat_0) - 2.0 * feat_1 + relu(feat_2)"],
            [5.0, 2.0, 0.01],
            feature_names=["feat_0", "feat_1", "feat_2"],
        )
        df_reordered = pd.DataFrame(
            {"feat 2": X[:, 2], "feat_0": X[:, 0], "feat_1": X[:, 1]}
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            np.testing.assert_allclose(model_named.predict(df_reordered), expected)
        self.assertTrue(any("Spaces" in str(w.message) for w in caught))

        # Already-ordered DataFrame without copy/reindex overhead
        df_exact = pd.DataFrame(X, columns=["x0", "x1", "x2"])
        np.testing.assert_allclose(model.predict(df_exact), expected)

    def test_predict_validation_errors(self):
        rng = np.random.RandomState(1)
        X = rng.randn(10, 3)
        model = self._build_model(["x0 + x1"], [0.1])

        with self.assertRaises(ValueError):
            model.predict(X[:, :2])
        with self.assertRaises(ValueError):
            model.predict(np.array([1.0, 2.0, 3.0]))
        X_nan = X.copy()
        X_nan[0, 0] = np.nan
        with self.assertRaises(ValueError):
            model.predict(X_nan)
        with self.assertRaises(ValueError):
            model.predict(np.empty((0, 3)))

    def test_predict_with_feature_selection_mask(self):
        rng = np.random.RandomState(7)
        X_full = rng.randn(20, 4)
        mask = np.array([False, True, False, True], dtype=np.bool_)
        model = self._build_model(
            ["x1 + x3"],
            [0.01],
            feature_names=["x1", "x3"],
            selection_mask=mask,
        )
        expected = X_full[:, 1] + X_full[:, 3]
        np.testing.assert_allclose(model.predict(X_full), expected)
        np.testing.assert_allclose(model.predict(X_full[:, mask]), expected)
        with self.assertRaises(ValueError):
            model.predict(X_full[:, :3])

    def test_predict_multi_output(self):
        rng = np.random.RandomState(3)
        X = rng.randn(15, 3)
        model = self._build_model(
            ["1.0", "x0", "square(x1)"],
            [2.0, 1.0, 0.01],
            nout=2,
        )
        got = model.predict(X)
        expected = np.column_stack([X[:, 1] ** 2, X[:, 1] ** 2])
        self.assertEqual(got.shape, (15, 2))
        np.testing.assert_allclose(got, expected)

        got_idx = model.predict(X, index=[1, 2])
        expected_idx = np.column_stack([X[:, 0], X[:, 1] ** 2])
        np.testing.assert_allclose(got_idx, expected_idx)

    def test_idx_model_selection_best_edge_cases(self):
        df = pd.DataFrame(
            {
                "loss": [1.0, 0.1, 0.01, 0.014, 0.02],
                "score": [-np.inf, -np.inf, 0.5, 1.0, 0.3],
            },
            index=[10, 20, 30, 40, 50],
        )
        self.assertEqual(idx_model_selection(df, "best"), 40)

        # Tie breaking picks first occurrence
        df_tie = pd.DataFrame(
            {"loss": [1.0, 0.5, 0.5], "score": [0.1, 2.0, 2.0]},
            index=["a", "b", "c"],
        )
        self.assertEqual(idx_model_selection(df_tie, "best"), "b")

        # All-NaN losses still raise ValueError from pandas idxmax
        df_nan = pd.DataFrame({"loss": [np.nan, np.nan], "score": [1.0, 2.0]})
        with self.assertRaises(ValueError):
            idx_model_selection(df_nan, "best")
