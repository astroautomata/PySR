from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import sympy  # type: ignore

from pysr import PySRRegressor
from pysr.export import add_export_formats
from pysr.export_sympy import create_sympy_symbols_map, pysr2sympy, sympy_mappings
from pysr.sr import calculate_scores


class TestPysr2SympyEquivalence(unittest.TestCase):
    def setUp(self):
        self.feature_names = ["x0", "x1", "x2", "x3", "x4"]
        self.base_locals = {
            **create_sympy_symbols_map(self.feature_names),
            **sympy_mappings,
        }

    def _ref_sympify(self, equation, extra=None):
        locs = {**self.base_locals, **(extra or {})}
        try:
            return sympy.sympify(equation, locals=locs, evaluate=False)
        except TypeError as e:
            if "got an unexpected keyword argument 'evaluate'" in str(e):
                return sympy.sympify(equation, locals=locs)
            raise

    def test_exact_structural_equivalence(self):
        cases: list[str | float | int | sympy.Expr] = [
            "0",
            "1",
            "1.5",
            "-1",
            "+1",
            "--x0",
            "-(-x0)",
            "+-x0",
            "-+x0",
            "+x0",
            "-x0",
            "x0 + x1",
            "x0 - x1",
            "x0 - x0",
            "x0 + x1 - x2 + x3",
            "x0 - (x1 + x2)",
            "x0 - (x1 - x2)",
            "-(x0 + x1)",
            "-(x0 - x1)",
            "x0 * x1",
            "x0 / x1",
            "x0 * x1 / x2 / x3",
            "x0 / (x1 * x2)",
            "x0 / (x1 / x2)",
            "-0.5 * x0",
            "x0 * -0.5",
            "x0 * (-0.5)",
            "-(x0 * x1)",
            "(-x0) * x1",
            "x0 * (-x1)",
            "-x0 / x1",
            "x0 / -x1",
            "-(x0 / x1)",
            "(-x0) / x1",
            "x0 / (-x1)",
            "(-0.5 * x0**2) / (1.0 + x1**2)",
            "-(0.5 * x0 + x1) * x2",
            "x0**2",
            "x0**-2",
            "2**3",
            "0 / x0",
            "x0 / 0",
            "1.5e-3 * x0",
            ".5 * x0 + 5.",
            "x0 +\n x1",
            "0.5 * x0 + sin(x1) * cos(x2) - x3**2 / (1.0 + x4**2)",
            "sqrt(x0**2 + x1**2) + log(abs(x2) + 1.0)",
            "acosh(abs(x0) + 1.0) + atanh(x1) + round(x2)",
            "max(x0, x1, x2) + min(x1, x2)",
            "greater(x0, x1) + less_equal(x2, x3) + relu(x4) + clamp(x0, 0.0, 1.0)",
            "div(x0, x1) + inv(x2) + square(x3) + cube(x4)",
            "pi",
            "E",
            "I",
            "oo",
            "nan",
            "x0 == x1",
            "x0 < x1",
            "x0 <= x1",
            "x0 > x1",
            "x0 >= x1",
            "x0 != x1",
            "x0 | x1",
            "x0 & x1",
            "x0 ^ 1",
            "x0!",
            "unknown_custom_fn(x0, x1)",
            1.5,
            42,
            sympy.Symbol("x0"),
        ]
        for expr in cases:
            with self.subTest(expr=expr):
                got = pysr2sympy(expr, feature_names_in=self.feature_names)
                ref = self._ref_sympify(expr)
                self.assertEqual(str(got), str(ref))
                self.assertEqual(sympy.srepr(got), sympy.srepr(ref))

    def test_extra_sympy_mappings(self):
        extra = {"my_cos": sympy.cos, "my_fn": sympy.Function("my_fn")}
        for expr in ["my_cos(x0) + x1", "my_fn(x0, x1)"]:
            with self.subTest(expr=expr):
                got = pysr2sympy(
                    expr,
                    feature_names_in=self.feature_names,
                    extra_sympy_mappings=extra,
                )
                ref = self._ref_sympify(expr, extra=extra)
                self.assertEqual(sympy.srepr(got), sympy.srepr(ref))

    def test_invalid_equations_raise_type_error(self):
        for bad in ["x0 +", "", "def f(): pass", "x0(1)"]:
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError) as cm:
                    pysr2sympy(bad, feature_names_in=self.feature_names)
                self.assertIn(f"Error processing equation '{bad}'", str(cm.exception))


class TestAddExportFormatsAndScores(unittest.TestCase):
    def test_add_export_formats_preserves_input_and_index(self):
        df = pd.DataFrame(
            {
                "complexity": [1, 3, 5],
                "loss": [2.0, 0.5, 0.01],
                "equation": ["1.5", "x0 + x1", "sin(x0)**2 + cos(x1)"],
            },
            index=["row_a", "row_b", "row_c"],
        )
        df_snapshot = df.copy(deep=True)
        exports = add_export_formats(df, feature_names_in=["x0", "x1"])

        pd.testing.assert_frame_equal(df, df_snapshot)
        self.assertEqual(list(exports.index), ["row_a", "row_b", "row_c"])
        self.assertEqual(list(exports.columns), ["sympy_format", "lambda_format"])

        X = np.array([[0.5, 1.2], [-0.3, 0.7]])
        np.testing.assert_allclose(exports.iloc[0]["lambda_format"](X), [1.5, 1.5])
        np.testing.assert_allclose(
            exports.iloc[1]["lambda_format"](X), X[:, 0] + X[:, 1]
        )
        np.testing.assert_allclose(
            exports.iloc[2]["lambda_format"](X), np.sin(X[:, 0]) ** 2 + np.cos(X[:, 1])
        )

    def test_calculate_scores_matches_expected(self):
        df = pd.DataFrame(
            {
                "complexity": [1, 2, 4, 5],
                "loss": [10.0, 1.0, 0.1, 0.0],
            },
            index=[10, 20, 30, 40],
        )
        scores = calculate_scores(df)
        self.assertEqual(list(scores.index), [10, 20, 30, 40])
        expected = np.array(
            [
                0.0,
                -np.log(1.0 / 10.0) / 1,
                -np.log(0.1 / 1.0) / 2,
                np.inf,
            ]
        )
        np.testing.assert_allclose(scores["score"].to_numpy(), expected)

    def test_latex_refreshes_only_once(self):
        csv_data = "Complexity,Loss,Equation\n" '1,1.0,"1.0"\n' '3,0.01,"cos(x0)**2"\n'
        with tempfile.TemporaryDirectory() as tmpdir:
            run_dir = Path(tmpdir) / "run_latex"
            run_dir.mkdir()
            (run_dir / "hall_of_fame.csv").write_text(csv_data, encoding="utf-8")
            model = PySRRegressor.from_file(
                run_directory=run_dir,
                n_features_in=1,
                feature_names_in=["x0"],
                binary_operators=["+", "-", "*", "/"],
                unary_operators=["cos"],
            )
            with patch.object(model, "refresh", wraps=model.refresh) as mock_refresh:
                tex = model.latex()
            self.assertEqual(mock_refresh.call_count, 1)
            self.assertEqual(tex, r"\cos^{2}{\left(x_{0} \right)}")
