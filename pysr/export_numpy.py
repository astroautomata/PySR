"""Code for exporting discovered expressions to numpy"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd
import sympy  # type: ignore
from numpy.typing import NDArray
from sympy import (  # type: ignore
    Expr,
    Number,
    Rational,
    StrictGreaterThan,
    StrictLessThan,
    Symbol,
    lambdify,
)

try:
    from sympy.printing.numpy import SciPyPrinter as _BaseNumPyPrinter  # type: ignore
except ImportError:  # pragma: no cover
    from sympy.printing.numpy import NumPyPrinter as _BaseNumPyPrinter  # type: ignore


class _FastNumPyPrinter(_BaseNumPyPrinter):  # type: ignore
    """NumPy code printer that replaces slow scalar pow/select paths with direct ops."""

    def _print_Pow(self, expr):
        exp = expr.exp
        if isinstance(expr.base, (Symbol, Number)):
            base = self._print(expr.base)
            if exp is sympy.S.NegativeOne:
                return f"(1.0 / {base})"
            if exp == sympy.S(2):
                return f"({base} * {base})"
            if exp == sympy.S(3):
                return f"({base} * {base} * {base})"
            if exp == sympy.S(4):
                return f"({base} * {base} * {base} * {base})"
            if exp == sympy.S(-2):
                return f"(1.0 / ({base} * {base}))"
        if exp == Rational(1, 2):
            return f"sqrt({self._print(expr.base)})"
        if exp == Rational(-1, 2):
            return f"(1.0 / sqrt({self._print(expr.base)}))"
        return super()._print_Pow(expr)

    def _print_Piecewise(self, expr):
        if len(expr.args) == 2:
            (e1, c1), (e2, c2) = expr.args
            if c2 is sympy.S.true:
                return f"where({self._print(c1)}, {self._print(e1)}, {self._print(e2)})"
        if len(expr.args) == 3:
            (e1, c1), (e2, c2), (e3, c3) = expr.args
            if (
                c3 is sympy.S.true
                and isinstance(c1, StrictLessThan)
                and isinstance(c2, StrictGreaterThan)
                and c1.lhs == c2.lhs == e3
                and c1.rhs == e1
                and c2.rhs == e2
                and isinstance(e1, Number)
                and isinstance(e2, Number)
                and e1.is_finite
                and e2.is_finite
                and e1.is_extended_real
                and e2.is_extended_real
                and float(e1) <= float(e2)
            ):
                return f"clip({self._print(e3)}, {self._print(e1)}, {self._print(e2)})"
        return super()._print_Piecewise(expr)


_LAMBDIFY_PRINTER_SETTINGS = {
    "fully_qualified_modules": False,
    "inline": True,
    "allow_unknown_functions": True,
}


def sympy2numpy(eqn, sympy_symbols, *, selection=None):
    return CallableEquation(eqn, sympy_symbols, selection=selection)


class CallableEquation:
    """Simple wrapper for numpy lambda functions built with sympy"""

    _sympy: Expr
    _sympy_symbols: list[Symbol]
    _selection: NDArray[np.bool_] | None

    def __init__(self, eqn, sympy_symbols, selection=None):
        self._sympy = eqn
        self._sympy_symbols = sympy_symbols
        self._selection = selection
        self._compiled_lambda = None
        self._symbol_names = tuple(map(str, sympy_symbols))
        self._n_selected: int | None = (
            int(np.count_nonzero(selection)) if selection is not None else None
        )

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state["_compiled_lambda"] = None
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._compiled_lambda = None
        if "_symbol_names" not in self.__dict__:
            self._symbol_names = tuple(map(str, self._sympy_symbols))
        if "_n_selected" not in self.__dict__:
            selection = self.__dict__.get("_selection")
            self._n_selected = (
                int(np.count_nonzero(selection)) if selection is not None else None
            )

    def __repr__(self):
        return f"PySRFunction(X=>{self._sympy})"

    def __call__(self, X):
        expected_shape = (X.shape[0],)
        fn = self.__dict__.get("_compiled_lambda")
        if fn is None:
            fn = self._lambda

        if isinstance(X, pd.DataFrame):
            result = fn(*(X[name].to_numpy() for name in self._symbol_names))
        else:
            selection = self._selection
            if selection is not None:
                n_selected = self.__dict__.get("_n_selected")
                if n_selected is None:
                    n_selected = int(np.count_nonzero(selection))
                    self._n_selected = n_selected
                if X.shape[1] != n_selected:
                    warnings.warn(
                        "`X` should be of shape (n_samples, len(self._selection)). "
                        "Automatically filtering `X` to selection. "
                        "Note: Filtered `X` column order may not match column order in fit "
                        "this may lead to incorrect predictions and other errors."
                    )
                    X = X[:, selection]

            result = fn(*X.T)

        if isinstance(result, np.ndarray) and result.shape == expected_shape:
            if result.flags.owndata:
                return result
            return result.copy()

        if np.ndim(result) == 0:
            return np.full(expected_shape, result * 1.0)

        return np.asarray(result) * np.ones(expected_shape)

    @property
    def _lambda(self):
        compiled = self.__dict__.get("_compiled_lambda")
        if compiled is None:
            compiled = lambdify(
                self._sympy_symbols,
                self._sympy,
                printer=_FastNumPyPrinter(_LAMBDIFY_PRINTER_SETTINGS),
            )
            self._compiled_lambda = compiled
        return compiled
