"""Fit the Lorentz force on dimensionless groups instead of raw variables.

When every input has known physical units and some product of powers of the inputs
has the target's units, the Buckingham pi theorem says the target can be written as
y = M(x) * f(pi_1, ..., pi_k): M is such a product, and each pi_j is a dimensionless
product of powers of the inputs. There are n - rank(D) groups, where D is the
dimension matrix. Here the target F = q (E + B v sin(theta)) has five inputs over
four base units (kg, m, s, A), but D has rank 3, so the search sees two dimensionless
groups and has to find f = 1 + sin(pi_2) / pi_1.
`reduce_units` finds M and the groups with exact linear algebra in SymPy; PySR then
fits f on the groups, and `in_original_variables` substitutes them back so the
answer is a formula in q, E, B, v and theta that is dimensionally consistent by
construction.
"""

import numpy as np
import sympy as sp

from pysr import PySRRegressor

NAMES = ["q", "E", "B", "v", "theta"]
# Exponents of the base units (kg, m, s, A) for each input, and for the target.
UNITS = {
    "q": {"s": 1, "A": 1},
    "E": {"kg": 1, "m": 1, "s": -3, "A": -1},
    "B": {"kg": 1, "s": -2, "A": -1},
    "v": {"m": 1, "s": -1},
    "theta": {},
}
TARGET_UNITS = {"kg": 1, "m": 1, "s": -2}
BASE = ["kg", "m", "s", "A"]


def reduce_units(names, units, target_units, base):
    """Exponents of a monomial with the target's units, and of a basis of groups.

    Columns of the dimension matrix are the inputs, rows the base units. A particular
    solution of D p = t gives the monomial; the integer nullspace of D gives the
    dimensionless groups. A single input that already has the target's units is used as
    the monomial when there is one, which keeps the result easy to read.
    """
    D = sp.Matrix([[units[n].get(b, 0) for n in names] for b in base])
    t = sp.Matrix([target_units.get(b, 0) for b in base])
    monomial = None
    for i in range(len(names)):
        if D[:, i] == t:
            monomial = [int(j == i) for j in range(len(names))]
            break
    if monomial is None:
        p = sp.symbols(f"p0:{len(names)}")
        solutions = sp.linsolve((D, t), *p)
        if not solutions:
            missing = "no product of the inputs has the target's units"
            raise ValueError(f"{missing}; add the missing dimensional constants")
        (general,) = solutions
        free = set().union(*(sp.sympify(e).free_symbols for e in general))
        monomial = [sp.nsimplify(e.subs({s: 0 for s in free})) for e in general]
    groups = []
    for v in D.nullspace():
        v = v * sp.ilcm(1, *(sp.fraction(sp.nsimplify(e))[1] for e in v))
        v = v / sp.igcd(0, 0, *(int(e) for e in v if e != 0))
        if next(e for e in v if e != 0) < 0:
            v = -v
        groups.append([sp.nsimplify(e) for e in v])
    return monomial, groups


def power_product(symbols, exponents):
    return sp.Mul(*(s**e for s, e in zip(symbols, exponents)))


SYMBOLS = sp.symbols(NAMES)
MONOMIAL_EXPONENTS, GROUP_EXPONENTS = reduce_units(NAMES, UNITS, TARGET_UNITS, BASE)
MONOMIAL = power_product(SYMBOLS, MONOMIAL_EXPONENTS)
GROUPS = [power_product(SYMBOLS, g) for g in GROUP_EXPONENTS]
_monomial = sp.lambdify(SYMBOLS, MONOMIAL, "numpy")
_groups = [sp.lambdify(SYMBOLS, g, "numpy") for g in GROUPS]


def to_groups(raw):
    """Raw inputs (columns in NAMES order) to the dimensionless groups."""
    return np.column_stack([np.broadcast_to(g(*raw.T), len(raw)) for g in _groups])


def monomial(raw):
    return np.broadcast_to(_monomial(*raw.T), len(raw)).astype(float)


def lorentz_force(raw):
    q, E, B, v, theta = raw.T
    return q * (E + B * v * np.sin(theta))


def experiments(n, seed):
    """Every input uniform in [1, 5], as in the AI Feynman benchmark (I.12.11)."""
    return np.random.default_rng(seed).uniform(1, 5, (n, len(NAMES)))


RAW = experiments(500, seed=0)
X = to_groups(RAW)
y = lorentz_force(RAW) / monomial(RAW)
VARIABLE_NAMES = [f"pi{j + 1}" for j in range(len(GROUPS))]

HELD_OUT = experiments(500, seed=12345)

MODEL_KWARGS = dict(
    binary_operators=["+", "-", "*", "/"],
    unary_operators=["sin"],
    maxsize=20,
    niterations=40,
    precision=64,
    verbosity=0,
)


def in_original_variables(model):
    """The selected equation with each group replaced by its product of inputs."""
    pis = sp.symbols(VARIABLE_NAMES)
    return MONOMIAL * model.sympy().subs(dict(zip(pis, GROUPS)))


def check(model):
    """F reproduced on unseen inputs, from the formula in the original variables."""
    formula = sp.lambdify(SYMBOLS, in_original_variables(model), "numpy")
    predicted = formula(*HELD_OUT.T)
    truth = lorentz_force(HELD_OUT)
    return bool(np.max(np.abs(predicted - truth)) < 1e-6 * np.max(np.abs(truth)))


def main():
    print("monomial:", MONOMIAL, " groups:", ", ".join(map(str, GROUPS)))
    model = PySRRegressor(**MODEL_KWARGS, random_state=0)
    model.fit(X, y, variable_names=VARIABLE_NAMES)
    print(model.equations_[["complexity", "loss", "equation"]].to_string(index=False))
    print("\nin the original variables:", sp.simplify(in_original_variables(model)))
    print("matches on held-out inputs:", check(model))


if __name__ == "__main__":
    main()
