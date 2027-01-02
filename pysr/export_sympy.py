"""Define utilities to export to sympy"""

from __future__ import annotations

import ast
import builtins
import keyword
import types
from collections.abc import Callable
from typing import Any

import sympy  # type: ignore
from sympy import sympify
from sympy.codegen.cfunctions import log2, log10  # type: ignore
from sympy.parsing.sympy_parser import convert_xor as t_convert_xor  # type: ignore
from sympy.parsing.sympy_parser import parse_expr, standard_transformations

from .utils import ArrayLike

sympy_mappings = {
    "div": lambda x, y: x / y,
    "inv": lambda x: 1 / x,
    "mult": lambda x, y: x * y,
    "sqrt": lambda x: sympy.sqrt(x),
    "sqrt_abs": lambda x: sympy.sqrt(abs(x)),
    "cbrt": lambda x: sympy.sign(x) * sympy.cbrt(abs(x)),
    "square": lambda x: x**2,
    "cube": lambda x: x**3,
    "plus": lambda x, y: x + y,
    "sub": lambda x, y: x - y,
    "neg": lambda x: -x,
    "pow": lambda x, y: x**y,
    "pow_abs": lambda x, y: abs(x) ** y,
    "cos": sympy.cos,
    "sin": sympy.sin,
    "tan": sympy.tan,
    "cosh": sympy.cosh,
    "sinh": sympy.sinh,
    "tanh": sympy.tanh,
    "exp": sympy.exp,
    "acos": sympy.acos,
    "asin": sympy.asin,
    "atan": sympy.atan,
    "acosh": lambda x: sympy.acosh(x),
    "acosh_abs": lambda x: sympy.acosh(abs(x) + 1),
    "asinh": sympy.asinh,
    "atanh": lambda x: sympy.atanh(sympy.Mod(x + 1, 2) - sympy.S(1)),
    "atanh_clip": lambda x: sympy.atanh(sympy.Mod(x + 1, 2) - sympy.S(1)),
    "abs": abs,
    "mod": sympy.Mod,
    "erf": sympy.erf,
    "erfc": sympy.erfc,
    "log": lambda x: sympy.log(x),
    "log10": lambda x: log10(x),
    "log2": lambda x: log2(x),
    "log1p": lambda x: sympy.log(x + 1),
    "log_abs": lambda x: sympy.log(abs(x)),
    "log10_abs": lambda x: sympy.log(abs(x), 10),
    "log2_abs": lambda x: sympy.log(abs(x), 2),
    "log1p_abs": lambda x: sympy.log(abs(x) + 1),
    "floor": sympy.floor,
    "ceil": sympy.ceiling,
    "sign": sympy.sign,
    "gamma": sympy.gamma,
    "round": lambda x: sympy.ceiling(x - 0.5),
    "max": lambda *args: sympy.Max(*args),
    "min": lambda *args: sympy.Min(*args),
    "greater": lambda x, y: sympy.Piecewise((1.0, x > y), (0.0, True)),
    "less": lambda x, y: sympy.Piecewise((1.0, x < y), (0.0, True)),
    "greater_equal": lambda x, y: sympy.Piecewise((1.0, x >= y), (0.0, True)),
    "less_equal": lambda x, y: sympy.Piecewise((1.0, x <= y), (0.0, True)),
    "cond": lambda x, y: sympy.Piecewise((y, x > 0), (0.0, True)),
    "logical_or": lambda x, y: sympy.Piecewise((1.0, (x > 0) | (y > 0)), (0.0, True)),
    "logical_and": lambda x, y: sympy.Piecewise((1.0, (x > 0) & (y > 0)), (0.0, True)),
    "relu": lambda x: sympy.Piecewise((0.0, x < 0), (x, True)),
    "fma": lambda x, y, z: x * y + z,
    "muladd": lambda x, y, z: x * y + z,
    "clamp": lambda x, min_val, max_val: sympy.Piecewise(
        (min_val, x < min_val), (max_val, x > max_val), (x, True)
    ),
}


_SYMPY_EVAL_FALSE_FUNCS = frozenset(
    {
        "Abs",
        "im",
        "re",
        "sign",
        "arg",
        "conjugate",
        "acos",
        "acot",
        "acsc",
        "asec",
        "asin",
        "atan",
        "acosh",
        "acoth",
        "acsch",
        "asech",
        "asinh",
        "atanh",
        "cos",
        "cot",
        "csc",
        "sec",
        "sin",
        "tan",
        "cosh",
        "coth",
        "csch",
        "sech",
        "sinh",
        "tanh",
        "exp",
        "ln",
        "log",
        "sqrt",
        "cbrt",
    }
)
_NEG_ONE = sympy.S.NegativeOne
_SYMPY_GLOBAL_DICT: dict[str, Any] | None = None


def _get_sympy_global_dict() -> dict[str, Any]:
    global _SYMPY_GLOBAL_DICT
    if _SYMPY_GLOBAL_DICT is None:
        global_dict: dict[str, Any] = {}
        exec("from sympy import *", global_dict)
        for name, obj in vars(builtins).items():
            if isinstance(obj, types.BuiltinFunctionType):
                global_dict[name] = obj
        global_dict["max"] = sympy.Max
        global_dict["min"] = sympy.Min
        _SYMPY_GLOBAL_DICT = global_dict
    return _SYMPY_GLOBAL_DICT


def _eval_ast_add_sub(node: ast.AST, local_dict: dict[str, Any]) -> list[Any]:
    if type(node) is ast.BinOp:
        op_t = type(node.op)
        if op_t is ast.Add:
            return _eval_ast_add_sub(node.left, local_dict) + _eval_ast_add_sub(  # type: ignore[attr-defined]
                node.right, local_dict  # type: ignore[attr-defined]
            )
        if op_t is ast.Sub:
            return _eval_ast_add_sub(node.left, local_dict) + [  # type: ignore[attr-defined]
                sympy.Mul(
                    _NEG_ONE,
                    _eval_ast_node(node.right, local_dict),  # type: ignore[attr-defined]
                    evaluate=False,
                )
            ]
    return [_eval_ast_node(node, local_dict)]


def _eval_ast_mul_div(node: ast.AST, local_dict: dict[str, Any]) -> list[Any]:
    if type(node) is ast.BinOp:
        op_t = type(node.op)
        if op_t is ast.Mult:
            return _eval_ast_mul_div(node.left, local_dict) + _eval_ast_mul_div(  # type: ignore[attr-defined]
                node.right, local_dict  # type: ignore[attr-defined]
            )
        if op_t is ast.Div:
            return _eval_ast_mul_div(node.left, local_dict) + [  # type: ignore[attr-defined]
                sympy.Pow(
                    _eval_ast_node(node.right, local_dict),  # type: ignore[attr-defined]
                    _NEG_ONE,
                    evaluate=False,
                )
            ]
    return [_eval_ast_node(node, local_dict)]


def _eval_ast_node(node: ast.AST, local_dict: dict[str, Any]) -> Any:
    node_type = type(node)
    if node_type is ast.Name:
        val = local_dict.get(node.id)  # type: ignore[attr-defined]
        if val is not None:
            return val
        raise ValueError("fallback")
    if node_type is ast.Constant:
        v = node.value  # type: ignore[attr-defined]
        vt = type(v)
        if vt is int:
            return sympy.Integer(v)
        if vt is float:
            return sympy.Float(v)
        raise ValueError("fallback")
    if node_type is ast.UnaryOp:
        op_t = type(node.op)  # type: ignore[attr-defined]
        if op_t is ast.USub:
            return -_eval_ast_node(node.operand, local_dict)  # type: ignore[attr-defined]
        if op_t is ast.UAdd:
            return +_eval_ast_node(node.operand, local_dict)  # type: ignore[attr-defined]
        raise ValueError("fallback")
    if node_type is ast.BinOp:
        op_t = type(node.op)  # type: ignore[attr-defined]
        if op_t is ast.Add or op_t is ast.Sub:
            return sympy.Add(*_eval_ast_add_sub(node, local_dict), evaluate=False)
        if op_t is ast.Mult or op_t is ast.Div:
            return sympy.Mul(*_eval_ast_mul_div(node, local_dict), evaluate=False)
        if op_t is ast.Pow:
            return sympy.Pow(
                _eval_ast_node(node.left, local_dict),  # type: ignore[attr-defined]
                _eval_ast_node(node.right, local_dict),  # type: ignore[attr-defined]
                evaluate=False,
            )
        raise ValueError("fallback")
    if node_type is ast.Call:
        if type(node.func) is not ast.Name or node.keywords:  # type: ignore[attr-defined]
            raise ValueError("fallback")
        fn_name: str = node.func.id  # type: ignore[attr-defined]
        fn = local_dict.get(fn_name)
        if fn is None:
            raise ValueError("fallback")
        if not callable(fn):
            raise TypeError(f"'{type(fn).__name__}' object is not callable")
        args = [_eval_ast_node(a, local_dict) for a in node.args]  # type: ignore[attr-defined]
        if (
            fn_name in _SYMPY_EVAL_FALSE_FUNCS
            and getattr(fn, "__name__", "") != "<lambda>"
        ):
            try:
                return fn(*args, evaluate=False)
            except TypeError as err:
                if "got an unexpected keyword argument 'evaluate'" not in str(err):
                    raise
        return fn(*args)
    raise ValueError("fallback")


def create_sympy_symbols_map(
    feature_names_in: ArrayLike[str],
) -> dict[str, sympy.Symbol]:
    return {variable: sympy.Symbol(variable) for variable in feature_names_in}


def create_sympy_symbols(
    feature_names_in: ArrayLike[str],
) -> list[sympy.Symbol]:
    return [sympy.Symbol(variable) for variable in feature_names_in]


def pysr2sympy(
    equation: str | float | int,
    *,
    feature_names_in: ArrayLike[str] | None = None,
    extra_sympy_mappings: dict[str, Callable] | None = None,
):
    if feature_names_in is None:
        feature_names_in = []
    local_sympy_mappings = {
        **create_sympy_symbols_map(feature_names_in),
        **sympy_mappings,
        **(extra_sympy_mappings if extra_sympy_mappings is not None else {}),
    }

    if isinstance(equation, str):
        cleaned = equation.replace("\n", "")
        try:
            tree = ast.parse(cleaned, mode="eval")
            return _eval_ast_node(tree.body, local_sympy_mappings)
        except (ValueError, SyntaxError):
            pass
        except TypeError as e:
            raise TypeError(f"Error processing equation '{equation}'") from e

    try:
        if isinstance(equation, str):
            return parse_expr(
                equation,
                local_dict=dict(local_sympy_mappings),
                global_dict=_get_sympy_global_dict(),
                transformations=(*standard_transformations, t_convert_xor),
                evaluate=False,
            )
        return sympify(equation, locals=local_sympy_mappings, evaluate=False)
    except TypeError as e:
        if "got an unexpected keyword argument 'evaluate'" in str(e):
            return sympify(equation, locals=local_sympy_mappings)
        raise TypeError(f"Error processing equation '{equation}'") from e
    except Exception as e:
        raise TypeError(f"Error processing equation '{equation}'") from e


def assert_valid_sympy_symbol(
    var_name: str, extra_sympy_mappings: dict[str, Callable] | None
) -> None:
    if (
        var_name in sympy_mappings
        or var_name in sympy.__dict__.keys()
        or var_name in (extra_sympy_mappings or {})
    ):
        raise ValueError(f"Variable name {var_name} is already a function name.")
    if not var_name.isidentifier() or keyword.iskeyword(var_name):
        raise ValueError(
            f"Variable name {var_name} cannot be parsed by SymPy: names must be "
            "valid Python identifiers and not keywords. Rename it, e.g., "
            "`lambda` -> `lambda_`, `x₁` -> `x_1`, `1x` -> `x1`."
        )
