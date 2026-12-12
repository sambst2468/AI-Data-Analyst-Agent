import ast

from app.execution.models import CodeValidationError

_ALLOWED_NODE_TYPES: tuple[type[ast.AST], ...] = (
    ast.Module,
    ast.Assign,
    ast.Expr,
    ast.Name,
    ast.Load,
    ast.Store,
    ast.Constant,
    ast.List,
    ast.Tuple,
    ast.Dict,
    ast.Set,
    ast.Subscript,
    ast.Slice,
    ast.Attribute,
    ast.Call,
    ast.keyword,
    ast.BinOp,
    ast.UnaryOp,
    ast.BoolOp,
    ast.Compare,
    ast.IfExp,
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.FloorDiv,
    ast.Mod,
    ast.Pow,
    ast.UAdd,
    ast.USub,
    ast.Invert,
    ast.Not,
    ast.And,
    ast.Or,
    ast.BitAnd,
    ast.BitOr,
    ast.BitXor,
    ast.Eq,
    ast.NotEq,
    ast.Lt,
    ast.LtE,
    ast.Gt,
    ast.GtE,
    ast.Is,
    ast.IsNot,
    ast.In,
    ast.NotIn,
)

_ALLOWED_BUILTINS = frozenset(
    {
        "abs",
        "all",
        "any",
        "bool",
        "dict",
        "enumerate",
        "float",
        "int",
        "len",
        "list",
        "max",
        "min",
        "range",
        "round",
        "set",
        "sorted",
        "str",
        "sum",
        "tuple",
        "zip",
    }
)

_FORBIDDEN_NAMES = frozenset(
    {
        "__import__",
        "breakpoint",
        "compile",
        "delattr",
        "dir",
        "eval",
        "exec",
        "getattr",
        "globals",
        "input",
        "locals",
        "memoryview",
        "object",
        "open",
        "print",
        "setattr",
        "type",
        "vars",
    }
)

_FORBIDDEN_METHODS = frozenset({"eval", "memory_usage", "pipe", "query"})

_ALLOWED_AGG_NAMES = frozenset(
    {
        "count",
        "first",
        "last",
        "max",
        "mean",
        "median",
        "min",
        "nunique",
        "prod",
        "size",
        "std",
        "sum",
        "var",
    }
)

_AGG_ONLY_METHODS = frozenset({"agg", "aggregate", "apply", "map", "transform"})

_ALLOWED_PD_ATTRS = frozenset(
    {
        "DataFrame",
        "Grouper",
        "Index",
        "MultiIndex",
        "NamedAgg",
        "Series",
        "concat",
        "crosstab",
        "cut",
        "date_range",
        "isna",
        "isnull",
        "merge",
        "notna",
        "notnull",
        "pivot_table",
        "qcut",
        "to_datetime",
        "to_numeric",
        "to_timedelta",
    }
)

_ALLOWED_NP_ATTRS = frozenset(
    {
        "abs",
        "arange",
        "argsort",
        "array",
        "ceil",
        "clip",
        "corrcoef",
        "exp",
        "floor",
        "inf",
        "isfinite",
        "isnan",
        "linspace",
        "log",
        "log2",
        "log10",
        "max",
        "mean",
        "median",
        "min",
        "nan",
        "percentile",
        "quantile",
        "round",
        "select",
        "sign",
        "sort",
        "sqrt",
        "std",
        "sum",
        "unique",
        "var",
        "where",
    }
)

_ALLOWED_DATA_ATTRS = frozenset(
    {
        "T",
        "abs",
        "agg",
        "aggregate",
        "any",
        "all",
        "apply",
        "assign",
        "astype",
        "at",
        "between",
        "clip",
        "columns",
        "contains",
        "copy",
        "count",
        "cummax",
        "cummin",
        "cumsum",
        "date",
        "day",
        "dayofweek",
        "dayofyear",
        "describe",
        "diff",
        "drop",
        "drop_duplicates",
        "dropna",
        "dt",
        "dtypes",
        "duplicated",
        "empty",
        "endswith",
        "expanding",
        "explode",
        "fillna",
        "first",
        "groupby",
        "head",
        "iat",
        "idxmax",
        "idxmin",
        "iloc",
        "index",
        "isin",
        "isna",
        "isnull",
        "items",
        "join",
        "keys",
        "last",
        "len",
        "loc",
        "lower",
        "map",
        "max",
        "mean",
        "median",
        "melt",
        "merge",
        "min",
        "month",
        "nlargest",
        "notna",
        "notnull",
        "nsmallest",
        "nunique",
        "pct_change",
        "pivot",
        "pivot_table",
        "prod",
        "quantile",
        "quarter",
        "rank",
        "rename",
        "replace",
        "reset_index",
        "rolling",
        "round",
        "shape",
        "shift",
        "size",
        "sort_index",
        "sort_values",
        "split",
        "startswith",
        "std",
        "str",
        "strip",
        "sum",
        "tail",
        "to_frame",
        "to_list",
        "to_numpy",
        "to_period",
        "tolist",
        "transform",
        "unique",
        "upper",
        "value_counts",
        "values",
        "var",
        "week",
        "year",
    }
)

_PROTECTED_NAMES = frozenset({"df", "pd", "np", "True", "False", "None"})


def _validate_identifier(name: str, kind: str) -> None:
    if not name.isascii():
        raise CodeValidationError(
            f"Non-ASCII {kind} '{name}' is not allowed.",
            code="PANDAS_NON_ASCII",
        )
    if name.startswith("_") or "__" in name:
        raise CodeValidationError(
            f"Private or dunder {kind} '{name}' is not allowed.",
            code="PANDAS_FORBIDDEN_NAME",
        )
    if name in _FORBIDDEN_NAMES:
        raise CodeValidationError(
            f"Forbidden {kind} '{name}'.",
            code="PANDAS_FORBIDDEN_NAME",
        )


def _extract_agg_strings(node: ast.AST, allow_named_agg_tuple: bool) -> None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        if node.value not in _ALLOWED_AGG_NAMES:
            raise CodeValidationError(
                f"Aggregation '{node.value}' is not in the safe allowlist.",
                code="PANDAS_FORBIDDEN_AGG",
            )
        return

    if isinstance(node, (ast.List, ast.Tuple)):
        if allow_named_agg_tuple and isinstance(node, ast.Tuple) and len(node.elts) == 2:
            col_elt, func_elt = node.elts
            if (
                isinstance(col_elt, ast.Constant)
                and isinstance(col_elt.value, str)
                and isinstance(func_elt, ast.Constant)
                and isinstance(func_elt.value, str)
            ):
                if func_elt.value not in _ALLOWED_AGG_NAMES:
                    raise CodeValidationError(
                        f"Aggregation '{func_elt.value}' is not in the safe allowlist.",
                        code="PANDAS_FORBIDDEN_AGG",
                    )
                return
        for elt in node.elts:
            _extract_agg_strings(elt, allow_named_agg_tuple=False)
        return

    if isinstance(node, ast.Dict):
        for key, val in zip(node.keys, node.values, strict=True):
            if not (isinstance(key, ast.Constant) and isinstance(key.value, str)):
                raise CodeValidationError(
                    "Aggregation dictionary keys must be string column names.",
                    code="PANDAS_FORBIDDEN_AGG",
                )
            _extract_agg_strings(val, allow_named_agg_tuple=False)
        return

    raise CodeValidationError(
        "Arguments to apply/agg/transform/map must use safe aggregation names only.",
        code="PANDAS_FORBIDDEN_AGG",
    )


def _validate_agg_call(call: ast.Call, method_name: str) -> None:
    if not call.args and not call.keywords:
        raise CodeValidationError(
            f"Method '{method_name}' requires safe aggregation arguments.",
            code="PANDAS_FORBIDDEN_AGG",
        )
    allow_named_tuple = method_name in {"agg", "aggregate"}
    for arg in call.args:
        _extract_agg_strings(arg, allow_named_agg_tuple=False)
    for kw in call.keywords:
        if not allow_named_tuple:
            raise CodeValidationError(
                f"Keyword arguments are not allowed on '{method_name}'.",
                code="PANDAS_FORBIDDEN_AGG",
            )
        _extract_agg_strings(kw.value, allow_named_agg_tuple=True)


def validate_pandas(code: str, allowed_columns: set[str] | None = None) -> str:
    """Validate Pandas Python snippet via strict AST allowlist."""
    if "\x00" in code:
        raise CodeValidationError("Code contains null bytes.", code="PANDAS_INVALID_INPUT")

    stripped = code.strip()
    if not stripped:
        raise CodeValidationError("Pandas code is empty.", code="PANDAS_EMPTY")

    try:
        tree = ast.parse(stripped, mode="exec")
    except SyntaxError as exc:
        raise CodeValidationError(
            f"Invalid Python syntax: {exc.msg}.",
            code="PANDAS_SYNTAX_ERROR",
        ) from exc

    if not tree.body:
        raise CodeValidationError("Pandas code is empty.", code="PANDAS_EMPTY")

    assigned_vars: set[str] = set()
    allowed_col_attrs = allowed_columns or set()

    for node in ast.walk(tree):
        if not isinstance(node, _ALLOWED_NODE_TYPES):
            raise CodeValidationError(
                f"Disallowed Python syntax: {type(node).__name__}.",
                code="PANDAS_FORBIDDEN_SYNTAX",
            )

        if isinstance(node, ast.Attribute):
            _validate_identifier(node.attr, "attribute")
            if node.attr.startswith("read_"):
                raise CodeValidationError(
                    f"Disallowed read method '{node.attr}'.",
                    code="PANDAS_FORBIDDEN_METHOD",
                )
            if node.attr in _FORBIDDEN_METHODS:
                raise CodeValidationError(
                    f"Disallowed method '{node.attr}'.",
                    code="PANDAS_FORBIDDEN_METHOD",
                )
            if isinstance(node.value, ast.Name) and node.value.id == "pd":
                if node.attr not in _ALLOWED_PD_ATTRS:
                    raise CodeValidationError(
                        f"Disallowed pandas attribute 'pd.{node.attr}'.",
                        code="PANDAS_FORBIDDEN_METHOD",
                    )
            elif isinstance(node.value, ast.Name) and node.value.id == "np":
                if node.attr not in _ALLOWED_NP_ATTRS:
                    raise CodeValidationError(
                        f"Disallowed numpy attribute 'np.{node.attr}'.",
                        code="PANDAS_FORBIDDEN_METHOD",
                    )
            elif isinstance(node.value, ast.Name) and node.value.id == "df":
                if node.attr not in (_ALLOWED_DATA_ATTRS | allowed_col_attrs):
                    raise CodeValidationError(
                        f"Disallowed attribute '{node.attr}'.",
                        code="PANDAS_FORBIDDEN_METHOD",
                    )
            else:
                if node.attr not in _ALLOWED_DATA_ATTRS:
                    raise CodeValidationError(
                        f"Disallowed attribute '{node.attr}'.",
                        code="PANDAS_FORBIDDEN_METHOD",
                    )

        if isinstance(node, ast.Call):
            if any(isinstance(arg, ast.Starred) for arg in node.args):
                raise CodeValidationError(
                    "Starred argument unpacking is not allowed.",
                    code="PANDAS_FORBIDDEN_SYNTAX",
                )
            if any(kw.arg is None for kw in node.keywords):
                raise CodeValidationError(
                    "Keyword argument unpacking is not allowed.",
                    code="PANDAS_FORBIDDEN_SYNTAX",
                )
            if isinstance(node.func, ast.Name):
                _validate_identifier(node.func.id, "call")
                if node.func.id not in _ALLOWED_BUILTINS:
                    raise CodeValidationError(
                        f"Disallowed function call '{node.func.id}'.",
                        code="PANDAS_FORBIDDEN_CALL",
                    )
            elif isinstance(node.func, ast.Attribute):
                if node.func.attr in _AGG_ONLY_METHODS:
                    _validate_agg_call(node, node.func.attr)
            else:
                raise CodeValidationError(
                    "Only direct function or method calls are allowed.",
                    code="PANDAS_FORBIDDEN_CALL",
                )

    for stmt in tree.body:
        if isinstance(stmt, ast.Assign):
            for target in stmt.targets:
                if not isinstance(target, ast.Name):
                    raise CodeValidationError(
                        "Only simple variable assignments are allowed.",
                        code="PANDAS_FORBIDDEN_SYNTAX",
                    )
                _validate_identifier(target.id, "variable")
                if target.id in _PROTECTED_NAMES or target.id in _ALLOWED_BUILTINS:
                    raise CodeValidationError(
                        f"Cannot reassign protected name '{target.id}'.",
                        code="PANDAS_FORBIDDEN_NAME",
                    )
                assigned_vars.add(target.id)

    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            _validate_identifier(node.id, "identifier")
            if isinstance(node.ctx, ast.Load) and (
                node.id not in (_PROTECTED_NAMES | _ALLOWED_BUILTINS | assigned_vars)
            ):
                raise CodeValidationError(
                    f"Unknown or disallowed name '{node.id}'.",
                    code="PANDAS_FORBIDDEN_NAME",
                )

    if "result" not in assigned_vars:
        raise CodeValidationError(
            "Pandas code must assign output to 'result'.",
            code="PANDAS_MISSING_RESULT",
        )

    return stripped
