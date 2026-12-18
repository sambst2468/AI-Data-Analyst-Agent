import sqlglot
from sqlglot import TokenType, exp
from sqlglot.errors import SqlglotError

from app.execution.models import CodeValidationError

_FORBIDDEN_AST_TYPES = (
    exp.Alter,
    exp.Analyze,
    exp.Attach,
    exp.Command,
    exp.Commit,
    exp.Copy,
    exp.Create,
    exp.DDL,
    exp.DML,
    exp.Delete,
    exp.Describe,
    exp.Detach,
    exp.Drop,
    exp.Export,
    exp.Grant,
    exp.Insert,
    exp.Install,
    exp.Into,
    exp.Merge,
    exp.Pragma,
    exp.Revoke,
    exp.Rollback,
    exp.Semicolon,
    exp.Set,
    exp.Show,
    exp.TableFromRows,
    exp.Transaction,
    exp.Update,
    exp.Use,
)

_ALLOWED_OPERATOR_AND_CLAUSE_FUNC_NODES = (
    exp.Connector,
    exp.Case,
    exp.Cast,
    exp.TryCast,
    exp.Exists,
)

_ALLOWED_SQL_FUNCTIONS = frozenset(
    {
        "abs",
        "age",
        "any_value",
        "approx_count_distinct",
        "approx_distinct",
        "arg_max",
        "arg_min",
        "array_agg",
        "avg",
        "ceil",
        "ceiling",
        "char_length",
        "coalesce",
        "concat",
        "concat_ws",
        "contains",
        "count",
        "current_date",
        "current_timestamp",
        "date_add",
        "date_diff",
        "date_part",
        "date_sub",
        "date_trunc",
        "datediff",
        "day",
        "dayofweek",
        "dayofyear",
        "dense_rank",
        "ends_with",
        "epoch",
        "exp",
        "extract",
        "first",
        "first_value",
        "floor",
        "greatest",
        "group_concat",
        "if",
        "ifnull",
        "ilike",
        "isfinite",
        "isinf",
        "isnan",
        "lag",
        "last",
        "last_value",
        "lead",
        "least",
        "left",
        "length",
        "like",
        "list",
        "ln",
        "log",
        "log10",
        "log2",
        "lower",
        "lpad",
        "ltrim",
        "make_date",
        "max",
        "max_by",
        "mean",
        "median",
        "min",
        "min_by",
        "mod",
        "mode",
        "month",
        "now",
        "nth_value",
        "ntile",
        "nullif",
        "percentile_cont",
        "percentile_disc",
        "pow",
        "power",
        "quantile",
        "quantile_cont",
        "quantile_disc",
        "quarter",
        "rank",
        "regexp_matches",
        "regexp_replace",
        "replace",
        "right",
        "round",
        "row_number",
        "rpad",
        "rtrim",
        "sign",
        "split",
        "split_part",
        "sqrt",
        "starts_with",
        "stddev",
        "stddev_pop",
        "stddev_samp",
        "str_position",
        "str_to_date",
        "str_to_time",
        "strftime",
        "string_agg",
        "strpos",
        "strptime",
        "substr",
        "substring",
        "sum",
        "time_to_str",
        "timestamp_trunc",
        "to_date",
        "to_timestamp",
        "trim",
        "trunc",
        "typeof",
        "upper",
        "var_pop",
        "var_samp",
        "variance",
        "week",
        "year",
    }
)


def _check_tokens(sql: str) -> None:
    if "\x00" in sql:
        raise CodeValidationError("SQL contains null bytes.", code="SQL_INVALID_INPUT")

    try:
        tokens = sqlglot.tokenize(sql, read="duckdb")
    except SqlglotError as exc:
        raise CodeValidationError("Unparseable SQL query.", code="SQL_SYNTAX_ERROR") from exc

    if not tokens:
        raise CodeValidationError("SQL query is empty.", code="SQL_EMPTY")

    for index, token in enumerate(tokens):
        if token.token_type == TokenType.SEMICOLON and index != len(tokens) - 1:
            raise CodeValidationError(
                "Only a single SQL statement is allowed.",
                code="SQL_MULTI_STATEMENT",
            )
        if token.token_type != TokenType.STRING and not token.text.isascii():
            raise CodeValidationError(
                "Non-ASCII characters are only allowed inside string literals.",
                code="SQL_NON_ASCII",
            )


def _validate_ast_nodes(root: exp.Expression, allowed_columns: set[str] | None) -> None:
    cte_names: set[str] = set()
    for cte in root.find_all(exp.CTE):
        cte_name = cte.alias_or_name
        if not cte_name.isascii():
            raise CodeValidationError("CTE names must be ASCII.", code="SQL_NON_ASCII")
        cte_names.add(cte_name.lower())

    allowed_tables = {"data"} | cte_names
    table_aliases: set[str] = set()
    for table in root.find_all(exp.Table):
        if table.alias:
            table_aliases.add(table.alias.lower())
    for subquery in root.find_all(exp.Subquery):
        if subquery.alias:
            table_aliases.add(subquery.alias.lower())

    for node in root.walk():
        if isinstance(node, _FORBIDDEN_AST_TYPES):
            raise CodeValidationError(
                f"Disallowed SQL construct: {type(node).__name__}.",
                code="SQL_FORBIDDEN_CONSTRUCT",
            )

        if isinstance(node, (exp.Identifier, exp.Var)) and not node.name.isascii():
            raise CodeValidationError(
                "Identifiers must contain ASCII characters only.",
                code="SQL_NON_ASCII",
            )

        if isinstance(node, exp.Table):
            if node.db or node.catalog:
                raise CodeValidationError(
                    "Schema or catalog qualifiers are not allowed.",
                    code="SQL_FORBIDDEN_TABLE",
                )
            if not isinstance(node.this, exp.Identifier):
                raise CodeValidationError(
                    "Only named table references are allowed.",
                    code="SQL_FORBIDDEN_TABLE",
                )
            table_name = node.name.lower()
            if table_name not in allowed_tables:
                raise CodeValidationError(
                    f"Unknown or disallowed table '{node.name}'. Only 'data' is permitted.",
                    code="SQL_FORBIDDEN_TABLE",
                )

        if isinstance(node, exp.Func) and not isinstance(
            node, _ALLOWED_OPERATOR_AND_CLAUSE_FUNC_NODES
        ):
            if isinstance(node, exp.Anonymous):
                anon_name = node.name.lower()
                if not node.name.isascii() or anon_name not in _ALLOWED_SQL_FUNCTIONS:
                    raise CodeValidationError(
                        f"Disallowed SQL function '{node.name}'.",
                        code="SQL_FORBIDDEN_FUNCTION",
                    )
            else:
                sql_name = node.sql_name().lower()
                if sql_name not in _ALLOWED_SQL_FUNCTIONS:
                    raise CodeValidationError(
                        f"Disallowed SQL function '{node.sql_name()}'.",
                        code="SQL_FORBIDDEN_FUNCTION",
                    )

    if allowed_columns is not None:
        normalized_cols = {col.lower() for col in allowed_columns}
        alias_names = {alias.alias.lower() for alias in root.find_all(exp.Alias) if alias.alias}
        known_qualifiers = allowed_tables | table_aliases
        known_names = normalized_cols | known_qualifiers | alias_names
        for column in root.find_all(exp.Column):
            if column.table and column.table.lower() not in known_qualifiers:
                raise CodeValidationError(
                    f"Unknown table qualifier '{column.table}'.",
                    code="SQL_FORBIDDEN_TABLE",
                )
            if column.name and column.name.lower() not in known_names:
                raise CodeValidationError(
                    f"Unknown column '{column.name}'.",
                    code="SQL_UNKNOWN_COLUMN",
                )


def validate_sql(sql: str, allowed_columns: set[str] | None = None) -> str:
    """Validate SQL against strict DuckDB SELECT allowlist rules and return normalized SQL."""
    stripped = sql.strip()
    if not stripped:
        raise CodeValidationError("SQL query is empty.", code="SQL_EMPTY")

    _check_tokens(stripped)

    try:
        parsed = sqlglot.parse(stripped, read="duckdb")
    except SqlglotError as exc:
        raise CodeValidationError("Unparseable SQL query.", code="SQL_SYNTAX_ERROR") from exc

    statements = [stmt for stmt in parsed if stmt is not None]
    if statements and isinstance(statements[-1], exp.Semicolon):
        statements = statements[:-1]

    if len(statements) != 1 or any(isinstance(stmt, exp.Semicolon) for stmt in statements):
        raise CodeValidationError(
            "Exactly one SQL statement is allowed.",
            code="SQL_MULTI_STATEMENT",
        )

    root = statements[0]
    if not isinstance(root, (exp.Select, exp.SetOperation)):
        raise CodeValidationError(
            "Only SELECT queries are permitted.",
            code="SQL_NOT_SELECT",
        )

    _validate_ast_nodes(root, allowed_columns)
    return root.sql(dialect="duckdb")
