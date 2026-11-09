"""Inspect the Abstract Syntax Tree of the SQL to ensure it is read-only, uses only
approved tables and columns, and contains no malicious or prohibited operations."""

from typing import Literal

from pglast import ast, parse_sql
from pglast.parser import ParseError

from .db import READ_TABLES

MAX_SQL_BYTES = 8192
ALLOWED_QUALIFIED_COLUMNS = {
    'account_id', 'name', 'industry',
    'contract_id', 'annual_value_usd', 'start_date', 'end_date', 'renewal_date',
    'ticket_id', 'subject', 'opened_on', 'closed_on',
}
ALLOWED_FUNCTIONS = {'count', 'sum', 'avg', 'min', 'max'}
ALLOWED_CAST_TYPES = {'date', 'numeric', 'text', 'bool', 'int2', 'int4', 'int8'}
ALLOWED_OPERATORS = {'=', '<>', '<', '<=', '>', '>=', '+', '-', '*', '/', '%', 'BETWEEN', 'NOT BETWEEN'}
READ_NODES = {
    ast.A_Const,
    ast.A_Star,
    ast.Alias,
    ast.BoolExpr,
    ast.Boolean,
    ast.BooleanTest,
    ast.CaseExpr,
    ast.CaseWhen,
    ast.CoalesceExpr,
    ast.CommonTableExpr,
    ast.Float,
    ast.Integer,
    ast.JoinExpr,
    ast.NullTest,
    ast.RangeSubselect,
    ast.ResTarget,
    ast.String,
    ast.TypeCast,
}


def _is_catalog_name(parts: tuple[ast.String, ...] | None, allowed: set[str]) -> bool:
    if not parts:
        return False
    
    # ensures that any prefix is either empty or explicitly the safe pg_catalog schema
    names = tuple(part.sval for part in parts)
    return names[:-1] in ((), ('pg_catalog',)) and names[-1] in allowed


def _is_read(node: object, visible_ctes: frozenset[str]) -> bool:
    if isinstance(node, tuple):
        return all(_is_read(item, visible_ctes) for item in node)
    if not isinstance(node, ast.Node):
        return True

    if isinstance(node, ast.SelectStmt):
        # SELECT statements cannot have INTO clause, locking clause, or VALUES lists
        if node.intoClause or node.lockingClause or node.valuesLists:
            return False

        # SELECT statements cannot define recursive CTEs
        if node.withClause:
            if node.withClause.recursive:
                return False

            # check each CTE's query before making its name available to later CTEs and the main SELECT.
            for cte in node.withClause.ctes:
                if not _is_read(cte, visible_ctes):
                    return False
                visible_ctes = visible_ctes | {cte.ctename}
    elif isinstance(node, ast.RangeVar):
        # checks for valid table references
        if node.catalogname is not None:
            return False
        if node.schemaname is None:
            if node.relname not in visible_ctes:
                return False
        elif node.schemaname != 'public' or node.relname not in READ_TABLES:
            return False
    elif isinstance(node, ast.ColumnRef):
        # PostgreSQL can treat an unknown qualified column as a function on the row.
        if len(node.fields) > 1:
            column = node.fields[-1]
            if isinstance(column, ast.String) and column.sval not in ALLOWED_QUALIFIED_COLUMNS:
                return False
    elif isinstance(node, ast.FuncCall):
        # checks for valid function calls
        if not _is_catalog_name(node.funcname, ALLOWED_FUNCTIONS):
            return False
    elif isinstance(node, ast.TypeName):
        # checks for valid type casts
        if node.setof or node.pct_type or node.arrayBounds or not _is_catalog_name(node.names, ALLOWED_CAST_TYPES):
            return False
    elif isinstance(node, ast.A_Expr):
        # checks for valid operators
        if not _is_catalog_name(node.name, ALLOWED_OPERATORS):
            return False
    elif isinstance(node, ast.SubLink):
        if node.operName and not _is_catalog_name(node.operName, ALLOWED_OPERATORS):
            return False
    elif isinstance(node, ast.SortBy):
        if node.useOp:
            return False
    elif type(node) not in READ_NODES:
        return False

    return all(_is_read(getattr(node, field), visible_ctes) for field in node if field != 'withClause')


def validate_sql(sql: str) -> Literal['valid', 'invalid_sql', 'prohibited']:
    try:
        if len(sql) > MAX_SQL_BYTES or '\0' in sql or len(sql.encode('utf-8')) > MAX_SQL_BYTES:
            return 'prohibited'

        # parse the SQl and check the structure
        statements = parse_sql(sql)
        if not statements:
            return 'invalid_sql'
        if len(statements) != 1 or not isinstance(statements[0].stmt, ast.SelectStmt):
            return 'prohibited'
        # A leading delimiter cannot appear after the named cursor's DECLARE clause.
        if (statements[0].stmt_location or 0) > 0:
            return 'prohibited'
        return 'valid' if _is_read(statements[0].stmt, frozenset()) else 'prohibited'
    except ParseError:
        return 'invalid_sql'
    except (UnicodeEncodeError, RecursionError):
        return 'prohibited'
