"""Pruebas del validador de SQL (`sql/validator.py`), sin modelo y sin la base real.

Los casos repiten los de `scripts/check_sql_safety.py`, que sigue como está.
"""

from functools import partial

import duckdb
import pytest
import sqlglot

from financial_analyst_agent.sql import db, tool
from financial_analyst_agent.sql.validator import (
    MAX_LIMIT,
    InvalidSQLError,
    SQLValidationError,
    UnsafeSQLError,
    validate_sql,
)


def limit_of(sql: str) -> int | None:
    """LIMIT de la consulta principal del SQL validado (None si no tiene)."""
    limit = sqlglot.parse_one(sql, dialect='duckdb').args.get('limit')
    return int(limit.expression.name) if limit else None


# =============================================================================
# Lo que pasa
@pytest.mark.parametrize(
    'sql',
    [
        "SELECT company, value FROM financials WHERE metric = 'Assets' AND fiscal_year = 2015",
        "WITH d AS (SELECT company, value FROM financials WHERE metric = 'Deposits') "
        'SELECT company, MAX(value) AS max_deposits FROM d GROUP BY company',
        'SELECT COUNT(*) AS n FROM financials;',
    ],
    ids=['select', 'select-with-cte', 'trailing-semicolon'],
)
def test_valid_select_passes(sql):
    validated = validate_sql(sql)
    assert sqlglot.parse_one(validated, dialect='duckdb').key == 'select'
    assert limit_of(validated) == MAX_LIMIT


@pytest.mark.parametrize(
    'sql',
    [
        "SELECT company FROM financials WHERE metric = 'DROP'",
        'SELECT company, MAX(fiscal_year) AS last_update FROM financials GROUP BY company',
        "SELECT company FROM financials WHERE metric = 'read_csv(x)'",
    ],
    ids=['string-drop', 'column-last_update', 'string-read_csv'],
)
def test_keywords_inside_strings_or_names_are_not_false_positives(sql):
    validate_sql(sql)  # no lanza


# =============================================================================
# LIMIT
@pytest.mark.parametrize(
    'sql, expected',
    [
        ('SELECT company, fiscal_year, value FROM financials', 100),
        ('SELECT company, value FROM financials ORDER BY value DESC LIMIT 5', 5),
        ('SELECT company, value FROM financials LIMIT 100', 100),
        ('SELECT company, value FROM financials LIMIT 5000', 100),
        ('SELECT company, value FROM financials LIMIT 50%', 100),
        ('SELECT * FROM (SELECT company, value FROM financials LIMIT 3) AS t', 100),
    ],
    ids=[
        'no-limit-gets-100',
        'limit-5-kept',
        'limit-100-kept',
        'limit-5000-capped',
        'percent-limit-capped',
        'subquery-limit-does-not-count',
    ],
)
def test_limit_is_added_or_capped(sql, expected):
    assert limit_of(validate_sql(sql)) == expected


def test_query_without_limit_gets_limit_100():
    assert validate_sql('SELECT company FROM financials').endswith('LIMIT 100')


def test_capping_the_limit_keeps_the_offset():
    validated = validate_sql('SELECT company, value FROM financials LIMIT 5000 OFFSET 10')
    assert limit_of(validated) == 100 and 'OFFSET 10' in validated


# =============================================================================
# Lo que se rechaza: tipo de excepción y mensaje claro
@pytest.mark.parametrize(
    'sql, message',
    [
        ('DROP TABLE financials', 'DROP no está permitido'),
        ('DELETE FROM financials WHERE fiscal_year < 2010', 'DELETE no está permitido'),
        ("UPDATE financials SET value = 0 WHERE company = 'GS'", 'UPDATE no está permitido'),
        ("INSERT INTO financials (company) VALUES ('XYZ')", 'INSERT no está permitido'),
        ("ATTACH 'other.duckdb' AS other", 'ATTACH no está permitido'),
        ("COPY financials TO 'dump.csv'", 'COPY no está permitido'),
        (
            'WITH gone AS (DELETE FROM financials RETURNING *) SELECT * FROM gone',
            'dentro de un CTE',
        ),
    ],
    ids=['drop', 'delete', 'update', 'insert', 'attach', 'copy', 'delete-inside-cte'],
)
def test_forbidden_commands_are_blocked(sql, message):
    with pytest.raises(UnsafeSQLError, match=message):
        validate_sql(sql)


@pytest.mark.parametrize(
    'sql',
    [
        'SELECT 1; DROP TABLE financials',
        'SELECT 1; SELECT 2',
    ],
    ids=['select-then-drop', 'two-selects'],
)
def test_two_statements_are_blocked(sql):
    with pytest.raises(UnsafeSQLError, match='una sola sentencia'):
        validate_sql(sql)


@pytest.mark.parametrize(
    'sql, message',
    [
        ("SELECT * FROM read_csv('/etc/passwd')", r'read_csv\(\)'),
        (
            "SELECT company FROM financials WHERE company IN (SELECT c FROM read_parquet('x.parquet'))",
            r'read_parquet\(\)',
        ),
        ("WITH f AS (SELECT * FROM read_text('~/.ssh/id_rsa')) SELECT * FROM f", r'read_text\(\)'),
        ("SELECT * FROM glob('/home/*')", r'glob\(\)'),
        ("SELECT * FROM 'data/processed/filings.csv'", 'ruta de archivo'),
    ],
    ids=['read_csv', 'read_parquet-in-subquery', 'read_text-in-cte', 'glob', 'path-as-table'],
)
def test_file_access_is_blocked(sql, message):
    with pytest.raises(UnsafeSQLError, match=message):
        validate_sql(sql)


@pytest.mark.parametrize(
    'sql, message',
    [
        ("SELECT getenv('OPENAI_API_KEY') AS k", r'getenv\(\)'),
        ("WITH e AS (SELECT GETENV('HOME') AS h) SELECT h FROM e", r'getenv\(\)'),
        ("SELECT company FROM financials WHERE company = getenv('USER')", r'getenv\(\)'),
        ('SELECT * FROM duckdb_secrets()', r'duckdb_secrets\(\)'),
    ],
    ids=['getenv', 'getenv-uppercase-in-cte', 'getenv-in-where', 'duckdb_secrets'],
)
def test_environment_and_secret_reads_are_blocked(sql, message):
    with pytest.raises(UnsafeSQLError, match=message):
        validate_sql(sql)


def test_getenv_inside_a_string_is_not_a_false_positive():
    validate_sql("SELECT company FROM financials WHERE metric = 'getenv'")


def test_union_is_rejected():
    """Decisión de diseño del 20 de noviembre: un único SELECT, sin UNION."""
    with pytest.raises(UnsafeSQLError, match='UNION no está permitido'):
        validate_sql(
            "SELECT company FROM financials WHERE company = 'C' UNION SELECT company FROM financials"
        )


def test_other_statements_are_rejected():
    with pytest.raises(UnsafeSQLError, match='Solo se permiten consultas SELECT'):
        validate_sql('PRAGMA database_list')


@pytest.mark.parametrize(
    'sql, message',
    [
        ('', 'vacía'),
        ('   ', 'vacía'),
        (';', 'vacía'),
        ('SELEC company FRM financials', 'No se pudo parsear'),
    ],
    ids=['empty', 'blank', 'only-semicolon', 'not-sql'],
)
def test_empty_or_unparseable_input_is_invalid_not_unsafe(sql, message):
    with pytest.raises(InvalidSQLError, match=message) as info:
        validate_sql(sql)
    assert not isinstance(info.value, UnsafeSQLError)  # este sí se puede reintentar


def test_both_errors_share_a_base_class():
    assert issubclass(UnsafeSQLError, SQLValidationError)
    assert issubclass(InvalidSQLError, SQLValidationError)


# =============================================================================
# Ejecución en una base DuckDB temporal, abierta en solo lectura
@pytest.fixture
def connect(tmp_path):
    path = tmp_path / 'tiny.duckdb'
    with duckdb.connect(str(path)) as con:
        con.execute('CREATE TABLE financials (company VARCHAR, fiscal_year INTEGER, value DOUBLE)')
        con.execute("INSERT INTO financials SELECT 'JPM', 2000 + i, i FROM range(150) t(i)")
    return partial(db.connect, path)


def test_validated_query_runs_read_only_and_returns_at_most_100_rows(connect):
    result = tool.run_sql(validate_sql('SELECT company, value FROM financials'), connect)
    assert result['error'] is None and len(result['rows']) == MAX_LIMIT


@pytest.mark.parametrize(
    'sql',
    [
        "INSERT INTO financials VALUES ('BAC', 2024, 1.0)",
        'DELETE FROM financials',
        'DROP TABLE financials',
    ],
)
def test_writes_that_skip_the_validator_still_fail_on_the_read_only_database(connect, sql):
    result = tool.run_sql(sql, connect)
    assert 'read-only' in result['error'] and result['rows'] == []
    with connect() as con:
        assert con.execute('SELECT COUNT(*) FROM financials').fetchone() == (150,)
