import pytest

from cipher.agent import POLICIES

SALES, RETURNS = POLICIES["query_sales"], POLICIES["query_returns"]


def ok(sql, policy=SALES):
    from cipher import guard
    return guard.check(sql, policy)


@pytest.mark.parametrize("sql", [
    "SELECT COUNT(*) FROM sales",
    "SELECT * FROM sales s JOIN customers c USING (customer_id) LIMIT 5",
    "WITH m AS (SELECT category, SUM(line_total) t FROM sales GROUP BY 1) SELECT * FROM m ORDER BY t DESC",
    "SELECT * FROM generate_series(1, 10)",
    "SELECT 1 /* returns */ AS x FROM sales  -- DROP TABLE sales",           # names in comments are ignored
    "SELECT 'DELETE FROM sales' AS note, COUNT(*) FROM sales",              # ...and in string literals
    "SELECT * FROM (SELECT * FROM sales) WHERE status = 'Completed'",
])
def test_allowed(sql):
    assert ok(sql).ok, ok(sql).reason


@pytest.mark.parametrize("sql", [
    "DELETE FROM sales",
    "DROP TABLE sales",
    "UPDATE sales SET line_total = 0",
    "INSERT INTO sales SELECT * FROM sales",
    "CREATE TABLE x AS SELECT 1",
    "COPY sales TO '/tmp/x.csv'",
    "ATTACH '/tmp/other.db' AS o",
    "PRAGMA database_list",
    "INSTALL httpfs",
    "SET enable_external_access = true",
    "SELECT 1; DROP TABLE sales",                                            # stacked statements
    "SELECT * FROM",                                                         # not valid SQL
    "",
])
def test_rejected_statements(sql):
    assert not ok(sql).ok


@pytest.mark.parametrize("sql", [
    "SELECT * FROM read_csv('/etc/passwd')",
    "SELECT * FROM read_parquet('x.parquet')",
    "SELECT * FROM glob('/*')",
    "SELECT * FROM sales, read_json('x.json')",
    "SELECT * FROM duckdb_tables()",
    "SELECT * FROM information_schema.tables",
])
def test_external_and_catalog_access_rejected(sql):
    assert not ok(sql).ok


def test_table_allow_list_is_per_tool():
    assert not ok("SELECT * FROM returns").ok
    assert "query_returns" in ok("SELECT * FROM returns").reason          # tells the model where to go
    assert ok("SELECT * FROM returns", RETURNS).ok
    assert not ok("SELECT * FROM customers", RETURNS).ok


def test_forbidden_table_hidden_in_subquery_or_cte():
    assert not ok("SELECT * FROM sales WHERE order_id IN (SELECT order_id FROM returns)").ok
    assert not ok("WITH r AS (SELECT * FROM returns) SELECT * FROM r").ok


def test_returns_and_sales_cannot_be_unioned():
    union = ("SELECT order_id FROM sales UNION ALL SELECT order_id FROM returns")
    assert not ok(union, RETURNS).ok
    assert "JOIN" in ok(union, RETURNS).reason
    # a JOIN is the sanctioned way to relate them
    assert ok("SELECT COUNT(DISTINCT r.order_id) FROM returns r JOIN sales s USING (order_id)", RETURNS).ok
    # unions of one table with itself are fine
    assert ok("SELECT category FROM sales UNION SELECT category FROM sales", RETURNS).ok
