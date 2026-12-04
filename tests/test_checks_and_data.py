from datetime import date
from decimal import Decimal

import pandas as pd

from cipher import checks, data


# ------------------------------------------------------------ invented ids
def test_invented_ids_detected():
    seen = ["[('CUS-000060', 49725.58), ('CUS-001522', 35119.27)]"]
    answer = "CUS-000060 and CUS-001522 lead; CUS-999999 also spent a lot."
    assert checks.invented_ids(answer, seen) == ["CUS-999999"]


def test_ids_from_the_users_own_question_are_not_invented():
    assert checks.invented_ids("ORD-000123 looks fine", ["Tell me about ORD-000123"]) == []


def test_no_ids_no_warning():
    assert checks.invented_ids("Revenue was $1.05M", []) == []


# ------------------------------------------------------------ charts
def test_chart_bar_and_line():
    bar = checks.chart_from_result(["category", "revenue"], [("A", 10), ("B", 20)])
    assert bar["type"] == "bar" and bar["labels"] == ["A", "B"]
    line = checks.chart_from_result(["month", "revenue"], [("2025-01", 1), ("2025-02", 2)])
    assert line["type"] == "line"


def test_chart_needs_2_to_30_rows_and_a_numeric_column():
    assert checks.chart_from_result(["a", "b"], [("x", 1)]) is None
    assert checks.chart_from_result(["a", "b"], [(str(i), i) for i in range(31)]) is None
    assert checks.chart_from_result(["a", "b"], [("x", "p"), ("y", "q")]) is None
    assert checks.chart_from_result(["a"], [("x",), ("y",)]) is None


def test_chart_drops_columns_on_a_different_scale():
    rows = [("a", 100_000, 12), ("b", 80_000, 9)]
    chart = checks.chart_from_result(["name", "revenue", "orders"], rows)
    assert [d["label"] for d in chart["datasets"]] == ["revenue"]


def test_chart_handles_decimal_and_dates():
    chart = checks.chart_from_result(["day", "v"], [(date(2025, 1, 1), Decimal("1.5")), (date(2025, 1, 2), None)])
    assert chart["labels"] == ["2025-01-01", "2025-01-02"] and chart["datasets"][0]["data"] == [1.5, 0.0]


# ------------------------------------------------------------ synthetic data
def test_generator_is_deterministic():
    a, b = data.build_frames(7), data.build_frames(7)
    for name in a:
        pd.testing.assert_frame_equal(a[name], b[name])


def test_the_order_total_trap_is_real(con):
    line_sum, naive = con.execute(
        "SELECT SUM(line_total), SUM(order_total) FROM sales WHERE status = 'Completed'").fetchone()
    assert naive > line_sum * 1.5          # summing the repeated column badly over-counts


def test_order_total_is_consistent_per_order(con):
    bad = con.execute("SELECT COUNT(*) FROM (SELECT order_id FROM sales GROUP BY 1 "
                      "HAVING ABS(MAX(order_total) - SUM(line_total)) > 0.01)").fetchone()[0]
    assert bad == 0


def test_dirty_values_exist_on_purpose(con):
    spellings = {r[0] for r in con.execute("SELECT DISTINCT reason FROM returns").fetchall()}
    assert {"Wrong size", "Wrong Size"} <= spellings
    assert con.execute("SELECT COUNT(*) FROM returns WHERE country = 'Unknown'").fetchone()[0] > 0


def test_every_return_points_at_a_completed_sale(con):
    orphans = con.execute("SELECT COUNT(*) FROM returns r LEFT JOIN sales s "
                          "ON s.order_id = r.order_id AND s.product_id = r.product_id "
                          "WHERE s.order_id IS NULL OR s.status <> 'Completed'").fetchone()[0]
    assert orphans == 0


def test_no_real_looking_pii(con):
    assert con.execute("SELECT COUNT(*) FROM customers WHERE email NOT LIKE '%@example.com'").fetchone()[0] == 0
