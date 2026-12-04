"""Synthetic e-commerce dataset generator.

Everything here is fabricated: names, e-mails (``example.com``), orders, returns.
The generator is seeded, so the same seed always produces the same database.

The schema deliberately keeps a few traps that make text-to-SQL hard, so the agent's
guard rails have something real to protect against:

* ``sales`` is a *denormalised order-line* table. ``order_total`` is repeated on every
  line of an order, so ``SUM(order_total)`` over-counts. Revenue is ``SUM(line_total)``.
* ``sales.status`` contains cancelled orders that must be excluded from revenue.
* ``returns`` has dirty values: two spellings of one reason and a placeholder country.
"""

from __future__ import annotations

import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

SEED = 42
START, END = "2023-01-01", "2026-11-30"
N_CUSTOMERS = 3_000
N_ORDERS = 24_000

# category -> [(product name, base price in USD)]
CATALOG: dict[str, list[tuple[str, float]]] = {
    "Electronics": [("Wireless Earbuds", 59.0), ("Smart Watch", 149.0), ("Portable Charger", 29.0),
                    ("Bluetooth Speaker", 79.0), ("4K Action Camera", 189.0), ("Mechanical Keyboard", 99.0)],
    "Apparel": [("Merino Sweater", 85.0), ("Rain Jacket", 120.0), ("Slim Jeans", 70.0),
                ("Cotton T-Shirt", 24.0), ("Wool Socks (3 pack)", 22.0), ("Running Shorts", 35.0)],
    "Footwear": [("Trail Runners", 130.0), ("Leather Boots", 175.0), ("Canvas Sneakers", 60.0),
                 ("Winter Boots", 160.0), ("Slip-on Loafers", 90.0)],
    "Home & Kitchen": [("Pour-over Coffee Set", 48.0), ("Cast Iron Skillet", 55.0), ("Linen Duvet Cover", 110.0),
                       ("Ceramic Dinner Set", 95.0), ("Electric Kettle", 45.0), ("Knife Block", 130.0)],
    "Beauty": [("Vitamin C Serum", 32.0), ("Hydrating Cream", 28.0), ("Sunscreen SPF50", 19.0),
               ("Argan Hair Oil", 24.0), ("Lip Balm Trio", 12.0)],
    "Sports & Outdoors": [("Yoga Mat", 38.0), ("Camping Tent (2p)", 210.0), ("Hydration Pack", 65.0),
                          ("Adjustable Dumbbells", 240.0), ("Trekking Poles", 70.0), ("Insulated Bottle", 30.0)],
    "Books & Stationery": [("Hardcover Notebook", 18.0), ("Fountain Pen", 42.0), ("Sci-Fi Bestseller", 16.0),
                           ("Desk Planner", 21.0), ("Sketchbook Set", 27.0)],
    "Toys & Games": [("Building Blocks 1000pc", 49.0), ("Strategy Board Game", 44.0), ("Plush Fox", 21.0),
                     ("Puzzle 2000pc", 26.0), ("RC Car", 68.0)],
}

# share of sold lines that come back, by category
RETURN_RATE = {"Apparel": 0.14, "Footwear": 0.11, "Electronics": 0.07, "Beauty": 0.04,
               "Home & Kitchen": 0.04, "Sports & Outdoors": 0.05, "Books & Stationery": 0.02,
               "Toys & Games": 0.03}

REASONS = {
    "Apparel": (["Wrong size", "Not as described", "Changed mind", "Damaged"], [0.55, 0.15, 0.2, 0.1]),
    "Footwear": (["Wrong size", "Not as described", "Changed mind", "Damaged"], [0.5, 0.15, 0.2, 0.15]),
    "Electronics": (["Defective", "Not as described", "Changed mind", "Late delivery"], [0.45, 0.2, 0.2, 0.15]),
}
DEFAULT_REASONS = (["Damaged", "Changed mind", "Not as described", "Late delivery"], [0.3, 0.3, 0.2, 0.2])

GEO = {  # country -> (weight, cities)
    "United States": (0.34, ["New York", "Austin", "Seattle", "Chicago", "Denver"]),
    "Canada": (0.18, ["Toronto", "Vancouver", "Ottawa", "Montreal", "Calgary"]),
    "United Kingdom": (0.12, ["London", "Manchester", "Bristol", "Leeds"]),
    "Germany": (0.10, ["Berlin", "Munich", "Hamburg", "Cologne"]),
    "France": (0.08, ["Paris", "Lyon", "Marseille"]),
    "Netherlands": (0.06, ["Amsterdam", "Rotterdam", "Utrecht"]),
    "Australia": (0.07, ["Sydney", "Melbourne", "Brisbane"]),
    "Türkiye": (0.05, ["Istanbul", "Ankara", "Izmir"]),
}

FIRST = ["Ava", "Liam", "Noah", "Emma", "Mia", "Lucas", "Zoe", "Ethan", "Nora", "Leo", "Maya", "Omar",
         "Elif", "Jonas", "Chloe", "Ravi", "Sofia", "Mateo", "Hana", "Felix", "Aisha", "Theo", "Lena", "Kai"]
LAST = ["Smith", "Tremblay", "Müller", "Dubois", "Yilmaz", "Brown", "Nguyen", "Patel", "Jansen", "Roy",
        "Walker", "Schmidt", "Kaya", "Martin", "Taylor", "Singh", "Bouchard", "Evans", "Keller", "Moreau"]

SEGMENTS = ["Casual", "Loyal", "VIP"]


def build_frames(seed: int = SEED) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)

    # ---- customers --------------------------------------------------------
    countries = list(GEO)
    c_weights = np.array([GEO[c][0] for c in countries])
    c_country = rng.choice(countries, N_CUSTOMERS, p=c_weights / c_weights.sum())
    c_city = [rng.choice(GEO[c][1]) for c in c_country]
    first = rng.choice(FIRST, N_CUSTOMERS)
    last = rng.choice(LAST, N_CUSTOMERS)
    segment = rng.choice(SEGMENTS, N_CUSTOMERS, p=[0.7, 0.22, 0.08])
    customers = pd.DataFrame({
        "customer_id": [f"CUS-{i:06d}" for i in range(1, N_CUSTOMERS + 1)],
        "full_name": [f"{a} {b}" for a, b in zip(first, last)],
        "email": [f"{a.lower()}.{b.lower().replace('ü', 'u')}{i}@example.com"
                  for i, (a, b) in enumerate(zip(first, last), 1)],
        "segment": segment, "country": c_country, "city": c_city,
    })

    # ---- orders -----------------------------------------------------------
    days = pd.date_range(START, END, freq="D")
    t = np.linspace(0, 1, len(days))
    growth = 0.55 + 0.9 * t                                   # business grows ~2.6x
    season = np.select([days.month == 11, days.month == 12, days.month.isin([6, 7])], [1.55, 1.7, 1.1], 1.0)
    weekend = np.where(days.day_of_week >= 5, 1.12, 1.0)
    day_w = growth * season * weekend
    order_day = rng.choice(len(days), N_ORDERS, p=day_w / day_w.sum())
    order_date = days[order_day]

    activity = rng.lognormal(0.0, 0.9, N_CUSTOMERS)            # a few heavy buyers
    activity *= np.where(segment == "VIP", 4, np.where(segment == "Loyal", 2, 1))
    cust_idx = rng.choice(N_CUSTOMERS, N_ORDERS, p=activity / activity.sum())
    ch_p = np.stack([0.55 - 0.15 * t[order_day], 0.30 + 0.12 * t[order_day], 0.15 + 0.03 * t[order_day]], axis=1)
    ch_p /= ch_p.sum(axis=1, keepdims=True)
    channel = np.array(["Web", "Mobile App", "Marketplace"])[(rng.random(N_ORDERS)[:, None] > ch_p.cumsum(axis=1)).sum(axis=1)]
    status = rng.choice(["Completed", "Cancelled"], N_ORDERS, p=[0.94, 0.06])

    # ---- order lines ------------------------------------------------------
    products = [(cat, name, price) for cat, items in CATALOG.items() for name, price in items]
    pop = rng.dirichlet(np.ones(len(products)) * 2.0)
    n_lines = rng.choice([1, 2, 3, 4], N_ORDERS, p=[0.55, 0.28, 0.12, 0.05])
    rows = []
    for o in range(N_ORDERS):
        picks = rng.choice(len(products), n_lines[o], replace=False, p=pop)
        years = (order_date[o].year - 2023) + order_date[o].day_of_year / 365
        for ln, p in enumerate(picks, 1):
            cat, name, base = products[p]
            qty = int(rng.choice([1, 2, 3], p=[0.8, 0.15, 0.05]))
            price = round(base * (1 + 0.03 * years) * rng.uniform(0.97, 1.03), 2)
            rows.append((f"ORD-{o + 1:06d}", ln, cust_idx[o], f"PRD-{p + 1:03d}", name, cat, qty, price,
                         round(qty * price, 2), order_date[o].date(), channel[o], status[o]))
    sales = pd.DataFrame(rows, columns=[
        "order_id", "line_no", "_c", "product_id", "product_name", "category", "quantity", "unit_price",
        "line_total", "order_date", "channel", "status"])
    cust = customers.iloc[sales.pop("_c").to_numpy()].reset_index(drop=True)
    sales["customer_id"] = cust["customer_id"]
    sales["segment"] = cust["segment"]
    sales["country"] = cust["country"]
    sales["city"] = cust["city"]
    # the trap: order total repeated on every line of the order
    sales["order_total"] = sales.groupby("order_id")["line_total"].transform("sum").round(2)
    sales = sales[["order_id", "line_no", "customer_id", "segment", "country", "city", "product_id",
                   "product_name", "category", "quantity", "unit_price", "line_total", "order_total",
                   "order_date", "channel", "status"]]
    sales["order_date"] = pd.to_datetime(sales["order_date"])

    # ---- returns ----------------------------------------------------------
    done = sales[sales["status"] == "Completed"].reset_index(drop=True)
    hit = rng.random(len(done)) < done["category"].map(RETURN_RATE).to_numpy()
    ret = done[hit].reset_index(drop=True)
    reasons = []
    for cat in ret["category"]:
        names, p = REASONS.get(cat, DEFAULT_REASONS)
        reasons.append(rng.choice(names, p=p))
    reasons = np.array(reasons, dtype=object)
    messy = (reasons == "Wrong size") & (rng.random(len(reasons)) < 0.25)
    reasons[messy] = "Wrong Size"                              # dirty spelling
    country = ret["country"].to_numpy(dtype=object)
    country[rng.random(len(ret)) < 0.03] = "Unknown"           # placeholder value
    partial = rng.random(len(ret)) < 0.2
    returns = pd.DataFrame({
        "return_id": [f"RET-{i:06d}" for i in range(1, len(ret) + 1)],
        "order_id": ret["order_id"], "product_id": ret["product_id"], "category": ret["category"],
        "country": country, "reason": reasons,
        "refund_amount": (ret["line_total"] * np.where(partial, 0.8, 1.0)).round(2),
        "return_date": ret["order_date"] + pd.to_timedelta(rng.integers(3, 31, len(ret)), unit="D"),
    })
    return {"customers": customers, "sales": sales, "returns": returns}


def build_database(path: str | Path, seed: int = SEED) -> dict[str, int]:
    """(Re)create the DuckDB file. Returns row counts per table."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.unlink(missing_ok=True)
    frames = build_frames(seed)
    con = duckdb.connect(str(path))
    try:
        for name, df in frames.items():
            con.register("_df", df)
            con.execute(f"CREATE TABLE {name} AS SELECT * FROM _df")
            con.unregister("_df")
        con.execute("CHECKPOINT")
        return {n: len(df) for n, df in frames.items()}
    finally:
        con.close()


if __name__ == "__main__":
    target = sys.argv[1] if len(sys.argv) > 1 else "data/cipher.duckdb"
    counts = build_database(target)
    print(f"Wrote {target}: " + ", ".join(f"{n}={c:,}" for n, c in counts.items()))
