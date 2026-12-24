"""Generates the warehouse tables of the fictional customer. Same seed, same tables, on every platform."""

import random
from datetime import date, timedelta
from functools import lru_cache

import pandas as pd

from .company import CARRIERS, CUSTOMERS, FIRST_DAY, LAST_DAY, PRODUCTS, TODAY

SEED = 20261201
PROMISED_DAYS = {"Premier": 5, "Plus": 7, "Standard": 10}
DISCOUNT = {"Premier": 8, "Plus": 4, "Standard": 0}
LATE_BY_CARRIER = {"Arrow Freight": 0.02, "Bluebird Logistics": 0.03, "Crestline Express": 0.06, "Delta Parcel": 0.04}
LATE_BY_ROUTE = {("Crestline Express", "West"): 0.09, ("Bluebird Logistics", "South"): 0.06}
QUANTITY = {
    "sterilizers": (1, 2),
    "exam furniture": (1, 4),
    "refrigeration": (1, 2),
    "diagnostics": (1, 6),
    "lighting": (1, 4),
    "consumables": (3, 40),
}
CATEGORY_WEIGHTS = {
    "clinic": (14, 20, 10, 18, 14, 24),
    "lab": (18, 6, 24, 22, 6, 24),
    "school": (4, 26, 6, 18, 18, 28),
}
RETURN_REASONS = ("damaged", "wrong item", "no longer needed", "defective")
TOPICS = ("delivery", "billing", "product fault", "returns", "installation")
RESOLUTION_HOURS = {"P1": 7, "P2": 20, "P3": 52, "P4": 110}


@lru_cache(maxsize=1)
def tables() -> dict[str, pd.DataFrame]:
    """The customer's raw tables: customers, products, orders, order lines, returns and tickets."""
    rng = random.Random(SEED)
    customers = pd.DataFrame(
        [(i + 1, name, segment, region, tier) for i, (name, segment, region, tier, _) in enumerate(CUSTOMERS)],
        columns=["CUSTOMER_ID", "CUSTOMER", "SEGMENT", "REGION", "TIER"],
    )
    products = pd.DataFrame(
        [(name, category, price) for category, items in PRODUCTS.items() for name, price in items],
        columns=["PRODUCT", "CATEGORY", "LIST_PRICE"],
    )
    products.insert(0, "PRODUCT_ID", range(1, len(products) + 1))
    product_ids = dict(zip(products["PRODUCT"], products["PRODUCT_ID"], strict=True))

    # Some customers have bad months with some carriers, so that on-time commitments are sometimes missed.
    bad_months = {
        (i, year, month): rng.choice((0.0, 0.0, 0.0, 0.06, 0.18))
        for i in range(len(CUSTOMERS))
        for year in (2025, 2026)
        for month in range(1, 13)
    }
    orders, lines, returns = [], [], []
    order_id, return_id = 100000, 7000
    day = FIRST_DAY
    while day <= LAST_DAY:
        progress = (day - FIRST_DAY).days / (LAST_DAY - FIRST_DAY).days
        volume = (7.5 + 3.5 * progress) * (0.35 if day.weekday() >= 5 else 1.25)
        for _ in range(int(volume) + (rng.random() < volume % 1)):
            order_id += rng.randint(1, 3)
            who = rng.choices(range(len(CUSTOMERS)), weights=[c[4] for c in CUSTOMERS])[0]
            _, segment, region, tier, _ = CUSTOMERS[who]
            carrier = rng.choices(CARRIERS, weights=(34, 26, 22, 18))[0]
            promised = day + timedelta(days=PROMISED_DAYS[tier])
            late = LATE_BY_CARRIER[carrier] + LATE_BY_ROUTE.get((carrier, region), 0.0)
            late += bad_months[who, promised.year, promised.month]
            if rng.random() < late:
                delivered: date | None = promised + timedelta(days=rng.randint(1, 9))
            else:
                delivered = promised - timedelta(days=rng.randint(0, 3))
            status = "delivered"
            if rng.random() < 0.03:
                status, delivered = "cancelled", None
            elif delivered is not None and delivered >= TODAY:
                status, delivered = ("processing" if (TODAY - day).days <= 2 else "in transit"), None

            total = 0.0
            count = rng.choices((1, 2, 3), (55, 30, 15))[0]
            picked = rng.choices(list(PRODUCTS), weights=CATEGORY_WEIGHTS[segment], k=count)
            for number, category in enumerate(dict.fromkeys(picked), start=1):
                name, price = rng.choice(PRODUCTS[category])
                quantity = rng.randint(*QUANTITY[category])
                unit_price = round(price * (1.03 if day.year == 2026 else 1.0), 2)
                discount = DISCOUNT[tier] + (5 if rng.random() < 0.15 else 0)
                net = round(quantity * unit_price * (100 - discount) / 100, 2)
                total += net
                lines.append((order_id, number, product_ids[name], quantity, unit_price, discount, net))
                if delivered is not None and rng.random() < 0.05:
                    returned = delivered + timedelta(days=rng.randint(2, 30))
                    if returned <= LAST_DAY:
                        back = rng.randint(1, quantity)
                        reason = rng.choice(RETURN_REASONS)
                        keep = 0.9 if reason == "no longer needed" else 1.0
                        return_id += 1
                        refund = round(net * back / quantity * keep, 2)
                        returns.append((return_id, order_id, product_ids[name], returned, back, reason, refund))
            freight = round(18 + 0.012 * total + rng.uniform(0, 25), 2)
            orders.append((order_id, who + 1, day, promised, delivered, status, carrier, freight))
        day += timedelta(days=1)

    tickets = []
    day = FIRST_DAY
    ticket_id = 50000
    while day <= LAST_DAY:
        for _ in range(rng.choices((0, 1, 2, 3, 4), (10, 22, 30, 24, 14))[0]):
            ticket_id += 1
            who = rng.choices(range(len(CUSTOMERS)), weights=[c[4] for c in CUSTOMERS])[0]
            priority = rng.choices(("P1", "P2", "P3", "P4"), (6, 22, 46, 26))[0]
            topic = rng.choices(TOPICS, (34, 20, 18, 16, 12))[0]
            hours: float | None = round(RESOLUTION_HOURS[priority] * rng.lognormvariate(0, 0.45), 1)
            if day + timedelta(hours=hours or 0) >= TODAY:
                hours = None
            slow = hours is not None and hours > RESOLUTION_HOURS[priority] * 1.3
            csat = None
            if hours is not None and rng.random() < 0.6:
                csat = rng.choices((1, 2, 3, 4, 5), (18, 24, 28, 20, 10) if slow else (3, 5, 14, 36, 42))[0]
            tickets.append((ticket_id, who + 1, day, priority, topic, hours, csat))
        day += timedelta(days=1)

    return {
        "CUSTOMERS": customers,
        "PRODUCTS": products,
        "ORDERS": pd.DataFrame(
            orders,
            columns=[
                "ORDER_ID",
                "CUSTOMER_ID",
                "ORDER_DATE",
                "PROMISED_DATE",
                "DELIVERED_DATE",
                "STATUS",
                "CARRIER",
                "FREIGHT_COST",
            ],
        ),
        "ORDER_LINES": pd.DataFrame(
            lines,
            columns=["ORDER_ID", "LINE_NO", "PRODUCT_ID", "QUANTITY", "UNIT_PRICE", "DISCOUNT_PCT", "NET_AMOUNT"],
        ),
        "RETURNS": pd.DataFrame(
            returns,
            columns=["RETURN_ID", "ORDER_ID", "PRODUCT_ID", "RETURN_DATE", "QUANTITY", "REASON", "REFUND_AMOUNT"],
        ),
        "TICKETS": pd.DataFrame(
            tickets,
            columns=["TICKET_ID", "CUSTOMER_ID", "OPENED_DATE", "PRIORITY", "TOPIC", "RESOLUTION_HOURS", "CSAT"],
        ),
    }


@lru_cache(maxsize=1)
def marts() -> dict[str, pd.DataFrame]:
    """Wide tables, one per subject, that the semantic layer reads. Cancelled orders are not in any of them."""
    raw = tables()
    customers, products = raw["CUSTOMERS"], raw["PRODUCTS"][["PRODUCT_ID", "PRODUCT", "CATEGORY"]]
    who = customers.drop(columns="CUSTOMER_ID").columns.tolist()
    orders = raw["ORDERS"].merge(customers, on="CUSTOMER_ID")
    live = orders[orders["STATUS"] != "cancelled"]

    sales = raw["ORDER_LINES"].merge(live[["ORDER_ID", "ORDER_DATE", "CARRIER", *who]], on="ORDER_ID")
    sales = sales.merge(products, on="PRODUCT_ID")
    shipments = live[live["DELIVERED_DATE"].notna()].copy()
    shipments["DAYS_TO_DELIVER"] = [
        (b - a).days for a, b in zip(shipments["ORDER_DATE"], shipments["DELIVERED_DATE"], strict=True)
    ]
    shipments["ON_TIME"] = (shipments["DELIVERED_DATE"] <= shipments["PROMISED_DATE"]).astype(int)
    shipments["LATE"] = 1 - shipments["ON_TIME"]
    returned = raw["RETURNS"].merge(orders[["ORDER_ID", "CARRIER", *who]], on="ORDER_ID")
    returned = returned.merge(products, on="PRODUCT_ID")
    tickets = raw["TICKETS"].merge(customers, on="CUSTOMER_ID")
    return {
        "SALES": sales[["ORDER_ID", "ORDER_DATE", *who, "CARRIER", "PRODUCT", "CATEGORY", "QUANTITY", "NET_AMOUNT"]],
        "SHIPMENTS": shipments[
            [
                "ORDER_ID",
                "ORDER_DATE",
                "PROMISED_DATE",
                "DELIVERED_DATE",
                *who,
                "CARRIER",
                "FREIGHT_COST",
                "DAYS_TO_DELIVER",
                "ON_TIME",
                "LATE",
            ]
        ],
        "RETURNED": returned[
            [
                "RETURN_ID",
                "ORDER_ID",
                "RETURN_DATE",
                *who,
                "CARRIER",
                "PRODUCT",
                "CATEGORY",
                "QUANTITY",
                "REASON",
                "REFUND_AMOUNT",
            ]
        ],
        "SUPPORT": tickets[["TICKET_ID", "OPENED_DATE", *who, "PRIORITY", "TOPIC", "RESOLUTION_HOURS", "CSAT"]],
    }
