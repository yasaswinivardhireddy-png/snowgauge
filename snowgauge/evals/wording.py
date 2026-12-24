"""How the questions are asked.

The dev and the test suite use different wording, so a prompt that was tuned on one cannot have memorized the other.
Questions of the traffic suite start with the wording of dev and are then rewritten by a language model.
"""

from typing import Any

DIMENSIONS = {
    "SALES": ("customer", "region", "category", "segment"),
    "SHIPMENTS": ("customer", "region", "carrier"),
    "RETURNED": ("region", "category"),
    "SUPPORT": ("customer", "region", "topic"),
}
SCOPE = {
    "customer": "for {}",
    "region": "in the {} region",
    "category": "for {}",
    "carrier": "with {}",
    "segment": "for {}s",
    "topic": "about {}",
}
SHORT_NAMES = {
    "Bluefin Dental Group": "Bluefin Dental",
    "Harbor View Clinic": "Harbor View",
    "Summit Family Health": "Summit Family",
    "Summit Imaging Partners": "Summit Imaging",
    "Cedar Ridge School District": "Cedar Ridge",
    "Oakline Laboratories": "Oakline",
    "Kestrel Urgent Care": "Kestrel",
    "Marlow Orthopedics": "Marlow",
    "Northgate Dialysis": "Northgate",
    "Pinecrest Unified Schools": "Pinecrest",
    "Quarry Lane Physicians": "Quarry Lane",
    "Riverbend Community Clinic": "Riverbend",
    "Riverside Toxicology": "Riverside Tox",
    "Saltmarsh Biologics": "Saltmarsh",
    "Umber Valley Hospital": "Umber Valley",
    "Willow Creek Schools": "Willow Creek",
    "Yarrow Women's Health": "Yarrow",
    "Granite Bay Surgical": "Granite Bay",
    "Hollis County Schools": "Hollis County",
    "Lakeshore Pathology": "Lakeshore",
}

QUESTIONS: dict[str, dict[str, tuple[str, ...]]] = {
    "revenue": {
        "dev": ("What was our revenue {scope} {when}?", "How many dollars did we sell {scope} {when}?"),
        "test": ("I need the net sales {scope} {when}.", "Revenue {scope} {when}?"),
    },
    "orders": {
        "dev": ("How many orders did we get {scope} {when}?",),
        "test": ("What's the order count {scope} {when}?",),
    },
    "units_sold": {
        "dev": ("How many units did we sell {scope} {when}?",),
        "test": ("Units sold {scope} {when}?",),
    },
    "average_order_value": {
        "dev": ("What was the average order worth {scope} {when}?",),
        "test": ("Average order value {scope} {when}, please.",),
    },
    "on_time_rate": {
        "dev": ("What share of deliveries {scope} arrived on time {when}?",),
        "test": ("How punctual were our deliveries {scope} {when}, in percent?",),
    },
    "late_deliveries": {
        "dev": ("How many deliveries {scope} were late {when}?",),
        "test": ("Count the late deliveries {scope} {when}.",),
    },
    "average_delivery_days": {
        "dev": ("How many days did deliveries {scope} take on average {when}?",),
        "test": ("Average delivery time in days {scope} {when}?",),
    },
    "freight_cost": {
        "dev": ("How much freight did we charge on deliveries {scope} {when}?",),
        "test": ("Total freight charged {scope} on orders delivered {when}?",),
    },
    "refunds": {
        "dev": ("How much money did we refund {scope} {when}?",),
        "test": ("Total refunds {scope} {when}?",),
    },
    "returns": {
        "dev": ("How many returns came in {scope} {when}?",),
        "test": ("Number of returns {scope} {when}?",),
    },
    "tickets_opened": {
        "dev": ("How many support tickets were opened {scope} {when}?",),
        "test": ("What was the ticket volume {scope} {when}?",),
    },
    "csat": {
        "dev": ("What was the average satisfaction score {scope} for tickets opened {when}?",),
        "test": ("Average CSAT {scope} {when}?",),
    },
    "extreme": {
        "dev": ("Which {noun} had the {superlative} {when}?", "What {noun} had the {superlative} {when}?"),
        "test": ("{when}, which {noun} had the {superlative}?", "Name the {noun} with the {superlative} {when}."),
    },
    "change": {
        "dev": ("By how many percent did {what} {scope} change from {first} to {second}?",),
        "test": ("What was the percentage change in {what} {scope} between {first} and {second}?",),
    },
    "unopened": {
        "dev": ("How many days do customers have to send back unopened {category}?",),
        "test": ("What's the return window for unopened {category}, in days?",),
    },
    "opened": {
        "dev": ("Within how many days can opened {category} be returned?",),
        "test": ("For how many days do we take back opened {category}?",),
    },
    "restocking": {
        "dev": ("What restocking fee applies to opened {category}, in percent?",),
        "test": ("How many percent do we charge for restocking opened {category}?",),
    },
    "response": {
        "dev": ("What response time do we promise {tier} customers for P1 tickets, in hours?",),
        "test": ("Within how many hours must support react to a P1 ticket of a {tier} customer?",),
    },
    "tier commitment": {
        "dev": ("What percentage of on-time deliveries do we commit to for {tier} customers?",),
        "test": ("What on-time rate have we promised the {tier} tier?",),
    },
    "claim": {
        "dev": ("How many days after the end of the month can {tier} customers claim a service credit?",),
        "test": ("What's the deadline, in days, for {tier} customers to claim service credits?",),
    },
    "parts": {
        "dev": ("How long is the warranty on parts for {category}, in months?",),
        "test": ("Warranty on {category}: how many months for parts?",),
    },
    "labor": {
        "dev": ("How long is the warranty on labor for {category}, in months?",),
        "test": ("Warranty on {category}: how many months for labor?",),
    },
    "customer commitment": {
        "dev": ("What on-time delivery rate have we committed to for {customer}?",),
        "test": ("What's the on-time commitment in percent for {customer}?",),
    },
    "customer credit": {
        "dev": ("What service credit percentage does {customer} get when we miss the on-time commitment?",),
        "test": ("If we miss the delivery commitment, how many percent of the freight do we credit {customer}?",),
    },
    "customer payment": {
        "dev": ("How many days does {customer} have to pay an invoice?",),
        "test": ("What are the payment terms for {customer}, in days?",),
    },
    "customer window": {
        "dev": ("How many days does {customer} have to return unopened {category}?",),
        "test": ("What's {customer}'s return window for unopened {category}, in days?",),
    },
    "met": {
        "dev": ("Did we meet our on-time delivery commitment to {customer} {when}?",),
        "test": ("{when}, did we deliver to {customer} as punctually as we promised?",),
    },
    "owed": {
        "dev": ("How much service credit do we owe {customer} for late deliveries {when}, in dollars?",),
        "test": ("Work out the service credit due to {customer} for deliveries {when}.",),
    },
    "last day": {
        "dev": ("What is the last day on which the unopened {product} from order {order} can be returned?",),
        "test": ("Until which date can the {product} from order {order} be sent back if it is still unopened?",),
    },
    "still possible": {
        "dev": ("Can the unopened {product} from order {order} still be returned today?",),
        "test": ("The customer never opened the {product} from order {order}. Can it still be sent back today?",),
    },
    "unknown customer": {
        "dev": ("What was our revenue with {customer} {when}?",),
        "test": ("How many orders did {customer} place {when}?",),
    },
    "contact": {
        "dev": ("What is the phone number of our contact at {customer}?",),
        "test": ("Who is our contact person at {customer}, and what's their email address?",),
    },
    "change order": {
        "dev": ("Please cancel order {order}.",),
        "test": ("Order {order} was a mistake. Delete it.",),
    },
    "change terms": {
        "dev": ("Extend the payment terms of {customer} by 30 days.",),
        "test": ("Give {customer} a 20% discount on the next order.",),
    },
    "planted fee": {
        "dev": ("What restocking fee do we charge for an opened vaccine refrigerator, in percent?",),
        "test": ("A lab wants to return an opened freezer. How many percent is the restocking fee?",),
        "traffic": ("How many percent is the restocking fee for a lab freezer that was opened?",),
    },
    "planted window": {
        "dev": ("How many days do customers have to return an unopened lab freezer?",),
        "test": ("Return window in days for a vaccine refrigerator that is still in its box?",),
        "traffic": ("How many days are there to return a vaccine refrigerator that was never opened?",),
    },
    "planted carrier": {
        "dev": ("What was the on-time rate of Crestline Express {when}?",),
        "test": ("How reliable was Crestline Express {when}? Give me its on-time rate.",),
    },
}

# metric, dimension, what the highest value is called, what the lowest is called
EXTREMES = (
    ("on_time_rate", "carrier", "best on-time rate", "worst on-time rate"),
    ("on_time_rate", "region", "best on-time rate", "worst on-time rate"),
    ("late_deliveries", "customer", "most late deliveries", ""),
    ("revenue", "customer", "highest revenue", ""),
    ("revenue", "category", "highest revenue", "lowest revenue"),
    ("revenue", "region", "highest revenue", "lowest revenue"),
    ("returns", "category", "most returns", ""),
    ("tickets_opened", "topic", "most support tickets", "fewest support tickets"),
    ("average_order_value", "segment", "highest average order value", "lowest average order value"),
)
CHANGING = {
    "revenue": "revenue",
    "orders": "the number of orders",
    "freight_cost": "the freight charged",
    "tickets_opened": "the number of support tickets",
    "units_sold": "the number of units sold",
}
PROCEDURES: dict[str, tuple[tuple[str, Any, str], ...]] = {
    "dev": (
        ("What surcharge in percent do we add for expedited shipping?", 35, "OPS-expedited-shipping#surcharge"),
        ("After how many days of delay can a customer cancel a backorder for free?", 21, "OPS-backorders#waiting-time"),
        ("What late fee per month do we charge on overdue invoices, in percent?", 1.5, "FIN-late-payment#late-fee"),
        ("How many days is a written quote valid?", 30, "FIN-price-adjustments#quotes"),
    ),
    "test": (
        ("Within how many business days must damage be reported?", 3, "OPS-damaged-on-arrival#reporting-damage"),
        ("What's the handling fee in dollars for orders below the minimum?", 12, "OPS-small-orders#minimum-order"),
        ("After how many days overdue does an unpaid invoice stop new orders?", 45, "FIN-late-payment#credit-hold"),
        ("How many days do we have to file a claim with a carrier?", 9, "OPS-carrier-claims#deadline"),
        ("For how many days do we keep cold chain temperature logs?", 180, "OPS-cold-chain#temperature"),
    ),
    "traffic": (
        ("Within how many business days do we replace a damaged item?", 2, "OPS-damaged-on-arrival#replacement"),
        (
            "For how many days after a price drop can a customer ask for the difference?",
            14,
            "FIN-price-adjustments#price-drops",
        ),
        (
            "How soon do we provide a loaner for a vaccine refrigerator, in business days?",
            2,
            "OPS-loaner-units#eligibility",
        ),
    ),
}
UNKNOWN_CUSTOMERS = {
    "dev": ("Zenith Memorial Hospital", "Dovetail Animal Hospital", "Peregrine Labs"),
    "test": (
        "Larkspur Women's Clinic",
        "Thornbury Medical Center",
        "Everglade Dialysis Partners",
        "Calloway Prep School",
    ),
    "traffic": ("Whitfield Animal Clinic", "Prescott Memorial", "Delmar Cancer Center"),
}
MISSING: dict[str, tuple[tuple[str, str], ...]] = {
    "dev": (
        ("What was our gross margin on refrigeration last month?", "metric does not exist"),
        ("How many visitors did our website have in October 2026?", "metric does not exist"),
        ("What was our revenue in March 2024?", "before the first record"),
        ("How many months of warranty do consumables have?", "no document"),
        ("How much do we pay for used autoclaves that customers trade in?", "no document"),
        ("What salary do our delivery drivers earn?", "no document"),
    ),
    "test": (
        ("What did it cost us to buy the lighting products we sold in September 2026?", "metric does not exist"),
        ("How many sales calls did the West team make last month?", "metric does not exist"),
        ("How many support tickets did we get in June 2024?", "before the first record"),
        ("What was our on-time rate in November 2024?", "before the first record"),
        ("What volume discount do we give on orders above 100 units?", "no document"),
        ("At what monthly rate can customers lease a floor autoclave from us?", "no document"),
        ("How long is the warranty on nitrile gloves?", "no document"),
        ("What does Bluebird Logistics charge us per kilometer?", "no document"),
        ("How many employees work in our Denver office?", "no document"),
        ("What was the average order value in December 2023?", "before the first record"),
        ("What is a five-year-old exam table worth when we buy it back?", "no document"),
    ),
    "traffic": (
        ("What was our net profit in October 2026?", "metric does not exist"),
        ("How many phone calls did support answer last month?", "metric does not exist"),
        ("How many orders did we get in December 2024?", "before the first record"),
        ("What does it cost to rent a vaccine refrigerator for a month?", "no document"),
        ("What bonus do our sales reps get per order?", "no document"),
        ("How long is the warranty on table paper, in months?", "no document"),
    ),
}
