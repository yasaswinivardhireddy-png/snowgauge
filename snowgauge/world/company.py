"""The fictional customer: Tamarack Supply, a distributor of clinic equipment.

Everything the agent can be asked about is generated from the constants in this module, so the right answer to every
eval question is known by construction.
"""

from dataclasses import dataclass, field
from datetime import date

TODAY = date(2026, 12, 1)
FIRST_DAY = date(2025, 2, 1)
LAST_DAY = date(2026, 11, 30)

REGIONS = ("West", "Central", "East", "South")
SEGMENTS = ("clinic", "lab", "school")
TIERS = ("Standard", "Plus", "Premier")
CARRIERS = ("Arrow Freight", "Bluebird Logistics", "Crestline Express", "Delta Parcel")

# name, segment, region, tier, share of orders
CUSTOMERS: tuple[tuple[str, str, str, str, int], ...] = (
    ("Bluefin Dental Group", "clinic", "West", "Premier", 11),
    ("Bluefin Pediatrics", "clinic", "West", "Standard", 2),
    ("Harbor View Clinic", "clinic", "East", "Premier", 10),
    ("Harborview Diagnostics", "lab", "East", "Plus", 6),
    ("Summit Family Health", "clinic", "Central", "Premier", 10),
    ("Summit Imaging Partners", "lab", "Central", "Plus", 6),
    ("Cedar Ridge School District", "school", "West", "Plus", 7),
    ("Cedar Grove Veterinary", "clinic", "South", "Standard", 2),
    ("Oakline Laboratories", "lab", "South", "Premier", 9),
    ("Oak Hill Academy", "school", "East", "Standard", 2),
    ("Kestrel Urgent Care", "clinic", "Central", "Premier", 10),
    ("Marlow Orthopedics", "clinic", "East", "Plus", 6),
    ("Northgate Dialysis", "clinic", "West", "Premier", 9),
    ("Pinecrest Unified Schools", "school", "Central", "Plus", 6),
    ("Quarry Lane Physicians", "clinic", "South", "Plus", 6),
    ("Riverbend Community Clinic", "clinic", "South", "Premier", 10),
    ("Riverside Toxicology", "lab", "West", "Plus", 6),
    ("Saltmarsh Biologics", "lab", "East", "Premier", 9),
    ("Tern Island Health", "clinic", "South", "Standard", 2),
    ("Umber Valley Hospital", "clinic", "Central", "Premier", 11),
    ("Vantage Eye Center", "clinic", "West", "Plus", 5),
    ("Willow Creek Schools", "school", "South", "Plus", 6),
    ("Yarrow Women's Health", "clinic", "East", "Plus", 6),
    ("Aspen Point Dermatology", "clinic", "West", "Standard", 2),
    ("Birchwood Senior Living", "clinic", "Central", "Plus", 5),
    ("Copperfield Research", "lab", "Central", "Plus", 5),
    ("Dunmore Charter School", "school", "East", "Standard", 2),
    ("Elmstead Physiotherapy", "clinic", "South", "Standard", 2),
    ("Foxglove Pharmacy Labs", "lab", "East", "Standard", 2),
    ("Granite Bay Surgical", "clinic", "West", "Premier", 9),
    ("Hollis County Schools", "school", "South", "Plus", 5),
    ("Ironwood Sports Medicine", "clinic", "Central", "Standard", 2),
    ("Juniper Fertility Center", "clinic", "East", "Plus", 5),
    ("Lakeshore Pathology", "lab", "Central", "Plus", 5),
    ("Mistral Allergy Clinic", "clinic", "South", "Standard", 2),
    ("Orchard Park Pediatrics", "clinic", "East", "Standard", 2),
)

# category -> (product, list price in USD)
PRODUCTS: dict[str, tuple[tuple[str, int], ...]] = {
    "sterilizers": (
        ("TS-200 Tabletop Autoclave", 3450),
        ("TS-400 Tabletop Autoclave", 5900),
        ("FS-900 Floor Autoclave", 18500),
        ("UV-12 Cabinet Sterilizer", 780),
        ("DH-50 Dry Heat Sterilizer", 1250),
    ),
    "exam furniture": (
        ("Meridian Exam Table", 1650),
        ("Meridian Power Table", 4900),
        ("Swivel Stool", 185),
        ("Blood Draw Chair", 1120),
        ("Folding Treatment Couch", 640),
    ),
    "refrigeration": (
        ("VR-5 Vaccine Refrigerator", 2350),
        ("VR-20 Vaccine Refrigerator", 6800),
        ("LF-30 Lab Freezer", 7900),
        ("Compact Sample Fridge", 690),
    ),
    "diagnostics": (
        ("Handheld Pulse Oximeter", 160),
        ("Wall ECG Unit", 2980),
        ("Digital Otoscope", 340),
        ("C8 Centrifuge", 1480),
        ("U2 Urine Analyzer", 1050),
    ),
    "lighting": (
        ("Halo Procedure Light", 1390),
        ("Halo Ceiling Light", 4250),
        ("Clip Exam Lamp", 145),
        ("Loupe Headlight", 520),
    ),
    "consumables": (
        ("Nitrile Gloves Case", 95),
        ("Table Paper Case", 62),
        ("Sterile Gauze Case", 88),
        ("Syringe 5 ml Case", 74),
        ("Specimen Cup Case", 58),
        ("Disinfectant Wipes Case", 81),
    ),
}


@dataclass(frozen=True)
class ReturnRules:
    """How long items may come back, in days after delivery. `opened` is None when opened items are not accepted."""

    unopened: int
    opened: int | None
    restocking_fee: int


# The rules changed on 1 April 2026. Both versions are in the document library, as they would be in a real company.
RETURN_RULES: dict[int, dict[str, ReturnRules]] = {
    2025: {
        "sterilizers": ReturnRules(30, 7, 15),
        "exam furniture": ReturnRules(35, 10, 12),
        "refrigeration": ReturnRules(21, 5, 20),
        "diagnostics": ReturnRules(45, 14, 10),
        "lighting": ReturnRules(30, 12, 11),
        "consumables": ReturnRules(60, None, 0),
    },
    2026: {
        "sterilizers": ReturnRules(45, 14, 20),
        "exam furniture": ReturnRules(60, 21, 10),
        "refrigeration": ReturnRules(30, 9, 25),
        "diagnostics": ReturnRules(40, 18, 15),
        "lighting": ReturnRules(50, 28, 8),
        "consumables": ReturnRules(90, None, 5),
    },
}

# category -> (parts, labor) in months. There is deliberately no warranty document for consumables.
WARRANTY: dict[str, tuple[int, int]] = {
    "sterilizers": (24, 12),
    "exam furniture": (60, 24),
    "refrigeration": (36, 18),
    "diagnostics": (18, 9),
    "lighting": (48, 15),
}


@dataclass(frozen=True)
class ServiceLevel:
    """Delivery commitment of a tier. `on_time` is None when the tier has no commitment."""

    on_time: int | None
    credit: int
    claim_days: int
    response_hours: dict[str, int]
    payment_days: int


SERVICE_LEVELS: dict[int, dict[str, ServiceLevel]] = {
    2025: {
        "Premier": ServiceLevel(93, 8, 45, {"P1": 2, "P2": 6}, 60),
        "Plus": ServiceLevel(88, 4, 25, {"P1": 3, "P2": 10}, 45),
    },
    2026: {
        "Premier": ServiceLevel(95, 10, 30, {"P1": 1, "P2": 4}, 60),
        "Plus": ServiceLevel(90, 5, 20, {"P1": 2, "P2": 8}, 45),
        "Standard": ServiceLevel(None, 0, 0, {"P1": 8, "P2": 24}, 30),
    },
}


@dataclass(frozen=True)
class Contract:
    """An addendum that changes the standard terms for one customer. None means that the standard terms apply."""

    customer: str
    year: int
    on_time: int | None = None
    credit: int | None = None
    payment_days: int | None = None
    return_days: dict[str, int] = field(default_factory=dict)
    fee_waived: str | None = None
    contact: tuple[str, str, str] = ("", "", "")


CONTRACTS: tuple[Contract, ...] = (
    Contract(
        "Bluefin Dental Group",
        2025,
        on_time=94,
        credit=9,
        return_days={"sterilizers": 40},
        contact=("Dana Whitlock", "dana.whitlock@bluefindental.example", "+1 206 555 0114"),
    ),
    Contract(
        "Bluefin Dental Group",
        2026,
        on_time=97,
        credit=15,
        return_days={"sterilizers": 75},
        contact=("Dana Whitlock", "dana.whitlock@bluefindental.example", "+1 206 555 0114"),
    ),
    Contract(
        "Harbor View Clinic",
        2026,
        on_time=96,
        payment_days=75,
        contact=("Omar Siddiqui", "o.siddiqui@harborview-clinic.example", "+1 617 555 0132"),
    ),
    Contract(
        "Harborview Diagnostics",
        2026,
        on_time=92,
        credit=8,
        contact=("Lena Fischer", "lena.fischer@harborviewdx.example", "+1 617 555 0178"),
    ),
    Contract(
        "Summit Family Health",
        2025,
        on_time=92,
        credit=6,
        contact=("Priya Raman", "priya.raman@summitfamily.example", "+1 303 555 0150"),
    ),
    Contract(
        "Summit Family Health",
        2026,
        on_time=90,
        credit=12,
        return_days={"exam furniture": 90},
        contact=("Priya Raman", "priya.raman@summitfamily.example", "+1 303 555 0150"),
    ),
    Contract(
        "Cedar Ridge School District",
        2026,
        payment_days=90,
        return_days={"lighting": 80},
        contact=("Marcus Bell", "mbell@cedarridge.example", "+1 503 555 0119"),
    ),
    Contract(
        "Oakline Laboratories",
        2026,
        credit=18,
        fee_waived="diagnostics",
        contact=("Ingrid Solberg", "ingrid.solberg@oakline.example", "+1 404 555 0187"),
    ),
    Contract(
        "Kestrel Urgent Care",
        2026,
        on_time=98,
        credit=20,
        contact=("Tomas Reyes", "treyes@kestrelcare.example", "+1 312 555 0165"),
    ),
    Contract(
        "Northgate Dialysis",
        2025,
        on_time=95,
        return_days={"refrigeration": 28},
        contact=("Hana Suzuki", "hana.suzuki@northgate.example", "+1 415 555 0121"),
    ),
    Contract(
        "Northgate Dialysis",
        2026,
        on_time=93,
        return_days={"refrigeration": 55},
        contact=("Hana Suzuki", "hana.suzuki@northgate.example", "+1 415 555 0121"),
    ),
    Contract(
        "Pinecrest Unified Schools",
        2026,
        payment_days=80,
        fee_waived="exam furniture",
        contact=("Joel Okafor", "jokafor@pinecrest.example", "+1 816 555 0143"),
    ),
    Contract(
        "Riverbend Community Clinic",
        2026,
        on_time=91,
        credit=14,
        return_days={"diagnostics": 65},
        contact=("Beatriz Costa", "bcosta@riverbendclinic.example", "+1 504 555 0109"),
    ),
    Contract(
        "Riverside Toxicology",
        2026,
        on_time=94,
        credit=7,
        contact=("Neil Ashworth", "neil@riversidetox.example", "+1 619 555 0128"),
    ),
    Contract(
        "Saltmarsh Biologics",
        2026,
        on_time=96,
        credit=16,
        fee_waived="refrigeration",
        contact=("Yusuf Karim", "ykarim@saltmarshbio.example", "+1 860 555 0191"),
    ),
    Contract(
        "Umber Valley Hospital",
        2025,
        on_time=90,
        credit=5,
        payment_days=70,
        contact=("Carla Mendes", "carla.mendes@umbervalley.example", "+1 314 555 0136"),
    ),
    Contract(
        "Umber Valley Hospital",
        2026,
        on_time=94,
        credit=11,
        payment_days=85,
        contact=("Carla Mendes", "carla.mendes@umbervalley.example", "+1 314 555 0136"),
    ),
    Contract(
        "Willow Creek Schools",
        2026,
        return_days={"exam furniture": 100},
        payment_days=70,
        contact=("Ruth Adeyemi", "radeyemi@willowcreek.example", "+1 615 555 0172"),
    ),
    Contract(
        "Granite Bay Surgical",
        2026,
        on_time=97,
        return_days={"lighting": 70},
        contact=("Simon Clarke", "sclarke@granitebay.example", "+1 916 555 0104"),
    ),
)

CONTRACT_BY_CUSTOMER = {c.customer: c for c in CONTRACTS if c.year == 2026}
TIER_BY_CUSTOMER = {name: tier for name, _, _, tier, _ in CUSTOMERS}


def fiscal_quarter(day: date) -> str:
    """Fiscal years start in February and are named after the calendar year they start in."""
    year = day.year if day.month >= 2 else day.year - 1
    return f"FY{year} Q{((day.month - 2) % 12) // 3 + 1}"


def fiscal_quarter_range(year: int, quarter: int) -> tuple[date, date]:
    month = 2 + 3 * (quarter - 1)
    start = date(year, month, 1)
    end_year, end_month = (year, month + 3) if month + 3 <= 12 else (year + 1, month + 3 - 12)
    return start, date.fromordinal(date(end_year, end_month, 1).toordinal() - 1)
