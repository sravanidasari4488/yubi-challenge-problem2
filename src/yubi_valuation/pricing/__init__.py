"""Fixed-income mathematics: cash flows, day counts, price-yield conversion, risk measures.

Depends only on NumPy. Prices are per 100 face value, yields are decimal fractions.
"""

from yubi_valuation.pricing.analytics import (
    accrued_interest,
    clean_from_dirty,
    convexity,
    dirty_from_clean,
    dv01,
    macaulay_duration,
    modified_duration,
    price_from_yield,
    risk_measures,
    yield_from_price,
)
from yubi_valuation.pricing.batch import (
    RiskMeasures,
    accrued_interest_batch,
    price_from_yield_batch,
    risk_measures_batch,
    yield_from_price_batch,
)
from yubi_valuation.pricing.conventions import (
    DEFAULT_CONVENTION,
    Bond,
    Compounding,
    TimeBasis,
    YieldConvention,
)
from yubi_valuation.pricing.daycount import (
    DEFAULT_DAY_COUNT,
    DayCount,
    day_count_days,
    year_fraction,
)
from yubi_valuation.pricing.errors import (
    CalendarError,
    InvalidInputError,
    PricingError,
    SolverError,
)
from yubi_valuation.pricing.holidays import BusinessDayConvention, HolidayCalendar
from yubi_valuation.pricing.rounding import round_half_up, round_price, round_yield
from yubi_valuation.pricing.schedule import CouponSchedule, generate_schedule

__all__ = [
    "DEFAULT_CONVENTION",
    "DEFAULT_DAY_COUNT",
    "Bond",
    "BusinessDayConvention",
    "CalendarError",
    "Compounding",
    "CouponSchedule",
    "DayCount",
    "HolidayCalendar",
    "InvalidInputError",
    "PricingError",
    "RiskMeasures",
    "SolverError",
    "TimeBasis",
    "YieldConvention",
    "accrued_interest",
    "accrued_interest_batch",
    "clean_from_dirty",
    "convexity",
    "day_count_days",
    "dirty_from_clean",
    "dv01",
    "generate_schedule",
    "macaulay_duration",
    "modified_duration",
    "price_from_yield",
    "price_from_yield_batch",
    "risk_measures",
    "risk_measures_batch",
    "round_half_up",
    "round_price",
    "round_yield",
    "year_fraction",
    "yield_from_price",
    "yield_from_price_batch",
]
