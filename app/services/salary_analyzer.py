from collections import Counter
from datetime import datetime, timezone
import statistics


CURRENCY_SYMBOLS = {
    "INR": "₹",
    "USD": "$",
    "GBP": "£",
    "CAD": "CA$",
    "AUD": "A$",
}


def format_annual_salary(amount: float | None, currency: str) -> str:
    """Formats annual salary into readable local units (e.g., ₹8.5 LPA or $115,000)."""
    if amount is None:
        return "N/A"
    symbol = CURRENCY_SYMBOLS.get(currency.upper(), f"{currency} ")
    if currency.upper() == "INR":
        lpa = amount / 100_000
        return f"{symbol}{lpa:.1f} LPA"
    return f"{symbol}{round(amount):,}"


def _annualize_salary(raw_value: float, country_code: str) -> tuple[float, bool]:
    """
    Normalizes hourly or monthly pay figures to annual equivalents.
    Returns (annualized_amount, was_normalized).
    """
    code = country_code.lower()
    if code == "in":
        # Monthly INR salaries (e.g., 35,000/month) -> annual
        if 0 < raw_value < 150_000:
            return raw_value * 12, True
        return raw_value, False

    # US / UK / CA / AU heuristics
    if 0 < raw_value < 250:
        # Hourly rate (e.g., $28/hr intern/contractor -> 40 hrs * 52 weeks)
        return raw_value * 2080, True
    if 250 <= raw_value < 15_000:
        # Monthly salary -> annual
        return raw_value * 12, True
    return raw_value, False


def analyze_demand_and_compensation(
    postings: list[dict],
    currency: str,
    country_code: str,
) -> dict:
    """
    Deterministically computes demand volume, recency, top employers,
    and compensation statistics (min, 25th pct, median, 75th pct, max).
    """
    total_count = len(postings)
    now = datetime.now(timezone.utc)

    last_7_days = 0
    last_30_days = 0
    employer_counts: Counter = Counter()

    annual_midpoints: list[float] = []
    normalized_period_count = 0
    predicted_count = 0

    for post in postings:
        # 1. Employer frequency
        company = post.get("company", "").strip()
        if company and company.lower() != "unknown":
            employer_counts[company] += 1

        # 2. Recency buckets
        created_str = post.get("created", "")
        if created_str:
            try:
                created_dt = datetime.fromisoformat(created_str.replace("Z", "+00:00"))
                age_days = (now - created_dt).days
                if age_days <= 7:
                    last_7_days += 1
                if age_days <= 30:
                    last_30_days += 1
            except ValueError:
                pass

        # 3. Compensation extraction & annualization
        s_min = post.get("salary_min")
        s_max = post.get("salary_max")
        values = [float(v) for v in (s_min, s_max) if v is not None and float(v) > 0]

        if values:
            raw_mid = sum(values) / len(values)
            annual_val, was_norm = _annualize_salary(raw_mid, country_code)
            annual_midpoints.append(annual_val)
            if was_norm:
                normalized_period_count += 1
            if str(post.get("salary_is_predicted", "0")) == "1":
                predicted_count += 1

    # Compute salary quantiles safely
    disclosed_count = len(annual_midpoints)
    disclosure_rate = round((disclosed_count / total_count) * 100, 1) if total_count else 0.0

    if disclosed_count == 0:
        comp_stats = {
            "disclosed_count": 0,
            "disclosure_rate_pct": 0.0,
            "predicted_salary_count": 0,
            "normalized_period_count": 0,
            "min": None,
            "p25": None,
            "median": None,
            "p75": None,
            "max": None,
            "formatted_median": "Insufficient salary data",
            "formatted_middle_50": "Insufficient salary data",
        }
    elif disclosed_count == 1:
        val = annual_midpoints[0]
        comp_stats = {
            "disclosed_count": 1,
            "disclosure_rate_pct": disclosure_rate,
            "predicted_salary_count": predicted_count,
            "normalized_period_count": normalized_period_count,
            "min": round(val, 2),
            "p25": round(val, 2),
            "median": round(val, 2),
            "p75": round(val, 2),
            "max": round(val, 2),
            "formatted_median": format_annual_salary(val, currency),
            "formatted_middle_50": f"{format_annual_salary(val, currency)} (single observation)",
        }
    else:
        sorted_vals = sorted(annual_midpoints)
        quartiles = statistics.quantiles(sorted_vals, n=4)  # [Q1 (25th), Q2 (50th), Q3 (75th)]
        p25, median, p75 = quartiles[0], quartiles[1], quartiles[2]
        comp_stats = {
            "disclosed_count": disclosed_count,
            "disclosure_rate_pct": disclosure_rate,
            "predicted_salary_count": predicted_count,
            "normalized_period_count": normalized_period_count,
            "min": round(sorted_vals[0], 2),
            "p25": round(p25, 2),
            "median": round(median, 2),
            "p75": round(p75, 2),
            "max": round(sorted_vals[-1], 2),
            "formatted_median": format_annual_salary(median, currency),
            "formatted_middle_50": (
                f"{format_annual_salary(p25, currency)} – {format_annual_salary(p75, currency)}"
            ),
        }

    top_employers = [
        {"company": name, "postings": count}
        for name, count in employer_counts.most_common(5)
    ]

    return {
        "demand": {
            "analyzed_postings": total_count,
            "posted_last_7_days": last_7_days,
            "posted_last_30_days": last_30_days,
            "top_employers": top_employers,
        },
        "compensation": {
            "currency": currency,
            "period": "annual",
            **comp_stats,
        },
    }