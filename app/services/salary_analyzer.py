from collections import Counter
from datetime import datetime, timezone
import statistics


CURRENCY_SYMBOLS = {
    "INR": "₹",
    "USD": "$",
    "GBP": "£",
    "CAD": "CA$",
    "AUD": "A$",
    "EUR": "€",
}

# Approximate reference FX rates to USD for cross-currency reporting preferences
TO_USD_RATES = {
    "USD": 1.0,
    "INR": 0.0118,
    "GBP": 1.27,
    "CAD": 0.72,
    "AUD": 0.65,
    "EUR": 1.08,
}


def convert_currency(amount: float, from_currency: str, to_currency: str) -> float:
    src = from_currency.upper()
    dst = to_currency.upper()
    if src == dst or src not in TO_USD_RATES or dst not in TO_USD_RATES:
        return amount
    usd_val = amount * TO_USD_RATES[src]
    return usd_val / TO_USD_RATES[dst]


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
    """Normalizes hourly or monthly pay figures to annual equivalents."""
    code = country_code.lower()
    if code == "in":
        if 0 < raw_value < 150_000:
            return raw_value * 12, True
        return raw_value, False

    if 0 < raw_value < 250:
        return raw_value * 2080, True
    if 250 <= raw_value < 15_000:
        return raw_value * 12, True
    return raw_value, False


def analyze_demand_and_compensation(
    postings: list[dict],
    local_currency: str,
    target_currency: str,
    country_code: str,
) -> dict:
    """
    Deterministically computes demand volume, recency, top employers,
    and compensation statistics in target_currency.
    """
    total_count = len(postings)
    now = datetime.now(timezone.utc)

    last_7_days = 0
    last_30_days = 0
    employer_counts: Counter = Counter()

    annual_midpoints: list[float] = []
    normalized_period_count = 0
    predicted_count = 0
    converted = local_currency.upper() != target_currency.upper()

    for post in postings:
        company = post.get("company", "").strip()
        if company and company.lower() != "unknown":
            employer_counts[company] += 1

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

        s_min = post.get("salary_min")
        s_max = post.get("salary_max")
        values = [float(v) for v in (s_min, s_max) if v is not None and float(v) > 0]

        if values:
            raw_mid = sum(values) / len(values)
            annual_local, was_norm = _annualize_salary(raw_mid, country_code)
            annual_target = convert_currency(annual_local, local_currency, target_currency)
            annual_midpoints.append(annual_target)
            if was_norm:
                normalized_period_count += 1
            if str(post.get("salary_is_predicted", "0")) == "1":
                predicted_count += 1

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
            "formatted_median": format_annual_salary(val, target_currency),
            "formatted_middle_50": f"{format_annual_salary(val, target_currency)} (single observation)",
        }
    else:
        sorted_vals = sorted(annual_midpoints)
        quartiles = statistics.quantiles(sorted_vals, n=4)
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
            "formatted_median": format_annual_salary(median, target_currency),
            "formatted_middle_50": (
                f"{format_annual_salary(p25, target_currency)} – {format_annual_salary(p75, target_currency)}"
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
            "local_currency": local_currency.upper(),
            "currency": target_currency.upper(),
            "converted_from_local": converted,
            "period": "annual",
            **comp_stats,
        },
    }