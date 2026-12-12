import os
import requests
from typing import Optional
from langchain_core.tools import tool


@tool
def search_adzuna_jobs(
    role_query: str,
    location: str,
    country_code: str = "in",
    page: int = 1,
    results_per_page: int = 50,
    max_days_old: Optional[int] = 30,
) -> dict:
    """
    Search live job postings from the Adzuna Jobs API.

    Args:
        role_query: Job title or keywords to search (e.g., "Data Analyst", "Software Engineer").
        location: City, state, or region (e.g., "Bangalore", "Austin, Texas").
        country_code: 2-letter lowercase ISO country code supported by Adzuna:
                      "in" (India), "us" (United States), "gb" (UK), "ca" (Canada), "au" (Australia).
        page: Page number starting at 1.
        results_per_page: Number of postings per page (maximum 50).
        max_days_old: Only return postings published within this many days (default 30).

    Returns:
        A dict containing 'total_available', 'fetched_count', 'postings' list, or an 'error' message.
    """
    app_id = os.getenv("ADZUNA_APP_ID")
    app_key = os.getenv("ADZUNA_APP_KEY")

    if not app_id or not app_key:
        return {"error": "Missing ADZUNA_APP_ID or ADZUNA_APP_KEY in environment."}

    country = country_code.lower().strip()
    url = f"https://api.adzuna.com/v1/api/jobs/{country}/search/{page}"

    params = {
        "app_id": app_id,
        "app_key": app_key,
        "what": role_query,
        "where": location,
        "results_per_page": min(results_per_page, 50),
        "content-type": "application/json",
    }
    if max_days_old:
        params["max_days_old"] = max_days_old

    try:
        response = requests.get(url, params=params, timeout=15)

        if response.status_code == 429:
            return {"error": "Adzuna API rate limit hit (HTTP 429). Wait briefly before retrying."}
        response.raise_for_status()

        data = response.json()
        raw_results = data.get("results", [])

        cleaned_postings = []
        for item in raw_results:
            cleaned_postings.append({
                "id": str(item.get("id", "")),
                "title": item.get("title", "").strip(),
                "company": item.get("company", {}).get("display_name", "Unknown").strip(),
                "location": item.get("location", {}).get("display_name", location).strip(),
                "salary_min": item.get("salary_min"),
                "salary_max": item.get("salary_max"),
                "salary_is_predicted": item.get("salary_is_predicted", "0"),
                "created": item.get("created", ""),
                "description": item.get("description", "").strip(),
                "url": item.get("redirect_url", ""),
                "country_code": country,
            })

        return {
            "query_used": role_query,
            "location_used": location,
            "country_code": country,
            "total_available": data.get("count", len(cleaned_postings)),
            "fetched_count": len(cleaned_postings),
            "postings": cleaned_postings,
        }

    except requests.Timeout:
        return {"error": f"Adzuna API timed out while searching '{role_query}' in '{location}'."}
    except requests.RequestException as exc:
        return {"error": f"Adzuna API request failed: {str(exc)}"}