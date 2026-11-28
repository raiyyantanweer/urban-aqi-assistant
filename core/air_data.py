"""Open-Meteo geocoding, current AQI, 24-hour forecast, and AQI category mapping."""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime
from typing import Any

import requests

GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"
AIR_QUALITY_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"
REQUEST_TIMEOUT_SECONDS = 10


class AirDataError(Exception):
    """Raised when live air quality data cannot be fetched or parsed."""


class GeocodingError(AirDataError):
    """Raised when a city/area cannot be geocoded."""


AQI_BANDS: list[tuple[float, str, str, str]] = [
    (
        50.0,
        "Good",
        "#2E7D32",
        "Air quality is satisfactory and poses little or no risk for most people.",
    ),
    (
        100.0,
        "Moderate",
        "#D99B00",
        "Acceptable for most, though unusually sensitive people may feel mild irritation.",
    ),
    (
        150.0,
        "Unhealthy for sensitive groups",
        "#EF6C00",
        "Children, older adults, and people with asthma or heart disease should limit heavy outdoor exertion.",
    ),
    (
        200.0,
        "Unhealthy",
        "#C62828",
        "Everyone may begin to experience irritation; sensitive groups should avoid outdoor exertion.",
    ),
    (
        300.0,
        "Very unhealthy",
        "#6A1B9A",
        "Health alert: everyone faces higher risk; move activities indoors and filter indoor air.",
    ),
    (
        float("inf"),
        "Hazardous",
        "#7E0023",
        "Emergency conditions: stay indoors with clean air and avoid outdoor exposure.",
    ),
]


def aqi_category(value: float | int) -> tuple[str, str, str]:
    """Map a numeric US AQI value to (label, hex_color, one_line_meaning)."""
    numeric_value = max(0.0, float(value))
    for upper_bound, label, color, meaning in AQI_BANDS:
        if numeric_value <= upper_bound:
            return label, color, meaning
    # Defensive fallback (unreachable because upper_bound ends with inf).
    _, label, color, meaning = AQI_BANDS[-1]
    return label, color, meaning


def _request_json(url: str, params: dict[str, Any]) -> dict[str, Any]:
    """Perform a GET request with standard timeout and error translation."""
    try:
        response = requests.get(url, params=params, timeout=REQUEST_TIMEOUT_SECONDS)
        response.raise_for_status()
        data = response.json()
    except requests.RequestException as exc:
        raise AirDataError("Unable to reach the air quality service right now.") from exc
    except ValueError as exc:
        raise AirDataError("Received an unexpected response from the air quality service.") from exc

    if not isinstance(data, dict):
        raise AirDataError("Air quality service returned an invalid payload.")
    return data


def geocode(city: str) -> tuple[float, float, str]:
    """Resolve a city or area name to (latitude, longitude, display_name)."""
    query = (city or "").strip()
    if not query:
        raise GeocodingError("Please enter a city or neighborhood name.")

    try:
        payload = _request_json(
            GEOCODING_URL,
            {"name": query, "count": 1, "language": "en", "format": "json"},
        )
    except AirDataError as exc:
        raise GeocodingError(str(exc)) from exc

    results = payload.get("results")
    if not isinstance(results, list) or not results:
        raise GeocodingError(
            f"Could not find '{query}'. Check the spelling or include a nearby major city."
        )

    top = results[0]
    if not isinstance(top, dict):
        raise GeocodingError("Location lookup returned an unexpected format.")

    lat = top.get("latitude")
    lon = top.get("longitude")
    if lat is None or lon is None:
        raise GeocodingError("Location coordinates were missing from the geocoding response.")

    try:
        lat_f = float(lat)
        lon_f = float(lon)
    except (TypeError, ValueError) as exc:
        raise GeocodingError("Location coordinates were invalid.") from exc

    parts: list[str] = []
    for key in ("name", "admin1", "country"):
        part = str(top.get(key) or "").strip()
        if part and part not in parts:
            parts.append(part)
    display_name = ", ".join(parts) if parts else query
    return lat_f, lon_f, display_name


def _to_optional_float(value: Any) -> float | None:
    """Convert a JSON numeric value to float when present."""
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def get_current_aqi(lat: float, lon: float) -> dict[str, Any]:
    """Fetch current US AQI and major pollutants for the given coordinates."""
    payload = _request_json(
        AIR_QUALITY_URL,
        {
            "latitude": lat,
            "longitude": lon,
            "current": "us_aqi,pm2_5,pm10,nitrogen_dioxide,carbon_monoxide",
            "timezone": "auto",
        },
    )

    current = payload.get("current")
    if not isinstance(current, dict):
        raise AirDataError("Current air quality readings were missing.")

    us_aqi = _to_optional_float(current.get("us_aqi"))
    if us_aqi is None:
        raise AirDataError("Current US AQI value is unavailable for this location.")

    return {
        "us_aqi": round(us_aqi),
        "pm2_5": _to_optional_float(current.get("pm2_5")),
        "pm10": _to_optional_float(current.get("pm10")),
        "nitrogen_dioxide": _to_optional_float(current.get("nitrogen_dioxide")),
        "carbon_monoxide": _to_optional_float(current.get("carbon_monoxide")),
        "time": current.get("time"),
        "units": payload.get("current_units") or {},
    }


def _format_hour_label(iso_timestamp: str) -> str:
    """Format an ISO timestamp (YYYY-MM-DDTHH:MM) into a compact 12-hour label."""
    try:
        dt = datetime.fromisoformat(iso_timestamp)
        return dt.strftime("%I:%M %p").lstrip("0")
    except ValueError:
        return iso_timestamp


def get_hourly_forecast(lat: float, lon: float) -> dict[str, Any]:
    """Fetch hourly AQI forecast, next-24h cleanest/worst hours, and daily outlook."""
    payload = _request_json(
        AIR_QUALITY_URL,
        {
            "latitude": lat,
            "longitude": lon,
            "current": "us_aqi",
            "hourly": "us_aqi,pm2_5",
            "timezone": "auto",
            "forecast_days": 5,
        },
    )

    hourly = payload.get("hourly")
    if not isinstance(hourly, dict):
        raise AirDataError("Hourly forecast data was missing.")

    times = hourly.get("time") or []
    aqi_values = hourly.get("us_aqi") or []
    pm25_values = hourly.get("pm2_5") or []

    if not isinstance(times, list) or not isinstance(aqi_values, list) or not times:
        raise AirDataError("Hourly forecast timeline was empty.")

    records: list[dict[str, Any]] = []
    for idx, timestamp in enumerate(times):
        aqi_val = _to_optional_float(aqi_values[idx]) if idx < len(aqi_values) else None
        pm25_val = _to_optional_float(pm25_values[idx]) if idx < len(pm25_values) else None
        if aqi_val is None:
            continue
        ts_str = str(timestamp)
        records.append(
            {
                "time": ts_str,
                "hour_label": _format_hour_label(ts_str),
                "us_aqi": round(aqi_val),
                "pm2_5": round(pm25_val, 1) if pm25_val is not None else None,
            }
        )

    if not records:
        raise AirDataError("No valid hourly AQI forecast entries were returned.")

    # Start the 24-hour window from the API's current local hour when provided.
    start_idx = 0
    current_time = (payload.get("current") or {}).get("time")
    if isinstance(current_time, str) and len(current_time) >= 13:
        current_hour_prefix = current_time[:13]
        for idx, rec in enumerate(records):
            if rec["time"][:13] >= current_hour_prefix:
                start_idx = idx
                break

    next_24h = records[start_idx : start_idx + 24]
    if not next_24h:
        next_24h = records[:24]

    cleanest_hours = sorted(
        next_24h,
        key=lambda item: (item["us_aqi"], item["pm2_5"] if item["pm2_5"] is not None else float("inf"), item["time"]),
    )[:3]

    worst_hours = sorted(
        next_24h,
        key=lambda item: (-item["us_aqi"], -(item["pm2_5"] if item["pm2_5"] is not None else -1.0), item["time"]),
    )[:3]

    # Build multi-day summary for stretch-goal weekly outlook.
    by_day: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        day_key = rec["time"][:10]
        by_day[day_key].append(rec)

    daily_outlook: list[dict[str, Any]] = []
    for day_key in sorted(by_day.keys())[:5]:
        day_items = by_day[day_key]
        avg_aqi = round(sum(item["us_aqi"] for item in day_items) / len(day_items))
        peak_aqi = max(item["us_aqi"] for item in day_items)
        label, color, _ = aqi_category(avg_aqi)
        daily_outlook.append(
            {
                "date": day_key,
                "avg_aqi": avg_aqi,
                "peak_aqi": peak_aqi,
                "category": label,
                "color": color,
            }
        )

    return {
        "next_24h": next_24h,
        "cleanest_hours": cleanest_hours,
        "worst_hours": worst_hours,
        "daily_outlook": daily_outlook,
    }
