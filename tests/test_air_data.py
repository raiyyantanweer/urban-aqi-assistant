"""Unit tests for core.air_data (all HTTP calls mocked)."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest
import requests

from core import air_data


def _mock_response(payload: dict, status_error: Exception | None = None) -> MagicMock:
    resp = MagicMock()
    if status_error is not None:
        resp.raise_for_status.side_effect = status_error
    else:
        resp.raise_for_status.return_value = None
    resp.json.return_value = payload
    return resp


@pytest.mark.parametrize(
    "value,expected_label",
    [
        (-5, "Good"),
        (0, "Good"),
        (50, "Good"),
        (51, "Moderate"),
        (100, "Moderate"),
        (101, "Unhealthy for sensitive groups"),
        (150, "Unhealthy for sensitive groups"),
        (151, "Unhealthy"),
        (200, "Unhealthy"),
        (201, "Very unhealthy"),
        (300, "Very unhealthy"),
        (301, "Hazardous"),
        (480, "Hazardous"),
    ],
)
def test_aqi_category_bands(value: int, expected_label: str) -> None:
    label, color, meaning = air_data.aqi_category(value)
    assert label == expected_label
    assert color.startswith("#")
    assert len(meaning) > 10


def test_geocode_success(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict = {}

    def fake_get(url: str, params: dict, timeout: int) -> MagicMock:
        captured["url"] = url
        captured["params"] = params
        captured["timeout"] = timeout
        return _mock_response(
            {
                "results": [
                    {
                        "name": "Delhi",
                        "admin1": "Delhi",
                        "country": "India",
                        "latitude": 28.65195,
                        "longitude": 77.23149,
                    }
                ]
            }
        )

    monkeypatch.setattr(air_data.requests, "get", fake_get)
    lat, lon, display = air_data.geocode("Delhi")
    assert lat == pytest.approx(28.65195)
    assert lon == pytest.approx(77.23149)
    assert display == "Delhi, India"
    assert captured["timeout"] == 10


def test_geocode_empty_results_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        air_data.requests,
        "get",
        lambda *args, **kwargs: _mock_response({"results": []}),
    )
    with pytest.raises(air_data.GeocodingError, match="Could not find"):
        air_data.geocode("NowherevilleXYZ")


def test_geocode_blank_input_raises() -> None:
    with pytest.raises(air_data.GeocodingError, match="Please enter"):
        air_data.geocode("   ")


def test_geocode_network_error_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_get(*args, **kwargs):
        raise requests.Timeout("timed out")

    monkeypatch.setattr(air_data.requests, "get", fake_get)
    with pytest.raises(air_data.GeocodingError, match="Unable to reach"):
        air_data.geocode("Delhi")


def test_get_current_aqi_success_and_missing_field(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        air_data.requests,
        "get",
        lambda *args, **kwargs: _mock_response(
            {
                "current": {
                    "time": "2026-01-15T08:00",
                    "us_aqi": 265.4,
                    "pm2_5": 184.2,
                    "pm10": 290.0,
                    "nitrogen_dioxide": 62.5,
                    "carbon_monoxide": 1400.0,
                }
            }
        ),
    )
    current = air_data.get_current_aqi(28.65, 77.23)
    assert current["us_aqi"] == 265
    assert current["pm2_5"] == 184.2

    monkeypatch.setattr(
        air_data.requests,
        "get",
        lambda *args, **kwargs: _mock_response({"current": {"pm2_5": 100.0}}),
    )
    with pytest.raises(air_data.AirDataError, match="US AQI"):
        air_data.get_current_aqi(28.65, 77.23)


def test_get_hourly_forecast_best_and_worst_hours(monkeypatch: pytest.MonkeyPatch) -> None:
    times = [f"2026-01-15T{h:02d}:00" for h in range(24)] + [
        f"2026-01-16T{h:02d}:00" for h in range(6)
    ]
    # Make hours 14, 15, 13 cleanest (AQI 90, 95, 100) and hours 7, 8, 22 worst (340, 330, 320).
    aqis = [180] * 24 + [110] * 6
    aqis[14] = 90
    aqis[15] = 95
    aqis[13] = 100
    aqis[7] = 340
    aqis[8] = 330
    aqis[22] = 320
    pm25s = [float(val) * 0.6 for val in aqis]

    monkeypatch.setattr(
        air_data.requests,
        "get",
        lambda *args, **kwargs: _mock_response(
            {
                "current": {"time": "2026-01-15T00:00", "us_aqi": 180},
                "hourly": {"time": times, "us_aqi": aqis, "pm2_5": pm25s},
            }
        ),
    )

    forecast = air_data.get_hourly_forecast(28.65, 77.23)
    assert len(forecast["next_24h"]) == 24
    assert [item["us_aqi"] for item in forecast["cleanest_hours"]] == [90, 95, 100]
    assert [item["time"] for item in forecast["cleanest_hours"]] == [
        "2026-01-15T14:00",
        "2026-01-15T15:00",
        "2026-01-15T13:00",
    ]
    assert [item["us_aqi"] for item in forecast["worst_hours"]] == [340, 330, 320]
    assert [item["time"] for item in forecast["worst_hours"]] == [
        "2026-01-15T07:00",
        "2026-01-15T08:00",
        "2026-01-15T22:00",
    ]
    assert len(forecast["daily_outlook"]) == 2
