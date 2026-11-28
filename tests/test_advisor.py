"""Unit tests for core.advisor and core.prompts (all Gemini calls mocked)."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import pytest

from core import advisor
from core.prompts import PERSONA_TEMPLATES, sanitize_text


def _sample_valid_plan(tag: str = "general") -> dict[str, Any]:
    return {
        "risk_summary": {
            "level": "Very unhealthy",
            "plain_language": f"High winter smog risk tailored for {tag}.",
            "most_at_risk": ["Children", "Elderly"],
        },
        "daily_routine": {
            "morning": [
                {
                    "action": f"Delay outdoor activity for {tag}",
                    "why": "Morning temperature inversion traps pollutants near ground level.",
                    "effort": "low",
                }
            ],
            "commute": [
                {
                    "action": "Wear a well-fitted N95 mask outdoors",
                    "why": "Filters fine PM2.5 particles during peak traffic.",
                    "effort": "low",
                }
            ],
            "evening": [
                {
                    "action": "Keep exterior doors closed during evening spike",
                    "why": "Blocks infiltration of outdoor smog.",
                    "effort": "low",
                }
            ],
        },
        "indoor_hacks": [
            {
                "action": "Wet mop floors instead of dry sweeping",
                "why": "Prevents settled dust and PM from resuspending indoors.",
                "cost": "free",
            }
        ],
        "sustainable_alternatives": [
            {
                "category": "cooking",
                "action": "Use induction or clean LPG with exhaust ventilation",
                "why": "Eliminates indoor biomass smoke and lowers kitchen PM2.5.",
                "cost": "medium",
                "long_term_benefit": "Sustained reduction in household air pollution.",
            }
        ],
        "impact_explanations": [
            {
                "choice": f"Primary mitigation choice for {tag}",
                "pollutant_or_exposure_affected": "Indoor and personal PM2.5 exposure",
                "how_it_helps": "Cuts inhalation of fine combustion particulates.",
                "estimated_effect": "Can substantially reduce peak indoor exposure",
                "confidence": "medium",
            }
        ],
        "health_note": "If anyone experiences persistent coughing or breathlessness, consult a doctor.",
    }


def _sample_air_context() -> tuple[dict[str, Any], dict[str, Any]]:
    current = {
        "us_aqi": 240,
        "pm2_5": 175.0,
        "pm10": 260.0,
        "nitrogen_dioxide": 55.0,
        "carbon_monoxide": 1200.0,
    }
    forecast = {
        "cleanest_hours": [
            {"time": "2026-01-15T14:00", "hour_label": "2:00 PM", "us_aqi": 140, "pm2_5": 65.0},
            {"time": "2026-01-15T15:00", "hour_label": "3:00 PM", "us_aqi": 145, "pm2_5": 68.0},
            {"time": "2026-01-15T13:00", "hour_label": "1:00 PM", "us_aqi": 152, "pm2_5": 72.0},
        ],
        "worst_hours": [
            {"time": "2026-01-15T07:00", "hour_label": "7:00 AM", "us_aqi": 310, "pm2_5": 220.0},
            {"time": "2026-01-15T08:00", "hour_label": "8:00 AM", "us_aqi": 295, "pm2_5": 210.0},
            {"time": "2026-01-15T22:00", "hour_label": "10:00 PM", "us_aqi": 285, "pm2_5": 200.0},
        ],
    }
    return current, forecast


class _FakeModels:
    def __init__(self, outputs: list[Any], listed_models: list[Any] | None = None) -> None:
        self._outputs = list(outputs)
        self._listed_models = listed_models or []
        self.calls: list[dict[str, Any]] = []

    def generate_content(self, *, model: str, contents: str, config: Any) -> Any:
        self.calls.append({"model": model, "contents": contents, "config": config})
        nxt = self._outputs.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return SimpleNamespace(text=nxt)

    def list(self) -> list[Any]:
        return self._listed_models


class _FakeClient:
    def __init__(self, outputs: list[Any], listed_models: list[Any] | None = None) -> None:
        self.models = _FakeModels(outputs, listed_models)


def test_sanitize_text_strips_control_chars_and_limits_length() -> None:
    dirty = "Delhi\x00\x07\nSuburb\t" + ("x" * 250)
    cleaned = sanitize_text(dirty, max_length=50)
    assert "\x00" not in cleaned
    assert "\n" not in cleaned
    assert len(cleaned) <= 50
    assert cleaned.startswith("Delhi Suburb")


def test_generate_plan_strips_code_fences_and_parses() -> None:
    current, forecast = _sample_air_context()
    fenced_json = f"```json\n{json.dumps(_sample_valid_plan('fenced'))}\n```"
    client = _FakeClient([fenced_json])

    result = advisor.generate_plan(
        place="Delhi, India",
        current_aqi=current,
        forecast=forecast,
        profile=PERSONA_TEMPLATES["family_infant_biomass"],
        client=client,
    )
    assert result["is_fallback_raw"] is False
    assert result["plan"]["impact_explanations"]
    assert len(client.models.calls) == 1


def test_generate_plan_retries_when_invalid_json_then_succeeds() -> None:
    current, forecast = _sample_air_context()
    client = _FakeClient(["not valid json at all", json.dumps(_sample_valid_plan("retry"))])

    result = advisor.generate_plan(
        place="Delhi, India",
        current_aqi=current,
        forecast=forecast,
        profile=PERSONA_TEMPLATES["remote_worker_purifier"],
        client=client,
    )
    assert result["is_fallback_raw"] is False
    assert len(client.models.calls) == 2
    assert "IMPORTANT CORRECTION" in client.models.calls[1]["contents"]


def test_generate_plan_retries_when_impact_explanations_missing() -> None:
    current, forecast = _sample_air_context()
    missing_impacts = _sample_valid_plan("no-impact")
    missing_impacts["impact_explanations"] = []
    client = _FakeClient([json.dumps(missing_impacts), json.dumps(_sample_valid_plan("fixed"))])

    result = advisor.generate_plan(
        place="Kanpur, India",
        current_aqi=current,
        forecast=forecast,
        profile=PERSONA_TEMPLATES["elderly_respiratory_transit"],
        client=client,
    )
    assert result["is_fallback_raw"] is False
    assert len(result["plan"]["impact_explanations"]) == 1
    assert len(client.models.calls) == 2


def test_generate_plan_raw_text_fallback_after_two_bad_outputs() -> None:
    current, forecast = _sample_air_context()
    client = _FakeClient(["First bad output", "Stay indoors today and use a mask."])

    result = advisor.generate_plan(
        place="Delhi, India",
        current_aqi=current,
        forecast=forecast,
        profile=PERSONA_TEMPLATES["remote_worker_purifier"],
        client=client,
    )
    assert result["is_fallback_raw"] is True
    assert result["plan"] is None
    assert "Stay indoors today" in result["raw_text"]


def test_model_fallback_selects_newest_flash(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_MODEL", "gemini-missing-model")
    current, forecast = _sample_air_context()
    listed = [
        SimpleNamespace(name="models/gemini-1.5-pro", supported_actions=["generateContent"]),
        SimpleNamespace(name="models/gemini-2.0-flash-lite", supported_actions=["generateContent"]),
        SimpleNamespace(name="models/gemini-2.5-flash", supported_actions=["generateContent"]),
        SimpleNamespace(name="models/gemini-2.0-flash", supported_actions=["generateContent"]),
    ]
    client = _FakeClient(
        [RuntimeError("404 model not found"), json.dumps(_sample_valid_plan("fallback"))],
        listed_models=listed,
    )

    result = advisor.generate_plan(
        place="Delhi, India",
        current_aqi=current,
        forecast=forecast,
        profile=PERSONA_TEMPLATES["family_infant_biomass"],
        client=client,
    )
    assert result["is_fallback_raw"] is False
    assert result["model_used"] == "gemini-2.5-flash"


def test_persona_prompts_and_outputs_are_distinct() -> None:
    current, forecast = _sample_air_context()
    outputs = []
    prompts = []
    for key, persona in PERSONA_TEMPLATES.items():
        client = _FakeClient([json.dumps(_sample_valid_plan(key))])
        res = advisor.generate_plan(
            place=persona["city"],
            current_aqi=current,
            forecast=forecast,
            profile=persona,
            client=client,
        )
        prompts.append(client.models.calls[0]["contents"])
        outputs.append(res)

    assert "Infant" in prompts[0] and "leaky" in prompts[0] and "biomass" in prompts[0]
    assert "work from home" in prompts[1] and "Has air purifier: Yes" in prompts[1]
    assert "Elderly household members: Yes" in prompts[2] and "public transit" in prompts[2]
    assert len({res["plan"]["risk_summary"]["plain_language"] for res in outputs}) == 3
    assert all(res["plan"]["impact_explanations"] for res in outputs)


def test_answer_followup_context_and_empty_validation() -> None:
    current, forecast = _sample_air_context()
    client = _FakeClient(["At 4 PM AQI is still elevated; keep play indoors today."])
    reply = advisor.answer_followup(
        question="Is it safe for my son to play outside at 4 PM?",
        place="Delhi, India",
        current_aqi=current,
        forecast=forecast,
        profile=PERSONA_TEMPLATES["family_infant_biomass"],
        plan_result={"plan": _sample_valid_plan("family")},
        history=[{"role": "user", "content": "What about morning walks?"}],
        client=client,
    )
    assert "indoors" in reply
    assert "4 PM" in client.models.calls[0]["contents"]

    with pytest.raises(advisor.AdvisorError, match="Please enter a question"):
        advisor.answer_followup(
            question="   \x00 ",
            place="Delhi",
            current_aqi=current,
            forecast=forecast,
            profile=PERSONA_TEMPLATES["family_infant_biomass"],
            client=client,
        )
