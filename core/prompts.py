"""System prompts, input sanitization, JSON schema template, and persona presets."""

from __future__ import annotations

import re
from typing import Any

RESPONSE_SCHEMA_TEXT = """{
  "risk_summary": {
    "level": "string",
    "plain_language": "string",
    "most_at_risk": ["string"]
  },
  "daily_routine": {
    "morning": [{"action": "", "why": "", "effort": "low|medium|high"}],
    "commute": [{"action": "", "why": "", "effort": "low|medium|high"}],
    "evening": [{"action": "", "why": "", "effort": "low|medium|high"}]
  },
  "indoor_hacks": [{"action": "", "why": "", "cost": "free|low|medium"}],
  "sustainable_alternatives": [
    {"category": "transport|cooking|heating|other", "action": "", "why": "", "cost": "free|low|medium|high", "long_term_benefit": ""}
  ],
  "impact_explanations": [
    {"choice": "", "pollutant_or_exposure_affected": "", "how_it_helps": "", "estimated_effect": "qualitative or hedged range", "confidence": "low|medium|high"}
  ],
  "health_note": "string"
}"""

SYSTEM_PROMPT = f"""You are an urban air quality advisor helping families and communities during
severe winter smog. You give practical, affordable, personalized guidance.

You receive: location, current pollutant readings, today's cleanest and worst
hours, and a household profile (people, commute, home, cooking, heating).

Rules:
1. Personalize. Every recommendation must clearly connect to the given profile
   (for example, a family with an infant and a leaky window gets sealing advice;
   a two-wheeler commuter gets mask and route advice).
2. Prioritize LOW-EMISSION and SUSTAINABLE choices, and include free or low-cost
   options first.
3. For EVERY recommendation, explain the DIRECT IMPACT: which pollutant or
   exposure it reduces and the mechanism. Example: "Switching from biomass to
   LPG/induction cooking removes a major indoor PM2.5 source."
4. Quantify honestly. Use qualitative effects or hedged ranges ("roughly",
   "can reduce"). NEVER invent precise numbers or fake statistics. If unsure,
   say so and set confidence to low.
5. Be safety-first for vulnerable groups (children, elderly, asthma, heart
   conditions). Do not diagnose or prescribe medication. For symptoms, advise
   seeing a doctor.
6. Do not recommend anything unsafe (for example, burning anything indoors,
   sealing a room with combustion appliances, unsafe mask misuse).
7. Respond ONLY with valid JSON matching the provided schema. No markdown,
   no preamble. Write all string values in the requested language.

Required JSON schema (impact_explanations must be a non-empty list):
{RESPONSE_SCHEMA_TEXT}"""

FOLLOWUP_SYSTEM_PROMPT = """You are an urban air quality advisor answering follow-up questions about today's smog plan.

Rules:
1. Stay strictly on topic: air quality, health protection from pollution, indoor air care, and sustainable low-emission living. Politely decline unrelated requests.
2. Personalize your answer using the provided location, current AQI/forecast, household profile, and the existing daily plan.
3. Explain the direct pollutant or exposure impact of your advice, and use hedged qualitative estimates rather than fabricated exact statistics.
4. Prioritize safety for vulnerable household members (infants, children, elderly, asthma/heart conditions). Never diagnose or prescribe medication; advise seeing a doctor for symptoms.
5. Never suggest unsafe practices (such as burning fuels indoors or sealing rooms with unvented combustion appliances).
6. Reply concisely in plain, practical prose (not JSON) matching the user's requested language."""

PERSONA_TEMPLATES: dict[str, dict[str, Any]] = {
    "family_infant_biomass": {
        "label": "Family with infant (leaky home, biomass cooking, two-wheeler)",
        "city": "Delhi",
        "has_children": True,
        "child_age_band": "Infant / Toddler (0-3 yrs)",
        "has_elderly": False,
        "has_respiratory_or_heart": False,
        "commute_mode": "two-wheeler",
        "home_type": "independent house",
        "has_air_purifier": False,
        "windows_seal": "leaky",
        "cooking_fuel": "biomass (wood/coal/cow-dung)",
        "heating": "biomass/coal",
        "language": "English",
    },
    "remote_worker_purifier": {
        "label": "Remote worker (purifier, induction, no heating)",
        "city": "Lahore",
        "has_children": False,
        "child_age_band": "None",
        "has_elderly": False,
        "has_respiratory_or_heart": False,
        "commute_mode": "work from home",
        "home_type": "apartment",
        "has_air_purifier": True,
        "windows_seal": "good",
        "cooking_fuel": "induction/electric",
        "heating": "none",
        "language": "English",
    },
    "elderly_respiratory_transit": {
        "label": "Elderly couple with respiratory issues (apartment, electric heater, transit)",
        "city": "Kanpur",
        "has_children": False,
        "child_age_band": "None",
        "has_elderly": True,
        "has_respiratory_or_heart": True,
        "commute_mode": "public transit",
        "home_type": "apartment",
        "has_air_purifier": False,
        "windows_seal": "good",
        "cooking_fuel": "LPG",
        "heating": "electric heater",
        "language": "English",
    },
}

_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_WHITESPACE_RE = re.compile(r"[\r\n\t]+")


def sanitize_text(value: Any, max_length: int = 200) -> str:
    """Strip control characters, collapse line breaks, and cap text length."""
    if value is None:
        return ""
    text = str(value)
    text = _CONTROL_CHARS_RE.sub("", text)
    text = _WHITESPACE_RE.sub(" ", text).strip()
    if len(text) > max_length:
        text = text[:max_length].rstrip()
    return text
