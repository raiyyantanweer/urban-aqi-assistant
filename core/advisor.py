"""Prompt construction, Gemini API integration, JSON validation, and follow-up Q&A."""

from __future__ import annotations

import json
import os
import re
from typing import Any

from dotenv import load_dotenv
from google import genai
from google.genai import types

from core.air_data import aqi_category
from core.prompts import (
    FOLLOWUP_SYSTEM_PROMPT,
    SYSTEM_PROMPT,
    sanitize_text,
)

load_dotenv()

DEFAULT_FLASH_MODELS = (
    "gemini-3.8-flash",
    "gemini-3.7-flash",
    "gemini-3.6-flash",
    "gemini-3.5-flash",
)
_EXCLUDED_MODEL_TAGS = ("image", "tts", "audio", "live", "omni")
_LAST_WORKING_MODEL: str | None = None
_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)
_VERSION_RE = re.compile(r"gemini-(\d+)(?:\.(\d+))?", re.IGNORECASE)


class AdvisorError(Exception):
    """User-friendly error raised when the AI advisor cannot respond."""


def _get_client(client: Any | None = None) -> Any:
    """Return an injected genai client or construct one from GEMINI_API_KEY."""
    if client is not None:
        return client
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise AdvisorError(
            "GEMINI_API_KEY is not configured. Add it to your environment or .env file."
        )
    return genai.Client(
        api_key=api_key,
        http_options={"timeout": 15000, "retry_options": {"attempts": 1}},
    )


def _strip_code_fences(text: str) -> str:
    """Remove surrounding Markdown code fences from model output."""
    cleaned = (text or "").strip()
    if cleaned.startswith("```"):
        cleaned = _FENCE_RE.sub("", cleaned).strip()
    return cleaned


def _extract_json_object(text: str) -> dict[str, Any]:
    """Parse JSON from model output, extracting the outer object if needed."""
    cleaned = _strip_code_fences(text)
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start == -1 or end <= start:
            raise
        parsed = json.loads(cleaned[start : end + 1])

    if not isinstance(parsed, dict):
        raise ValueError("Expected a JSON object at the top level.")
    return parsed


def _validate_plan(data: dict[str, Any]) -> tuple[bool, list[str]]:
    """Validate required sections and mandatory impact_explanations."""
    errors: list[str] = []
    required_keys = (
        "risk_summary",
        "daily_routine",
        "indoor_hacks",
        "sustainable_alternatives",
        "impact_explanations",
        "health_note",
    )
    for key in required_keys:
        if key not in data:
            errors.append(f"Missing required key: {key}")

    if not isinstance(data.get("risk_summary"), dict):
        errors.append("risk_summary must be an object.")
    if not isinstance(data.get("daily_routine"), dict):
        errors.append("daily_routine must be an object.")
    if not isinstance(data.get("indoor_hacks"), list):
        errors.append("indoor_hacks must be a list.")
    if not isinstance(data.get("sustainable_alternatives"), list):
        errors.append("sustainable_alternatives must be a list.")

    impacts = data.get("impact_explanations")
    if not isinstance(impacts, list) or len(impacts) == 0:
        errors.append("impact_explanations must be a non-empty list.")
    else:
        valid_items = [
            item
            for item in impacts
            if isinstance(item, dict) and str(item.get("choice", "")).strip()
        ]
        if not valid_items:
            errors.append("impact_explanations must contain valid explanation entries.")

    return len(errors) == 0, errors


def _normalize_plan(data: dict[str, Any]) -> dict[str, Any]:
    """Ensure nested structures are safely typed for rendering."""
    risk = data.get("risk_summary") if isinstance(data.get("risk_summary"), dict) else {}
    routine = data.get("daily_routine") if isinstance(data.get("daily_routine"), dict) else {}

    def _norm_items(items: Any) -> list[dict[str, Any]]:
        if not isinstance(items, list):
            return []
        return [item for item in items if isinstance(item, dict)]

    return {
        "risk_summary": {
            "level": str(risk.get("level") or "Unknown"),
            "plain_language": str(risk.get("plain_language") or ""),
            "most_at_risk": [
                str(group) for group in (risk.get("most_at_risk") or []) if str(group).strip()
            ],
        },
        "daily_routine": {
            "morning": _norm_items(routine.get("morning")),
            "commute": _norm_items(routine.get("commute")),
            "evening": _norm_items(routine.get("evening")),
        },
        "indoor_hacks": _norm_items(data.get("indoor_hacks")),
        "sustainable_alternatives": _norm_items(data.get("sustainable_alternatives")),
        "impact_explanations": _norm_items(data.get("impact_explanations")),
        "health_note": str(data.get("health_note") or ""),
    }


def _model_supports_generate_content(model_obj: Any) -> bool:
    """Check whether a listed Gemini model supports content generation."""
    actions = getattr(model_obj, "supported_actions", None)
    if actions is None:
        actions = getattr(model_obj, "supported_generation_methods", None)
    if not actions:
        return True
    normalized = {str(action).lower() for action in actions}
    return "generatecontent" in normalized or "generate_content" in normalized


def _flash_sort_key(model_name: str) -> tuple[int, int, int, int, str]:
    """Rank Gemini Flash models so the newest stable Flash ranks highest."""
    lower = model_name.lower()
    match = _VERSION_RE.search(lower)
    major = int(match.group(1)) if match else 0
    minor = int(match.group(2)) if match and match.group(2) else 0
    is_non_lite = 0 if "lite" in lower else 1
    is_stable = 0 if ("exp" in lower or "preview" in lower) else 1
    return (major, minor, is_non_lite, is_stable, lower)


def discover_flash_models(client: Any) -> list[str]:
    """List available Gemini Flash text models, ordered newest/best first."""
    try:
        models = list(client.models.list())
    except Exception:
        return []

    candidates: list[str] = []
    for model_obj in models:
        raw_name = str(getattr(model_obj, "name", "") or "")
        name = raw_name.removeprefix("models/").strip()
        lower = name.lower()
        if not name or "flash" not in lower:
            continue
        if any(tag in lower for tag in _EXCLUDED_MODEL_TAGS):
            continue
        if not _model_supports_generate_content(model_obj):
            continue
        candidates.append(name)

    candidates.sort(key=_flash_sort_key, reverse=True)
    return candidates


def discover_newest_flash_model(client: Any) -> str | None:
    """List available Gemini models and pick the newest Flash model."""
    candidates = discover_flash_models(client)
    return candidates[0] if candidates else None


def _resolve_initial_model(use_cached: bool = False) -> str:
    """Return GEMINI_MODEL from env, last working fallback, or the default Flash candidate."""
    env_model = os.getenv("GEMINI_MODEL", "").strip()
    if env_model:
        return env_model
    if use_cached and _LAST_WORKING_MODEL:
        return _LAST_WORKING_MODEL
    return DEFAULT_FLASH_MODELS[0]


def _call_gemini(
    client: Any,
    model_name: str,
    contents: str,
    system_instruction: str,
    response_mime_type: str | None = None,
    remember_model: bool = False,
) -> tuple[str, str]:
    """Invoke generate_content with fallback across available Flash models."""
    global _LAST_WORKING_MODEL
    config_kwargs: dict[str, Any] = {
        "system_instruction": system_instruction,
        "temperature": 0.4,
    }
    if response_mime_type:
        config_kwargs["response_mime_type"] = response_mime_type

    config = types.GenerateContentConfig(**config_kwargs)

    try:
        response = client.models.generate_content(
            model=model_name,
            contents=contents,
            config=config,
        )
        if remember_model:
            _LAST_WORKING_MODEL = model_name
        return str(getattr(response, "text", "") or ""), model_name
    except Exception as first_exc:
        tried = {model_name}
        fallback_candidates = [
            m for m in discover_flash_models(client) if m not in tried
        ]
        for candidate in DEFAULT_FLASH_MODELS:
            if candidate not in tried and candidate not in fallback_candidates:
                fallback_candidates.append(candidate)

        last_exc: Exception = first_exc
        for candidate in fallback_candidates:
            tried.add(candidate)
            try:
                response = client.models.generate_content(
                    model=candidate,
                    contents=contents,
                    config=config,
                )
                if remember_model:
                    _LAST_WORKING_MODEL = candidate
                return str(getattr(response, "text", "") or ""), candidate
            except Exception as exc:
                last_exc = exc
                continue

        raise AdvisorError(
            "Could not get a response from Gemini right now. Please check your API key and try again."
        ) from last_exc


def build_user_prompt(
    place: str,
    current_aqi: dict[str, Any],
    forecast: dict[str, Any] | None,
    profile: dict[str, Any],
) -> str:
    """Build a structured, sanitized user prompt from air data and household profile."""
    clean_place = sanitize_text(place, max_length=120) or "Unknown urban location"

    us_aqi = current_aqi.get("us_aqi", 0)
    category_label, _, category_meaning = aqi_category(us_aqi)
    is_manual = bool(current_aqi.get("is_manual", False))

    if is_manual:
        readings_block = (
            f"- US AQI (manual entry): {us_aqi} ({category_label} — {category_meaning})\n"
            "- Detailed pollutant breakdown: unavailable (live sensor feed offline)"
        )
    else:
        readings_block = (
            f"- US AQI: {us_aqi} ({category_label} — {category_meaning})\n"
            f"- PM2.5: {current_aqi.get('pm2_5', 'N/A')} ug/m3\n"
            f"- PM10: {current_aqi.get('pm10', 'N/A')} ug/m3\n"
            f"- Nitrogen Dioxide (NO2): {current_aqi.get('nitrogen_dioxide', 'N/A')} ug/m3\n"
            f"- Carbon Monoxide (CO): {current_aqi.get('carbon_monoxide', 'N/A')} ug/m3"
        )

    if forecast and forecast.get("cleanest_hours") and forecast.get("worst_hours"):
        cleanest_str = ", ".join(
            f"{item['hour_label']} (AQI {item['us_aqi']})"
            for item in forecast["cleanest_hours"]
        )
        worst_str = ", ".join(
            f"{item['hour_label']} (AQI {item['us_aqi']})"
            for item in forecast["worst_hours"]
        )
        forecast_block = (
            f"- 3 cleanest hours in next 24h: {cleanest_str}\n"
            f"- 3 worst hours in next 24h: {worst_str}"
        )
    else:
        forecast_block = "- Hourly forecast: unavailable (manual AQI fallback active)"

    children_desc = (
        f"Yes ({sanitize_text(profile.get('child_age_band') or 'age unspecified', 60)})"
        if profile.get("has_children")
        else "No"
    )
    elderly_desc = "Yes" if profile.get("has_elderly") else "No"
    medical_desc = "Yes" if profile.get("has_respiratory_or_heart") else "No"

    commute_mode = sanitize_text(profile.get("commute_mode") or "public transit", 60)
    home_type = sanitize_text(profile.get("home_type") or "apartment", 60)
    has_purifier = "Yes" if profile.get("has_air_purifier") else "No"
    windows_seal = sanitize_text(profile.get("windows_seal") or "good", 40)
    cooking_fuel = sanitize_text(profile.get("cooking_fuel") or "LPG", 60)
    heating = sanitize_text(profile.get("heating") or "none", 60)
    language = sanitize_text(profile.get("language") or "English", 30)

    return f"""Location: {clean_place}

Current Air Quality Readings:
{readings_block}

Today's 24-Hour Outlook:
{forecast_block}

Household Profile:
- Children at home: {children_desc}
- Elderly household members: {elderly_desc}
- Asthma, respiratory, or heart conditions: {medical_desc}
- Primary commute mode: {commute_mode}
- Home type: {home_type}
- Has air purifier: {has_purifier}
- Window sealing condition: {windows_seal}
- Cooking fuel: {cooking_fuel}
- Home heating: {heating}
- Requested response language: {language}

Generate a personalized, low-emission daily action plan in {language}. Respond ONLY with valid JSON matching the required schema."""


def generate_plan(
    place: str,
    current_aqi: dict[str, Any],
    forecast: dict[str, Any] | None,
    profile: dict[str, Any],
    client: Any | None = None,
) -> dict[str, Any]:
    """Call Gemini to produce a validated structured air quality plan (with one retry + raw fallback)."""
    genai_client = _get_client(client)
    is_live = client is None
    model_name = _resolve_initial_model(use_cached=is_live)
    user_prompt = build_user_prompt(place, current_aqi, forecast, profile)

    raw_text, used_model = _call_gemini(
        client=genai_client,
        model_name=model_name,
        contents=user_prompt,
        system_instruction=SYSTEM_PROMPT,
        response_mime_type="application/json",
        remember_model=is_live,
    )

    last_raw = raw_text
    for attempt in range(2):
        try:
            parsed = _extract_json_object(last_raw)
            is_valid, validation_errors = _validate_plan(parsed)
            if is_valid:
                return {
                    "is_fallback_raw": False,
                    "plan": _normalize_plan(parsed),
                    "raw_text": last_raw,
                    "model_used": used_model,
                }
            retry_reason = "; ".join(validation_errors)
        except (json.JSONDecodeError, ValueError):
            retry_reason = "Response was not valid JSON matching the schema."

        if attempt == 0:
            retry_prompt = (
                f"{user_prompt}\n\n"
                f"IMPORTANT CORRECTION: Your previous output failed validation ({retry_reason}). "
                "Return ONLY valid JSON matching the exact schema, with no markdown fences, "
                "and include a non-empty 'impact_explanations' array explaining the direct pollutant "
                "or exposure impact for your key recommendations."
            )
            last_raw, used_model = _call_gemini(
                client=genai_client,
                model_name=used_model,
                contents=retry_prompt,
                system_instruction=SYSTEM_PROMPT,
                response_mime_type="application/json",
            )

    return {
        "is_fallback_raw": True,
        "plan": None,
        "raw_text": last_raw,
        "model_used": used_model,
    }


def answer_followup(
    question: str,
    place: str,
    current_aqi: dict[str, Any],
    forecast: dict[str, Any] | None,
    profile: dict[str, Any],
    plan_result: dict[str, Any] | None = None,
    history: list[dict[str, str]] | None = None,
    client: Any | None = None,
) -> str:
    """Answer a user's follow-up question in context of their location, AQI, profile, and plan."""
    clean_question = sanitize_text(question, max_length=400)
    if not clean_question:
        raise AdvisorError("Please enter a question about your air quality or daily routine.")

    genai_client = _get_client(client)
    is_live = client is None
    model_name = _resolve_initial_model(use_cached=is_live)

    context_summary = build_user_prompt(place, current_aqi, forecast, profile)
    language = sanitize_text(profile.get("language") or "English", 30)

    plan_snippet = ""
    if plan_result:
        if plan_result.get("plan"):
            plan_snippet = json.dumps(plan_result["plan"], ensure_ascii=False)[:2500]
        elif plan_result.get("raw_text"):
            plan_snippet = sanitize_text(plan_result["raw_text"], max_length=1500)

    history_lines: list[str] = []
    if history:
        for turn in history[-6:]:
            role = sanitize_text(turn.get("role", "user"), 20)
            content = sanitize_text(turn.get("content", ""), 300)
            if content:
                history_lines.append(f"{role.capitalize()}: {content}")

    history_block = "\n".join(history_lines) if history_lines else "None yet."

    prompt = f"""Context:
{context_summary}

Current Plan Summary:
{plan_snippet or 'No plan generated yet.'}

Recent Conversation:
{history_block}

User Follow-Up Question (answer in {language}):
{clean_question}"""

    answer, _ = _call_gemini(
        client=genai_client,
        model_name=model_name,
        contents=prompt,
        system_instruction=FOLLOWUP_SYSTEM_PROMPT,
        response_mime_type=None,
        remember_model=is_live,
    )
    cleaned_answer = (answer or "").strip()
    if not cleaned_answer:
        raise AdvisorError("Gemini returned an empty reply. Please try rephrasing your question.")
    return cleaned_answer
