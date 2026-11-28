"""Streamlit UI for the Urban Air Quality Assistant."""

from __future__ import annotations

import html
from typing import Any

import streamlit as st
from dotenv import load_dotenv

from core.advisor import AdvisorError, answer_followup, generate_plan
from core.air_data import (
    AirDataError,
    aqi_category,
    geocode,
    get_current_aqi,
    get_hourly_forecast,
)
from core.prompts import PERSONA_TEMPLATES, sanitize_text

load_dotenv()

st.set_page_config(
    page_title="Urban Air Quality Assistant",
    page_icon="🌫️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.25rem;
        padding-bottom: 2rem;
        max-width: 1080px;
    }
    .aqi-card {
        border-radius: 14px;
        padding: 1.1rem 1.25rem;
        color: #ffffff;
        margin-bottom: 0.75rem;
        box-shadow: 0 4px 14px rgba(0, 0, 0, 0.12);
    }
    .aqi-number {
        font-size: 2.8rem;
        font-weight: 800;
        line-height: 1.05;
    }
    .aqi-label {
        font-size: 1.25rem;
        font-weight: 700;
        margin-top: 0.25rem;
    }
    .aqi-sub {
        font-size: 1rem;
        opacity: 0.95;
        margin-top: 0.35rem;
    }
    .info-card {
        border: 1px solid rgba(128, 128, 128, 0.28);
        border-radius: 12px;
        padding: 0.9rem 1rem;
        margin-bottom: 0.75rem;
        background-color: rgba(128, 128, 128, 0.06);
    }
    .badge {
        display: inline-block;
        padding: 0.15rem 0.55rem;
        border-radius: 999px;
        font-size: 0.85rem;
        font-weight: 600;
        background-color: rgba(128, 128, 128, 0.16);
        margin-right: 0.35rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(ttl=600, show_spinner=False)
def cached_geocode(city: str) -> tuple[float, float, str]:
    """Cached geocoding lookup (10 minutes)."""
    return geocode(city)


@st.cache_data(ttl=600, show_spinner=False)
def cached_current_aqi(lat: float, lon: float) -> dict[str, Any]:
    """Cached current AQI lookup (10 minutes)."""
    return get_current_aqi(lat, lon)


@st.cache_data(ttl=600, show_spinner=False)
def cached_hourly_forecast(lat: float, lon: float) -> dict[str, Any]:
    """Cached 24-hour and multi-day forecast lookup (10 minutes)."""
    return get_hourly_forecast(lat, lon)


def _init_session_state() -> None:
    defaults: dict[str, Any] = {
        "air_context": None,
        "air_error": None,
        "manual_mode": False,
        "plan_result": None,
        "plan_error": None,
        "chat_history": [],
        "active_profile": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _render_aqi_card(place: str, current_aqi: dict[str, Any]) -> None:
    us_aqi = current_aqi.get("us_aqi", 0)
    label, color, meaning = aqi_category(us_aqi)
    safe_place = html.escape(place)
    safe_label = html.escape(label)
    safe_meaning = html.escape(meaning)
    source_note = " (Manual AQI)" if current_aqi.get("is_manual") else ""

    st.markdown(
        f"""
        <div class="aqi-card" style="background: linear-gradient(135deg, {color}, {color}dd);">
            <div style="font-size: 0.95rem; font-weight: 600; opacity: 0.95;">{safe_place}{source_note}</div>
            <div class="aqi-number">{int(us_aqi)} <span style="font-size: 1rem; font-weight: 600;">US AQI</span></div>
            <div class="aqi-label">{safe_label}</div>
            <div class="aqi-sub">{safe_meaning}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not current_aqi.get("is_manual"):
        p_cols = st.columns(4)
        metrics = [
            ("PM2.5", current_aqi.get("pm2_5"), "ug/m3"),
            ("PM10", current_aqi.get("pm10"), "ug/m3"),
            ("NO2", current_aqi.get("nitrogen_dioxide"), "ug/m3"),
            ("CO", current_aqi.get("carbon_monoxide"), "ug/m3"),
        ]
        for col, (name, val, unit) in zip(p_cols, metrics):
            display_val = f"{val:.1f} {unit}" if isinstance(val, (int, float)) else "N/A"
            col.metric(name, display_val)


def _render_best_time_card(forecast: dict[str, Any] | None) -> None:
    st.markdown("#### Best time to go out")
    if not forecast or not forecast.get("cleanest_hours"):
        st.info(
            "Hourly forecast is unavailable in manual AQI mode. Prefer midday hours when sunlight helps disperse surface smog, and avoid early morning and late evening peaks."
        )
        return

    clean_items = forecast.get("cleanest_hours", [])
    worst_items = forecast.get("worst_hours", [])

    clean_lines = " • ".join(
        f"**{item['hour_label']}** (AQI {item['us_aqi']})" for item in clean_items
    )
    worst_lines = " • ".join(
        f"**{item['hour_label']}** (AQI {item['us_aqi']})" for item in worst_items
    )

    st.success(f"**3 cleanest hours (next 24h):** {clean_lines}")
    st.warning(f"**3 worst hours to avoid:** {worst_lines}")


def _render_action_cards(items: list[dict[str, Any]], badge_key: str, badge_prefix: str) -> None:
    if not items:
        st.write("No specific actions listed for this section.")
        return
    for item in items:
        action = html.escape(str(item.get("action") or ""))
        why = html.escape(str(item.get("why") or ""))
        badge_val = html.escape(str(item.get(badge_key) or "low"))
        st.markdown(
            f"""
            <div class="info-card">
                <div style="font-weight: 700; font-size: 1.02rem; margin-bottom: 0.3rem;">{action}</div>
                <div style="margin-bottom: 0.4rem;">{why}</div>
                <span class="badge">{badge_prefix}: {badge_val}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )


def _build_community_summary(
    place: str, current_aqi: dict[str, Any], forecast: dict[str, Any] | None, plan: dict[str, Any]
) -> str:
    us_aqi = current_aqi.get("us_aqi", 0)
    label, _, _ = aqi_category(us_aqi)
    clean_str = (
        ", ".join(f"{h['hour_label']} (AQI {h['us_aqi']})" for h in forecast["cleanest_hours"])
        if forecast and forecast.get("cleanest_hours")
        else "Midday hours (check local readings)"
    )
    top_impacts = plan.get("impact_explanations", [])[:3]
    bullets = "\n".join(
        f"- {item.get('choice', '')}: {item.get('how_it_helps', '')} (Est: {item.get('estimated_effect', '')})"
        for item in top_impacts
    )
    return (
        f"Air Quality Update - {place}\n"
        f"Current US AQI: {us_aqi} ({label})\n"
        f"Best outdoor window: {clean_str}\n"
        f"Key protective & low-emission steps:\n{bullets}\n"
        f"Note: General guidance, not medical advice. Data: Open-Meteo."
    )


def _render_plan_tabs(
    place: str,
    current_aqi: dict[str, Any],
    forecast: dict[str, Any] | None,
    plan_result: dict[str, Any],
) -> None:
    if plan_result.get("is_fallback_raw"):
        st.warning(
            "Structured formatting was unavailable for this response, so the advisor's plain guidance is shown below."
        )
        st.markdown(plan_result.get("raw_text") or "")
        return

    plan = plan_result.get("plan") or {}
    tabs = st.tabs(
        [
            "Today's risk",
            "Daily routine",
            "Indoor air",
            "Sustainable switches",
            "Why it works",
        ]
    )

    with tabs[0]:
        risk = plan.get("risk_summary") or {}
        st.subheader(f"Risk level: {risk.get('level', 'Unknown')}")
        st.write(risk.get("plain_language", ""))
        at_risk = risk.get("most_at_risk") or []
        if at_risk:
            st.markdown("**Most at risk in your household:** " + ", ".join(at_risk))
        if plan.get("health_note"):
            st.info(f"**Health note:** {plan['health_note']}")

        if forecast and forecast.get("daily_outlook"):
            st.markdown("#### Multi-day outlook")
            outlook_cols = st.columns(min(len(forecast["daily_outlook"]), 5))
            for col, day in zip(outlook_cols, forecast["daily_outlook"]):
                col.markdown(
                    f"""
                    <div class="info-card" style="border-left: 5px solid {day['color']};">
                        <div style="font-weight: 700;">{html.escape(day['date'])}</div>
                        <div>Avg AQI: <strong>{day['avg_aqi']}</strong></div>
                        <div>Peak: {day['peak_aqi']}</div>
                        <div style="font-size: 0.85rem;">{html.escape(day['category'])}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    with tabs[1]:
        routine = plan.get("daily_routine") or {}
        st.markdown("### Morning")
        _render_action_cards(routine.get("morning") or [], "effort", "Effort")
        st.markdown("### Commute")
        _render_action_cards(routine.get("commute") or [], "effort", "Effort")
        st.markdown("### Evening")
        _render_action_cards(routine.get("evening") or [], "effort", "Effort")

    with tabs[2]:
        st.markdown("### Practical indoor air quality hacks")
        _render_action_cards(plan.get("indoor_hacks") or [], "cost", "Cost")

    with tabs[3]:
        st.markdown("### Sustainable low-emission switches")
        alternatives = plan.get("sustainable_alternatives") or []
        if not alternatives:
            st.write("No sustainable switches listed.")
        for item in alternatives:
            cat = html.escape(str(item.get("category") or "other").title())
            action = html.escape(str(item.get("action") or ""))
            why = html.escape(str(item.get("why") or ""))
            cost = html.escape(str(item.get("cost") or "low"))
            benefit = html.escape(str(item.get("long_term_benefit") or ""))
            st.markdown(
                f"""
                <div class="info-card">
                    <span class="badge">{cat}</span>
                    <span class="badge">Cost: {cost}</span>
                    <div style="font-weight: 700; font-size: 1.02rem; margin: 0.4rem 0 0.25rem 0;">{action}</div>
                    <div>{why}</div>
                    <div style="margin-top: 0.35rem; font-size: 0.92rem;"><strong>Long-term benefit:</strong> {benefit}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    with tabs[4]:
        impacts = plan.get("impact_explanations") or []
        if impacts:
            st.markdown("#### Top plan impact (estimates)")
            top_three = impacts[:3]
            t_cols = st.columns(len(top_three))
            for col, imp in zip(t_cols, top_three):
                col.markdown(
                    f"""
                    <div class="info-card">
                        <div style="font-weight: 700;">{html.escape(str(imp.get('choice', '')))}</div>
                        <div style="font-size: 0.92rem; margin-top: 0.25rem;"><strong>Estimate:</strong> {html.escape(str(imp.get('estimated_effect', '')))}</div>
                        <span class="badge" style="margin-top: 0.35rem;">Confidence: {html.escape(str(imp.get('confidence', 'low')))}</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        st.markdown("### Direct impact of each recommended choice")
        for imp in impacts:
            choice = html.escape(str(imp.get("choice") or ""))
            pollutant = html.escape(str(imp.get("pollutant_or_exposure_affected") or ""))
            helps = html.escape(str(imp.get("how_it_helps") or ""))
            est = html.escape(str(imp.get("estimated_effect") or ""))
            conf = html.escape(str(imp.get("confidence") or "low"))
            st.markdown(
                f"""
                <div class="info-card">
                    <div style="font-weight: 700; font-size: 1.02rem;">{choice}</div>
                    <div style="margin-top: 0.25rem;"><strong>Pollutant / exposure affected:</strong> {pollutant}</div>
                    <div style="margin-top: 0.2rem;"><strong>How it helps:</strong> {helps}</div>
                    <div style="margin-top: 0.2rem;"><strong>Estimated effect (estimate):</strong> {est}</div>
                    <span class="badge" style="margin-top: 0.35rem;">Confidence: {conf}</span>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with st.expander("Community mode: shareable neighborhood / school summary"):
            summary_text = _build_community_summary(place, current_aqi, forecast, plan)
            st.code(summary_text, language=None)


def _fetch_live_air_context(city: str) -> tuple[dict[str, Any] | None, str | None]:
    try:
        lat, lon, display_name = cached_geocode(city)
        current = cached_current_aqi(lat, lon)
        forecast = cached_hourly_forecast(lat, lon)
        return {
            "place": display_name,
            "lat": lat,
            "lon": lon,
            "current_aqi": current,
            "forecast": forecast,
        }, None
    except AirDataError as exc:
        return None, str(exc)


def _run_advisor(place: str, current_aqi: dict[str, Any], forecast: dict[str, Any] | None, profile: dict[str, Any]) -> None:
    try:
        plan_result = generate_plan(
            place=place,
            current_aqi=current_aqi,
            forecast=forecast,
            profile=profile,
        )
        st.session_state.plan_result = plan_result
        st.session_state.plan_error = None
        st.session_state.chat_history = []
    except AdvisorError as exc:
        st.session_state.plan_result = None
        st.session_state.plan_error = str(exc)


def main() -> None:
    _init_session_state()

    st.title("Urban Air Quality Assistant")
    st.caption(
        "Personalized low-emission daily routines, indoor air fixes, and clear impact guidance for severe winter smog."
    )

    with st.sidebar:
        st.header("Your Household Profile")

        preset_options = {"Custom": None}
        for key, tpl in PERSONA_TEMPLATES.items():
            preset_options[tpl["label"]] = key
        selected_preset_label = st.selectbox("Quick persona preset (optional)", list(preset_options.keys()))
        preset = PERSONA_TEMPLATES.get(preset_options[selected_preset_label] or "", {})

        city = st.text_input("City or area", value=preset.get("city", "Delhi"), max_chars=100)

        st.markdown("**Household members**")
        has_children = st.checkbox("Children at home", value=bool(preset.get("has_children", False)))
        age_bands = [
            "Infant / Toddler (0-3 yrs)",
            "School age (4-12 yrs)",
            "Teen (13-17 yrs)",
        ]
        child_age_band = "None"
        if has_children:
            default_age = preset.get("child_age_band", age_bands[0])
            age_idx = age_bands.index(default_age) if default_age in age_bands else 0
            child_age_band = st.selectbox("Child age band", age_bands, index=age_idx)

        has_elderly = st.checkbox("Elderly members", value=bool(preset.get("has_elderly", False)))
        has_respiratory = st.checkbox(
            "Asthma, respiratory, or heart conditions",
            value=bool(preset.get("has_respiratory_or_heart", False)),
        )

        commute_choices = ["walk/cycle", "public transit", "two-wheeler", "car", "work from home"]
        commute_mode = st.selectbox(
            "Commute mode",
            commute_choices,
            index=commute_choices.index(preset.get("commute_mode", "public transit")),
        )

        home_choices = ["apartment", "independent house"]
        home_type = st.selectbox(
            "Home type",
            home_choices,
            index=home_choices.index(preset.get("home_type", "apartment")),
        )
        has_air_purifier = st.checkbox(
            "Has air purifier", value=bool(preset.get("has_air_purifier", False))
        )
        seal_choices = ["good", "leaky"]
        windows_seal = st.selectbox(
            "Windows seal",
            seal_choices,
            index=seal_choices.index(preset.get("windows_seal", "good")),
        )

        cooking_choices = ["LPG", "induction/electric", "biomass (wood/coal/cow-dung)"]
        cooking_fuel = st.selectbox(
            "Cooking fuel",
            cooking_choices,
            index=cooking_choices.index(preset.get("cooking_fuel", "LPG")),
        )

        heating_choices = ["none", "electric heater", "gas heater", "biomass/coal"]
        heating = st.selectbox(
            "Heating",
            heating_choices,
            index=heating_choices.index(preset.get("heating", "none")),
        )

        language_choices = ["English", "Hindi"]
        language = st.radio(
            "Language",
            language_choices,
            index=language_choices.index(preset.get("language", "English")),
            horizontal=True,
        )

        submit_clicked = st.button("Get Air Quality Plan", type="primary", use_container_width=True)

    profile = {
        "city": sanitize_text(city, 100),
        "has_children": has_children,
        "child_age_band": child_age_band,
        "has_elderly": has_elderly,
        "has_respiratory_or_heart": has_respiratory,
        "commute_mode": commute_mode,
        "home_type": home_type,
        "has_air_purifier": has_air_purifier,
        "windows_seal": windows_seal,
        "cooking_fuel": cooking_fuel,
        "heating": heating,
        "language": language,
    }

    if submit_clicked:
        st.session_state.active_profile = profile
        with st.spinner("Checking local air quality and preparing your plan..."):
            air_ctx, air_err = _fetch_live_air_context(profile["city"])
            if air_ctx is not None:
                st.session_state.air_context = air_ctx
                st.session_state.air_error = None
                st.session_state.manual_mode = False
                _run_advisor(
                    place=air_ctx["place"],
                    current_aqi=air_ctx["current_aqi"],
                    forecast=air_ctx["forecast"],
                    profile=profile,
                )
            else:
                st.session_state.air_context = None
                st.session_state.air_error = air_err
                st.session_state.manual_mode = True
                st.session_state.plan_result = None

    if st.session_state.manual_mode:
        st.warning(
            f"Live air quality data could not be loaded ({st.session_state.air_error or 'network unavailable'}). "
            "You can enter a current US AQI value manually below so the assistant can still build your plan."
        )
        m_col1, m_col2 = st.columns([2, 1])
        with m_col1:
            manual_aqi_val = st.number_input(
                "Manual US AQI (0–500)",
                min_value=0,
                max_value=500,
                value=200,
                step=5,
            )
        with m_col2:
            st.write("")
            manual_submit = st.button("Use Manual AQI", use_container_width=True)

        if manual_submit:
            active_profile = st.session_state.active_profile or profile
            manual_place = active_profile["city"] or "Your city"
            manual_current = {"us_aqi": int(manual_aqi_val), "is_manual": True}
            st.session_state.air_context = {
                "place": manual_place,
                "current_aqi": manual_current,
                "forecast": None,
            }
            with st.spinner("Generating plan from manual AQI..."):
                _run_advisor(
                    place=manual_place,
                    current_aqi=manual_current,
                    forecast=None,
                    profile=active_profile,
                )

    air_ctx = st.session_state.air_context
    if air_ctx is None and not st.session_state.manual_mode:
        st.info(
            "Set your city and household details in the sidebar, then click **Get Air Quality Plan** to see today's AQI, cleanest outdoor windows, and personalized guidance."
        )

    if air_ctx is not None:
        _render_aqi_card(air_ctx["place"], air_ctx["current_aqi"])
        _render_best_time_card(air_ctx.get("forecast"))

    if st.session_state.plan_error:
        st.error(st.session_state.plan_error)

    if st.session_state.plan_result and air_ctx is not None:
        _render_plan_tabs(
            place=air_ctx["place"],
            current_aqi=air_ctx["current_aqi"],
            forecast=air_ctx.get("forecast"),
            plan_result=st.session_state.plan_result,
        )

        st.divider()
        st.subheader("Ask about your air today")
        for turn in st.session_state.chat_history:
            with st.chat_message(turn["role"]):
                st.write(turn["content"])

        follow_up = st.chat_input(
            "Ask a follow-up (e.g., Is it safe for my son to play outside at 4 PM?)"
        )
        if follow_up:
            active_profile = st.session_state.active_profile or profile
            st.session_state.chat_history.append({"role": "user", "content": follow_up})
            with st.chat_message("user"):
                st.write(follow_up)

            with st.chat_message("assistant"):
                try:
                    with st.spinner("Thinking..."):
                        reply = answer_followup(
                            question=follow_up,
                            place=air_ctx["place"],
                            current_aqi=air_ctx["current_aqi"],
                            forecast=air_ctx.get("forecast"),
                            profile=active_profile,
                            plan_result=st.session_state.plan_result,
                            history=st.session_state.chat_history[:-1],
                        )
                    st.write(reply)
                    st.session_state.chat_history.append({"role": "assistant", "content": reply})
                except AdvisorError as exc:
                    st.error(str(exc))

    st.divider()
    st.caption("*General guidance, not medical advice; AQI data from Open-Meteo.*")


if __name__ == "__main__":
    main()
