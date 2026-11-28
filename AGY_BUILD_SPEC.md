# Build Spec: Urban Air Quality Assistant (PromptWars Challenge 6)

> **How to use this file:** open an empty project folder, put this file in it, and tell agy:
> *"Read AGY_BUILD_SPEC.md and build the whole project exactly as specified. Plan first, then implement, then run the verification steps."*

---

## 1. Mission

Build and deploy a **GenAI-powered assistant** that helps families and communities navigate **severe winter smog and urban air pollution**.

The app must:

1. Suggest **low-emission daily routines**
2. Give **indoor air quality hacks**
3. Recommend **sustainable alternatives** (transport, cooking, heating)
4. **Tailor** everything to the user's **location and lifestyle**
5. **Clearly explain the direct impact** of each recommended choice

Treat these five points as the acceptance criteria. Every design decision should serve them.

---

## 2. Tech stack (fixed unless a step below fails)

| Layer | Choice |
|---|---|
| Language | Python 3.11+ |
| UI | Streamlit |
| LLM | Google Gemini via the `google-genai` SDK |
| Air data | Open-Meteo Air Quality API and Geocoding API (free, no key) |
| Deploy | Docker, then Google Cloud Run |

- Read the Gemini key from the `GEMINI_API_KEY` environment variable. **Never hardcode or commit it.**
- Read the model name from `GEMINI_MODEL`. Default to the current Gemini Flash model available to this API key. If the default fails, list available models and pick the newest Flash.
- Before coding, check the challenge page or brief for any mandatory stack or submission rules. If they conflict with this spec, follow the challenge rules and tell me what you changed.

---

## 3. Project structure

```
aqi-assistant/
├── app.py                  # Streamlit UI
├── core/
│   ├── __init__.py
│   ├── air_data.py         # geocoding + AQI fetch + forecast + category mapping
│   ├── advisor.py          # prompt building + Gemini call + parsing
│   └── prompts.py          # SYSTEM_PROMPT and persona templates
├── tests/
│   ├── test_air_data.py
│   └── test_advisor.py
├── requirements.txt
├── Dockerfile
├── .dockerignore
├── .gitignore              # must include .env
├── .env.example            # GEMINI_API_KEY=your_key_here
└── README.md
```

---

## 4. Functional requirements

### 4.1 User inputs (sidebar or top form, keep it short)

- **City / area** (text), geocoded to coordinates
- **Household:** children (with age band), elderly members, anyone with asthma or respiratory or heart conditions (checkboxes)
- **Commute mode:** walk/cycle, public transit, two-wheeler, car, work from home
- **Home:** type (apartment / independent house), has air purifier (yes/no), windows seal (good/leaky)
- **Cooking fuel:** LPG, induction/electric, biomass (wood/coal/cow-dung)
- **Heating:** none, electric heater, gas heater, biomass/coal
- **Language:** English or Hindi

### 4.2 Air data (`core/air_data.py`)

- `geocode(city) -> (lat, lon, display_name)` using `https://geocoding-api.open-meteo.com/v1/search`
- `get_current_aqi(lat, lon)` using `https://air-quality-api.open-meteo.com/v1/air-quality` with `current=us_aqi,pm2_5,pm10,nitrogen_dioxide,carbon_monoxide`
- `get_hourly_forecast(lat, lon)` with `hourly=us_aqi,pm2_5` for the next 24 hours, then compute the **3 cleanest hours** and **3 worst hours** today
- `aqi_category(value) -> (label, color, one_line_meaning)` using standard AQI bands (Good, Moderate, Unhealthy for sensitive groups, Unhealthy, Very unhealthy, Hazardous)
- Timeouts of 10 seconds on every request. Handle network errors, empty geocoding results and missing fields.
- **Fallback:** if live data fails, show a clear notice and let the user type an AQI value manually so the assistant still works.

### 4.3 Advisor (`core/advisor.py`)

- Build one structured user prompt from: place, current readings, cleanest and worst hours, and the household profile.
- Call Gemini with `SYSTEM_PROMPT` as the system instruction, temperature about 0.4.
- Ask the model to return **JSON only**, matching the schema below, and validate it. Strip any code fences before parsing. If parsing fails, retry once, then fall back to showing the raw text.
- Wrap calls in try/except with a friendly error message. No stack traces in the UI.

**Response schema:**

```json
{
  "risk_summary": {
    "level": "string",
    "plain_language": "string",
    "most_at_risk": ["string"]
  },
  "daily_routine": {
    "morning": [{"action": "", "why": "", "effort": "low|medium|high"}],
    "commute": [{"action": "", "why": "", "effort": ""}],
    "evening": [{"action": "", "why": "", "effort": ""}]
  },
  "indoor_hacks": [{"action": "", "why": "", "cost": "free|low|medium"}],
  "sustainable_alternatives": [
    {"category": "transport|cooking|heating|other", "action": "", "why": "", "cost": "", "long_term_benefit": ""}
  ],
  "impact_explanations": [
    {"choice": "", "pollutant_or_exposure_affected": "", "how_it_helps": "", "estimated_effect": "qualitative or hedged range", "confidence": "low|medium|high"}
  ],
  "health_note": "string"
}
```

### 4.4 System prompt (`core/prompts.py`)

Use this as the base and refine it if testing shows weak outputs:

```
You are an urban air quality advisor helping families and communities during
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
```

### 4.5 UI behavior (`app.py`)

- Title, short tagline, and a **big AQI card** with the number, category label and color.
- Tabs or sections: **Today's risk**, **Daily routine**, **Indoor air**, **Sustainable switches**, **Why it works** (the impact explanations).
- A small **"Best time to go out"** card from the hourly forecast.
- **Follow-up chat box** ("Ask about your air today"). Keep the profile, AQI data and previous plan in the context so answers stay personalized. Example: "Is it safe for my son to play outside at 4 PM?"
- Cache API calls with `st.cache_data` (about 10 minutes for air data) to stay fast and save quota.
- Mobile-friendly layout, with no wide tables and no tiny text.
- Footer disclaimer: *general guidance, not medical advice; AQI data from Open-Meteo.*

---

## 5. Quality bar and guardrails

- **Impact explanations are mandatory** in every plan. If the model omits them, retry once with a stricter reminder.
- No fabricated precise statistics anywhere in the UI. Any "exposure reduction" figure must be labeled as an **estimate** and hedged.
- Keep API keys out of logs, UI and git history.
- Input sanitization: limit free-text length and strip control characters before it goes into any prompt.
- Add a short note in the follow-up chat system prompt: stay on topic (air quality, health protection, sustainable living) and politely decline unrelated requests.

---

## 6. Containerization and deployment

**Dockerfile requirements:**

- Base image `python:3.11-slim`
- Install from `requirements.txt` without cache
- Expose and honor the `PORT` env var (Cloud Run sets it; default 8080)
- Run: `streamlit run app.py --server.port=$PORT --server.address=0.0.0.0 --server.headless=true`

**requirements.txt:** `streamlit`, `requests`, `google-genai`, `python-dotenv`, `pytest`

**Deploy commands (put these in README.md, do not run them without my confirmation):**

```bash
gcloud auth login
gcloud config set project <PROJECT_ID>
gcloud run deploy aqi-assistant \
  --source . \
  --region <REGION> \
  --allow-unauthenticated \
  --set-env-vars GEMINI_API_KEY=<KEY>
```

Prefer Secret Manager for the key if time allows, and document how.

---

## 7. Verification (run these before telling me you're done)

1. `pytest` passes. Tests should cover category mapping, forecast best/worst hour logic, JSON parsing and fallback, and handling of an empty geocoding result. Mock all network and Gemini calls in tests.
2. App runs locally with `streamlit run app.py` and loads without errors.
3. **Persona test:** run these three profiles through the advisor and confirm the outputs are meaningfully different, each with impact explanations present:
   - Family with an infant, leaky windows, biomass cooking, two-wheeler commute
   - Remote worker, has a purifier, induction cooking, no heating
   - Elderly couple with respiratory issues, apartment, electric heater, public transit
4. Docker image builds and the container starts and serves on the `PORT` value.
5. The manual-AQI fallback works when the network call is forced to fail.

---

## 8. Stretch goals (only after everything above works)

- Hindi output toggle polished and tested
- "Community mode": a shareable plain-text summary for neighborhood or school WhatsApp groups
- Weekly outlook from the multi-day forecast
- A tiny "plan impact" card summarizing the top 3 actions, clearly labeled as an estimate

---

## 9. Working agreement for agy

- **Plan first:** give me a short implementation plan and file list before writing code.
- Build in this order: `air_data` → `prompts` + `advisor` → tests → `app.py` → Docker → README.
- Ask me before: installing anything outside `requirements.txt`, running deploy commands, or changing the stack.
- At the end, give me: how to run locally, the env vars needed, test results, and anything that is a known limitation.
- Keep code readable, commented where non-obvious, with type hints on public functions.
