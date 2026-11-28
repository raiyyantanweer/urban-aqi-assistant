# Urban Air Quality Assistant

A GenAI-powered Streamlit assistant that helps families and communities navigate severe winter smog with personalized low-emission daily routines, indoor air quality fixes, sustainable alternatives, and clear explanations of each choice's direct impact.

## Features

- **Live local air quality & 24-hour outlook** via Open-Meteo Geocoding and Air Quality APIs (with automatic manual-AQI fallback if live data is unreachable).
- **Household-tailored guidance** based on location, vulnerable household members (children with age band, elderly, asthma/respiratory/heart conditions), commute mode, home type, purifier availability, window sealing, cooking fuel, and heating.
- **Direct impact explanations** for recommended choices using qualitative or hedged estimates (never fabricated precise statistics).
- **Best time to go out** card highlighting the 3 cleanest and 3 worst hours in the next 24 hours, plus a multi-day outlook.
- **Follow-up chat** ("Ask about your air today") grounded in your location, AQI readings, household profile, and generated plan.
- **English and Hindi** output support, plus **Community mode** for shareable neighborhood/school summaries.

Live URL link - https://urban-aqi-assistant.streamlit.app/
