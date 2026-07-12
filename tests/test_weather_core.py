"""Regression tests for hermes_mpm.weather_core location extraction.

Runnable two ways:
    PYTHONPATH=src python3 tests/test_weather_core.py     # standalone
    pytest tests/test_weather_core.py                     # if pytest installed

Guards the "weather at home -> Homyel, Belarus" bug (2026-07-04): the phrase
"home"/"here"/etc. must NOT be treated as a geocodable place; it means the
user's default location (Woodstock, IL).
"""

from hermes_mpm import weather_core as w


def test_home_aliases_return_none():
    for phrase in [
        "what's the weather at home",
        "weather at home",
        "temp at my house right now",
        "forecast for my location",
        "weather at the house tomorrow",
    ]:
        assert w.extract_location(phrase) is None, phrase


def test_real_places_still_extracted():
    assert w.extract_location("weather in Chicago") == "Chicago"
    assert w.extract_location("forecast for Woodstock IL") == "Woodstock IL"
    assert w.extract_location("temperature in New York today") == "New York"


def test_no_location_returns_none():
    assert w.extract_location("what's the weather") is None
    assert w.extract_location("is it raining here") is None


def test_home_resolves_to_default_location():
    # End-to-end intent: an unresolved location must fall back to Woodstock.
    loc = w.extract_location("weather at home")
    assert loc is None
    assert (w.DEFAULT_LAT, w.DEFAULT_LON) == (42.3147, -88.4487)


def test_answer_weather_explicit_home_never_geocoded(monkeypatch=None):
    # The live path passes explicit_location="home" (from the /weather rewrite).
    # answer_weather MUST default to Woodstock and never geocode "home".
    geocoded = []
    orig_geocode = w.geocode
    orig_fetch = w.fetch_forecast
    orig_fmt = w.format_weather
    try:
        w.geocode = lambda p: (geocoded.append(p) or (0.0, 0.0, "STUB " + p))
        w.fetch_forecast = lambda lat, lon: {"current": {"temperature_2m": 1}, "daily": {}}
        w.format_weather = lambda label, data: "LABEL=" + label
        out_home = w.answer_weather(text="home", explicit_location="home")
        out_city = w.answer_weather(text="x", explicit_location="Chicago")
    finally:
        w.geocode, w.fetch_forecast, w.format_weather = orig_geocode, orig_fetch, orig_fmt
    assert "home" not in geocoded, f"home was geocoded: {geocoded}"
    assert out_home == "LABEL=" + w.DEFAULT_LOCATION_NAME
    assert out_city == "LABEL=STUB Chicago"


def test_intent_rewrite_drops_home():
    from hermes_mpm import intent
    assert intent.match_intent("what's the weather at home") == {
        "action": "rewrite",
        "text": "/weather",
    }
    assert intent.match_intent("weather in Chicago") == {
        "action": "rewrite",
        "text": "/weather Chicago",
    }
    assert intent.extract_location("weather at home") is None


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"PASS  {name}")
    print("ALL PASS")
