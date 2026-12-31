"""Tests for vision.py. Gemini is mocked, so these run offline with no API key."""
import json
from types import SimpleNamespace

import pytest

import vision
from vision import ImageAnalysis, analyze_model_image, merge_with_settings

GOOD_RESPONSE = {
    "orientation": "flat",
    "needs_supports": True,
    "overhang_severity": "severe",
    "model_complexity": "complex",
    "tall_thin_features": False,
    "rationale": "Large unsupported arch on the left side.",
}

FAKE_IMAGE = b"\x89PNG fake image bytes"


class FakeClient:
    """Stands in for genai.Client and records what we sent to Gemini."""

    def __init__(self, reply_text=None, error=None):
        self.reply_text = reply_text
        self.error = error
        self.calls = []
        self.models = self  # so client.models.generate_content(...) works

    def generate_content(self, **kwargs):
        self.calls.append(kwargs)
        if self.error:
            raise self.error
        return SimpleNamespace(text=self.reply_text)


def use_fake_client(monkeypatch, fake):
    monkeypatch.setattr(vision.genai, "Client", lambda api_key: fake)


# ── analyze_model_image ──────────────────────────────────────────────────────
def test_valid_json_is_parsed(monkeypatch):
    fake = FakeClient(reply_text=json.dumps(GOOD_RESPONSE))
    use_fake_client(monkeypatch, fake)

    result = analyze_model_image(FAKE_IMAGE, "image/png", api_key="test-key")

    assert isinstance(result, ImageAnalysis)
    assert result.model_complexity == "complex"
    assert result.overhang_severity == "severe"
    assert result.needs_supports is True

    # We asked the right model for structured JSON
    sent = fake.calls[0]
    assert sent["model"] == "gemini-2.5-flash"
    assert sent["config"].response_mime_type == "application/json"
    assert sent["config"].response_schema is ImageAnalysis


def test_key_is_read_from_env(monkeypatch):
    seen_keys = []
    fake = FakeClient(reply_text=json.dumps(GOOD_RESPONSE))
    monkeypatch.setattr(vision.genai, "Client", lambda api_key: seen_keys.append(api_key) or fake)
    monkeypatch.setenv("GEMINI_API_KEY", "env-key")

    assert analyze_model_image(FAKE_IMAGE, "image/png") is not None
    assert seen_keys == ["env-key"]


def test_no_api_key_returns_none_without_calling_gemini(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    fake = FakeClient(reply_text=json.dumps(GOOD_RESPONSE))
    use_fake_client(monkeypatch, fake)

    assert analyze_model_image(FAKE_IMAGE, "image/png") is None
    assert fake.calls == []


@pytest.mark.parametrize("bad_reply", [
    "not json at all",
    json.dumps({**GOOD_RESPONSE, "orientation": "sideways"}),  # not an allowed value
    json.dumps({"orientation": "flat"}),                       # missing fields
    None,                                                      # empty / blocked response
], ids=["not-json", "bad-value", "missing-fields", "empty"])
def test_malformed_output_returns_none(monkeypatch, caplog, bad_reply):
    use_fake_client(monkeypatch, FakeClient(reply_text=bad_reply))

    assert analyze_model_image(FAKE_IMAGE, "image/png", api_key="test-key") is None
    assert "Gemini image analysis failed" in caplog.text


def test_api_error_returns_none(monkeypatch, caplog):
    use_fake_client(monkeypatch, FakeClient(error=RuntimeError("quota exceeded")))

    assert analyze_model_image(FAKE_IMAGE, "image/png", api_key="test-key") is None
    assert "quota exceeded" in caplog.text


# ── merge_with_settings ──────────────────────────────────────────────────────
def make_settings(**overrides):
    settings = {
        "material": "PLA", "orientation": "flat", "supports": "yes",
        "model_complexity": "moderate", "infill_pct": 20, "layer_height": 0.20,
        "print_speed": 150, "nozzle_temp": 210, "bed_temp": 55,
    }
    settings.update(overrides)
    return settings


def make_analysis(**overrides):
    return ImageAnalysis(**{**GOOD_RESPONSE, **overrides})


def test_image_overrides_complexity_without_touching_input():
    settings = make_settings(model_complexity="simple")
    adjusted, notes = merge_with_settings(make_analysis(model_complexity="complex"), settings)

    assert adjusted["model_complexity"] == "complex"
    assert settings["model_complexity"] == "simple"  # original dict unchanged
    assert any("complex" in n for n in notes)


def test_warns_when_overhangs_but_supports_off():
    settings = make_settings(supports="no")
    adjusted, notes = merge_with_settings(make_analysis(overhang_severity="severe"), settings)

    assert adjusted["supports"] == "no"  # user's choice is kept, only a warning
    assert any("supports are off" in n for n in notes)


def test_suggests_different_orientation():
    settings = make_settings(orientation="vertical")
    adjusted, notes = merge_with_settings(make_analysis(orientation="flat"), settings)

    assert adjusted["orientation"] == "vertical"
    assert any("**flat**" in n for n in notes)


def test_tall_thin_features_warning():
    _, notes = merge_with_settings(make_analysis(tall_thin_features=True), make_settings(model_complexity="complex"))
    assert any("Tall, thin" in n for n in notes)


def test_no_supports_needed_hint():
    analysis = make_analysis(needs_supports=False, overhang_severity="none", model_complexity="moderate")
    _, notes = merge_with_settings(analysis, make_settings(supports="yes"))
    assert any("without supports" in n for n in notes)


def test_agreement_changes_nothing():
    settings = make_settings(model_complexity="complex", supports="yes", orientation="flat")
    adjusted, notes = merge_with_settings(make_analysis(), settings)

    assert adjusted == settings
    assert notes == ["✅ The image agrees with your settings."]
