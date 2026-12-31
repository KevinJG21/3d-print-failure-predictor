"""Optional Gemini image analysis for the 3D Print Failure Predictor.

The user uploads a picture of their 3D model. Gemini looks at the geometry and
returns structured JSON (overhangs, complexity, best orientation, ...). We then
use that to refine the settings that go into the Random Forest model.
The ML model itself is never changed.
"""
import logging
import os
from typing import Literal, Optional

from google import genai
from google.genai import types
from pydantic import BaseModel

logger = logging.getLogger(__name__)

GEMINI_MODEL = "gemini-2.5-flash"

PROMPT = """You are an expert in FDM 3D printing on a Bambu Lab A1 Mini.
Look at this picture of a 3D model and judge how hard it is to print.
Return:
- orientation: the best way to place it on the bed (flat, angled or vertical)
- needs_supports: true if it has overhangs or bridges that need support material
- overhang_severity: none, mild or severe
- model_complexity: simple, moderate or complex
- tall_thin_features: true if it has tall, thin parts that could wobble or snap
- rationale: one or two sentences explaining what you saw"""


# The JSON shape we ask Gemini for. Pydantic rejects anything that doesn't match,
# e.g. orientation="sideways" or a missing field.
class ImageAnalysis(BaseModel):
    """How printable the 3D model in the image looks."""

    orientation: Literal["flat", "angled", "vertical"]
    needs_supports: bool
    overhang_severity: Literal["none", "mild", "severe"]
    model_complexity: Literal["simple", "moderate", "complex"]
    tall_thin_features: bool
    rationale: str


def analyze_model_image(image_bytes, mime_type, api_key=None) -> Optional[ImageAnalysis]:
    """Send the image to Gemini. Returns an ImageAnalysis, or None if anything goes wrong."""
    api_key = api_key or os.environ.get("GEMINI_API_KEY")
    if not api_key:
        logger.warning("No GEMINI_API_KEY set, skipping image analysis")
        return None

    try:
        client = genai.Client(api_key=api_key)
        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=[types.Part.from_bytes(data=image_bytes, mime_type=mime_type), PROMPT],
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=ImageAnalysis,
            ),
        )
        # Validate the JSON ourselves so bad output never reaches the app
        return ImageAnalysis.model_validate_json(response.text)
    except Exception as e:  # network error, bad key, malformed JSON, ...
        logger.warning("Gemini image analysis failed: %s", e)
        return None


def merge_with_settings(analysis: ImageAnalysis, settings: dict):
    """Combine what Gemini saw with the user's slicer settings.

    Returns (adjusted_settings, notes). Complexity describes the model itself,
    so the image wins. Orientation and supports are the user's choice, so we
    only warn when they disagree with the image.
    """
    adjusted = dict(settings)
    notes = []

    if analysis.model_complexity != settings["model_complexity"]:
        adjusted["model_complexity"] = analysis.model_complexity
        notes.append(
            f"🖼️ The image looks **{analysis.model_complexity}** (you picked "
            f"{settings['model_complexity']}), so the image-informed prediction uses "
            f"{analysis.model_complexity}."
        )

    risky_overhangs = analysis.needs_supports or analysis.overhang_severity == "severe"
    if risky_overhangs and settings["supports"] == "no":
        notes.append(
            f"⚠️ The image shows overhangs that need supports (severity: "
            f"{analysis.overhang_severity}) but supports are off. Consider enabling them."
        )
    elif analysis.overhang_severity == "none" and not analysis.needs_supports and settings["supports"] == "yes":
        notes.append("💡 No real overhangs in the image. You could try printing without supports.")

    if analysis.orientation != settings["orientation"]:
        notes.append(
            f"💡 Gemini suggests printing **{analysis.orientation}** instead of "
            f"{settings['orientation']}."
        )

    if analysis.tall_thin_features:
        notes.append("⚠️ Tall, thin features spotted. Add a brim and keep the speed moderate so they don't wobble or snap.")

    if not notes:
        notes.append("✅ The image agrees with your settings.")

    return adjusted, notes
