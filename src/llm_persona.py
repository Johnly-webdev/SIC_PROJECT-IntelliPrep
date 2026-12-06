import os
from pydantic import BaseModel, Field
from google import genai
from wsm_engine import PRESET_PERSONAS, normalize_weights

class PersonaWeightOutput(BaseModel):
    persona_name: str = Field(description="Short, descriptive title for the student's study profile.")
    exam_frequency_norm: float = Field(description="Weight (0.0 to 1.0) for how often the topic appears in past exams.")
    time_inv_norm: float = Field(description="Weight (0.0 to 1.0) favoring shorter study duration.")
    difficulty_inv_norm: float = Field(description="Weight (0.0 to 1.0) favoring easier, beginner-friendly material.")
    difficulty_norm: float = Field(description="Weight (0.0 to 1.0) favoring harder, advanced exam problems.")
    rating_norm: float = Field(description="Weight (0.0 to 1.0) favoring highly rated study resources.")
    study_advice: str = Field(description="Two concise, actionable sentences of exam strategy tailored to the user.")

def _fallback_persona(user_prompt: str) -> dict:
    """Offline fallback if GEMINI_API_KEY is missing or network is unavailable."""
    text = user_prompt.lower()
    if any(k in text for k in ["tomorrow", "tonight", "urgent", "cram", "pass", "last minute", "short time"]):
        preset_key = "Last-Minute Crammer"
    elif any(k in text for k in ["top", "rank", "hard", "advanced", "deep", "master"]):
        preset_key = "Top-Rank Aspirant"
    elif any(k in text for k in ["beginner", "scratch", "basic", "easy", "understand"]):
        preset_key = "Concept Builder (Beginner)"
    else:
        preset_key = "Quick Revision"

    return {
        "persona_name": f"{preset_key} (Offline Fallback)",
        "weights": PRESET_PERSONAS[preset_key]["weights"],
        "study_advice": PRESET_PERSONAS[preset_key]["description"] + " Focus on the top-ranked items first.",
        "source": "Fallback Rule Engine"
    }

def infer_persona_from_prompt(user_prompt: str, api_key: str = None) -> dict:
    """Uses Gemini Structured Outputs to convert a natural-language query into WSM weights."""
    key = api_key or os.environ.get("GEMINI_API_KEY", "").strip()
    if not key:
        return _fallback_persona(user_prompt)

    try:
        client = genai.Client(api_key=key)
        instruction = (
            "You are an academic advisor AI. Analyze the student's situation and assign feature weights "
            "for ranking study resources. Ensure the five numeric weights reflect their priorities and sum to 1.0. "
            "Do not give high weights to both difficulty_inv_norm and difficulty_norm simultaneously.\n\n"
            f"Student request: {user_prompt}"
        )

        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=instruction,
            config={
                "response_mime_type": "application/json",
                "response_schema": PersonaWeightOutput,
                "temperature": 0.2,
            },
        )

        parsed: PersonaWeightOutput = response.parsed
        raw_weights = {
            "exam_frequency_norm": parsed.exam_frequency_norm,
            "time_inv_norm": parsed.time_inv_norm,
            "difficulty_inv_norm": parsed.difficulty_inv_norm,
            "difficulty_norm": parsed.difficulty_norm,
            "rating_norm": parsed.rating_norm,
        }

        return {
            "persona_name": parsed.persona_name,
            "weights": normalize_weights(raw_weights),
            "study_advice": parsed.study_advice,
            "source": "Gemini 2.5 Flash (Structured Output)"
        }
    except Exception as e:
        fallback = _fallback_persona(user_prompt)
        fallback["study_advice"] += f" (API note: {str(e)[:60]})"
        return fallback

if __name__ == "__main__":
    sample_query = "My DBMS exam is tomorrow morning, I only have 2 hours left and just want high-frequency questions to pass."
    result = infer_persona_from_prompt(sample_query)
    print("✅ Persona Output:", result["persona_name"], "| Source:", result["source"])
    print("Weights:", result["weights"])
    print("Advice:", result["study_advice"])
