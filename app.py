import os
import sys
import pandas as pd
import streamlit as st

# Allow importing modules from src/
sys.path.append(os.path.join(os.path.dirname(__file__), "src"))
from wsm_engine import PRESET_PERSONAS, recommend_resources
from llm_persona import infer_persona_from_prompt

st.set_page_config(page_title="IntelliPrep | AI Study Recommender", page_icon="🎓", layout="wide")

@st.cache_data
def load_data():
    return pd.read_csv("data/study_resources_norm.csv")

df = load_data()

# --- Header ---
st.title("🎓 IntelliPrep: Persona-Driven Adaptive Study Recommender")
st.caption("Samsung Innovation Campus AI Capstone • Hybrid LLM Persona Inference + Weighted Sum Model (WSM)")

# --- Sidebar Controls ---
with st.sidebar:
    st.header("⚙️ Study Filters & Settings")
    subjects = ["All"] + sorted(df["subject"].unique().tolist())
    selected_subject = st.selectbox("Select Subject", subjects)
    max_time = st.slider("Max Available Time per Resource (mins)", min_value=10, max_value=180, value=120, step=10)
    top_k = st.slider("Number of Recommendations (Top-K)", min_value=3, max_value=10, value=5)

    st.divider()
    api_key_input = st.text_input(
        "Gemini API Key (Optional)",
        type="password",
        value=os.environ.get("GEMINI_API_KEY", ""),
        help="Enter your free Google AI Studio key for live LLM weight extraction. Leave blank to use the built-in offline engine."
    )

# --- Mode Selection ---
mode = st.radio(
    "Choose Recommendation Mode:",
    ["🤖 Custom AI Prompt (Gemini Persona Inference)", "📋 Preset Student Archetype"],
    horizontal=True
)

weights_to_use = None
persona_title = ""
advice_text = ""
engine_source = ""

if mode.startswith("🤖"):
    user_query = st.text_area(
        "Describe your exam situation, time left, and study goal:",
        value="My Operating Systems exam is tomorrow morning, I only have 2 hours left, and I want high-frequency topics to pass.",
        height=90
    )
    if st.button("🚀 Generate Personalized Study Plan", type="primary"):
        with st.spinner("Analyzing study profile and scoring resources..."):
            result = infer_persona_from_prompt(user_query, api_key=api_key_input)
            st.session_state["ai_result"] = result

    if "ai_result" in st.session_state:
        res = st.session_state["ai_result"]
        persona_title = res["persona_name"]
        weights_to_use = res["weights"]
        advice_text = res["study_advice"]
        engine_source = res["source"]
else:
    preset_choice = st.selectbox("Select a Student Persona:", list(PRESET_PERSONAS.keys()))
    persona_title = preset_choice
    weights_to_use = PRESET_PERSONAS[preset_choice]["weights"]
    advice_text = PRESET_PERSONAS[preset_choice]["description"]
    engine_source = "Static Persona Weight Dictionary"

# --- Display Results ---
if weights_to_use:
    st.divider()
    col1, col2 = st.columns([1.3, 1])

    with col1:
        st.subheader(f"Detected Profile: {persona_title}")
        st.info(f"**Strategy:** {advice_text}\n\n*Engine: {engine_source}*")

    with col2:
        st.subheader("Feature Priority Weights")
        weight_labels = {
            "Exam Frequency": weights_to_use.get("exam_frequency_norm", 0),
            "Short Duration": weights_to_use.get("time_inv_norm", 0),
            "Beginner Friendly": weights_to_use.get("difficulty_inv_norm", 0),
            "Advanced Depth": weights_to_use.get("difficulty_norm", 0),
            "High Rating": weights_to_use.get("rating_norm", 0),
        }
        weight_df = pd.DataFrame(list(weight_labels.items()), columns=["Feature", "Weight"]).set_index("Feature")
        st.bar_chart(weight_df, height=200)

    recommendations = recommend_resources(
        df,
        weights=weights_to_use,
        subject=selected_subject,
        max_time=max_time,
        top_k=top_k
    )

    st.subheader(f"🏆 Top-{top_k} Ranked Study Resources")
    if recommendations.empty:
        st.warning("No resources matched your strict time/subject filters. Try increasing the max study time slider.")
    else:
        display_df = recommendations[[
            "resource_id", "title", "subject", "type", "exam_frequency", "est_time_clean", "difficulty", "user_rating", "match_score"
        ]].copy()
        display_df.insert(0, "Rank", range(1, len(display_df) + 1))
        display_df.columns = [
            "Rank", "ID", "Resource Title", "Subject", "Format",
            "Exam Freq (1-10)", "Time (Mins)", "Difficulty (1-5)", "Rating", "Match Score (/100)"
        ]
        st.dataframe(display_df, use_container_width=True, hide_index=True)
