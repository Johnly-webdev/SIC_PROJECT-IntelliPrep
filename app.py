import hashlib
import os
import sys

import pandas as pd
import streamlit as st

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
from llm_persona import infer_persona_from_prompt
from rag_engine import (
    ask_syllabus,
    generate_crash_sheet,
    get_important_questions,
    has_indexed_chunks,
)
from subjects import SUBJECTS
from wsm_engine import PRESET_PERSONAS, recommend_resources

st.set_page_config(page_title="IntelliPrep | AI Study Recommender", page_icon="🎓", layout="wide")

DATA_PATH = os.path.join(os.path.dirname(__file__), "data", "study_resources_norm.csv")
WSM_SUBJECT_ALIASES = {
    "DAA": ("DAA", "Design & Analysis of Algorithms", "Data Structures & Algorithms"),
    "CD": ("CD", "Compiler Design"),
    "OS": ("OS", "Operating Systems"),
    "CN": ("CN", "Computer Networks"),
    "SE": ("SE", "Software Engineering"),
    "EE": ("EE", "Engineering Economics"),
}


@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)


def _wsm_subject_value(df: pd.DataFrame, subject_code: str) -> str:
    available_subjects = set(df["subject"].dropna().astype(str))
    for candidate in WSM_SUBJECT_ALIASES[subject_code]:
        if candidate in available_subjects:
            return candidate
    return SUBJECTS[subject_code]


def _show_subject_empty_state(subject_code: str):
    subject_folder = f"data/subjects/{subject_code.lower()}"
    st.info(
        f"No indexed chunks are available for **{subject_code} — {SUBJECTS[subject_code]}** yet. "
        f"Add syllabus PDFs to `{subject_folder}/syllabus/` and past-question PDFs to "
        f"`{subject_folder}/pyqs/`, then run `python -m src.ingest_rag`."
    )


def _show_no_pyq_state(subject_code: str):
    pyq_folder = f"data/subjects/{subject_code.lower()}/pyqs/"
    st.info(
        f"No indexed PYQ chunks are available for **{subject_code} — {SUBJECTS[subject_code]}**. "
        f"Add past-question PDFs to `{pyq_folder}` and run `python -m src.ingest_rag`."
    )


def _render_citations(citations):
    if not citations:
        return
    with st.expander("Sources"):
        for citation in citations:
            st.markdown(
                f"- `{citation['source_file']}` · Year: **{citation['year']}** "
                f"· Type: {citation['doc_type']}"
            )


df = load_data()
api_key_input = ""

st.title("🎓 IntelliPrep")
st.caption("Subject-aware exam preparation: question analysis, grounded RAG, crash sheets, and the original WSM planner.")

with st.sidebar:
    st.header("⚙️ Study Settings")
    selected_subject = st.selectbox(
        "Select Subject",
        list(SUBJECTS),
        format_func=lambda code: f"{code} — {SUBJECTS[code]}",
    )
    max_time = st.slider(
        "Max Available Time per Resource (mins)",
        min_value=10,
        max_value=180,
        value=120,
        step=10,
    )
    top_k = st.slider("Number of Recommendations (Top-K)", min_value=3, max_value=10, value=5)
    st.divider()
    api_key_input = st.text_input(
        "Gemini API Key (Optional)",
        type="password",
        value=os.environ.get("GEMINI_API_KEY", ""),
        help="Used for live Gemini analysis. Leave blank to use GEMINI_API_KEY from the environment.",
    )

rag_api_key = api_key_input.strip() or None
subject_has_chunks = has_indexed_chunks(selected_subject)
tabs = st.tabs(
    [
        "Most Important Questions",
        "Ask the Syllabus (RAG Chat)",
        "Night-Before Crash Sheet",
        "Study Planner (Existing WSM)",
    ]
)

with tabs[0]:
    st.subheader(f"Most Important Questions · {selected_subject}")
    st.caption("Ranked from indexed past-year questions; mark each question done as you revise it.")

    refresh_questions = st.button("Refresh Analysis", type="primary", key="refresh_important_questions")
    questions_state_key = f"important_questions_{selected_subject}"
    question_error_key = f"important_questions_error_{selected_subject}"
    should_analyze = refresh_questions or (
        questions_state_key not in st.session_state
        and question_error_key not in st.session_state
        and subject_has_chunks
    )
    if should_analyze:
        st.session_state.pop(question_error_key, None)
        with st.spinner("Analyzing indexed PYQs..."):
            try:
                st.session_state[questions_state_key] = get_important_questions(
                    selected_subject,
                    force_refresh=refresh_questions,
                    api_key=rag_api_key,
                )
            except ValueError as error:
                st.session_state[question_error_key] = str(error)

    if question_error_key in st.session_state:
        st.warning(st.session_state[question_error_key])
    elif questions_state_key not in st.session_state:
        if subject_has_chunks:
            st.info("Select **Refresh Analysis** to load this subject's ranked questions.")
        else:
            _show_subject_empty_state(selected_subject)
    else:
        important_questions = st.session_state[questions_state_key]
        if not important_questions:
            if subject_has_chunks:
                _show_no_pyq_state(selected_subject)
            else:
                _show_subject_empty_state(selected_subject)
        else:
            for item in important_questions:
                question_hash = hashlib.sha256(
                    f"{selected_subject}:{item['question']}".encode("utf-8")
                ).hexdigest()[:12]
                with st.container(border=True):
                    question_col, done_col = st.columns([5, 1])
                    with question_col:
                        priority = item["priority"]
                        priority_message = {
                            "HIGH": st.error,
                            "MEDIUM": st.warning,
                            "LOW": st.info,
                        }[priority]
                        priority_message(
                            f"{priority} priority · Appeared in {item['frequency']} distinct years"
                        )
                        st.markdown(f"**{item['rank']}. {item['question']}**")
                        st.caption(f"Topic: {item['topic']}")
                        if item["years"]:
                            st.markdown("Years: " + " ".join(f"`{year}`" for year in item["years"]))
                        if item["source_files"]:
                            st.caption("Sources: " + ", ".join(item["source_files"]))
                    with done_col:
                        st.checkbox("Done", key=f"done_{question_hash}")

with tabs[1]:
    st.subheader(f"Ask the Syllabus · {selected_subject}")
    st.caption("Answers are grounded in retrieved syllabus and PYQ excerpts for the selected subject.")

    chat_state_key = f"syllabus_chat_{selected_subject}"
    with st.form(f"syllabus_question_form_{selected_subject}"):
        marks = st.selectbox("Exam marks", [2, 5, 10], index=2)
        question = st.text_area("Question", placeholder="Ask a question from your syllabus...")
        submit_question = st.form_submit_button("Get Grounded Answer", type="primary")

    if submit_question:
        if not question.strip():
            st.warning("Enter a question to get a grounded answer.")
        else:
            with st.spinner("Searching subject materials and preparing an exam-style answer..."):
                result = ask_syllabus(
                    question.strip(),
                    selected_subject,
                    marks=marks,
                    api_key=rag_api_key,
                )
                st.session_state[chat_state_key] = {
                    "question": question.strip(),
                    "marks": marks,
                    "result": result,
                }

    chat_state = st.session_state.get(chat_state_key)
    if chat_state:
        if (
            not subject_has_chunks
            or chat_state["result"]["answer"].startswith("No syllabus or PYQ content is indexed")
        ):
            _show_subject_empty_state(selected_subject)
        st.markdown(f"**Question:** {chat_state['question']} · **{chat_state['marks']} marks**")
        st.markdown(chat_state["result"]["answer"])
        _render_citations(chat_state["result"]["citations"])
    elif not subject_has_chunks:
        _show_subject_empty_state(selected_subject)

with tabs[2]:
    st.subheader(f"Night-Before Crash Sheet · {selected_subject}")
    st.caption("Build a focused revision sheet from this subject's indexed syllabus and PYQs.")

    with st.form(f"crash_sheet_form_{selected_subject}"):
        focus_topic = st.text_input("Optional unit or topic filter", placeholder="e.g. graph algorithms")
        quick_revision = st.toggle(
            "Quick Revision Mode",
            help="Use short bullets and one-line definitions for rapid review.",
        )
        generate_sheet = st.form_submit_button("Generate Crash Sheet", type="primary")

    if generate_sheet:
        with st.spinner("Generating a subject-grounded revision sheet..."):
            result = generate_crash_sheet(
                selected_subject,
                focus_topic=focus_topic.strip() or None,
                api_key=rag_api_key,
                quick_revision=quick_revision,
            )
            st.session_state["crash_sheet_result"] = {
                "subject": selected_subject,
                "focus_topic": focus_topic.strip().casefold(),
                "quick_revision": quick_revision,
                "result": result,
            }

    crash_state = st.session_state.get("crash_sheet_result")
    crash_state_matches = bool(
        crash_state
        and crash_state["subject"] == selected_subject
        and crash_state["focus_topic"] == focus_topic.strip().casefold()
        and crash_state["quick_revision"] == quick_revision
    )
    if crash_state_matches:
        if crash_state["result"]["sheet"].startswith("No syllabus or PYQ content is indexed"):
            _show_subject_empty_state(selected_subject)
        st.markdown(crash_state["result"]["sheet"])
        _render_citations(crash_state["result"]["citations"])
    elif not subject_has_chunks:
        _show_subject_empty_state(selected_subject)

with tabs[3]:
    st.subheader(f"Study Planner · {selected_subject}")
    st.caption("The original persona-driven Weighted Sum Model recommender remains available here.")

    mode = st.radio(
        "Choose Recommendation Mode:",
        ["🤖 Custom AI Prompt (Gemini Persona Inference)", "📋 Preset Student Archetype"],
        horizontal=True,
        key="wsm_recommendation_mode",
    )

    weights_to_use = None
    persona_title = ""
    advice_text = ""
    engine_source = ""

    if mode.startswith("🤖"):
        user_query = st.text_area(
            "Describe your exam situation, time left, and study goal:",
            value=f"My {SUBJECTS[selected_subject]} exam is tomorrow and I need high-frequency topics to revise.",
            height=90,
            key=f"wsm_prompt_{selected_subject}",
        )
        if st.button("🚀 Generate Personalized Study Plan", type="primary"):
            with st.spinner("Analyzing study profile and scoring resources..."):
                result = infer_persona_from_prompt(user_query, api_key=api_key_input)
                st.session_state[f"ai_result_{selected_subject}"] = result

        result_key = f"ai_result_{selected_subject}"
        if result_key in st.session_state:
            result = st.session_state[result_key]
            persona_title = result["persona_name"]
            weights_to_use = result["weights"]
            advice_text = result["study_advice"]
            engine_source = result["source"]
    else:
        preset_choice = st.selectbox("Select a Student Persona:", list(PRESET_PERSONAS))
        persona_title = preset_choice
        weights_to_use = PRESET_PERSONAS[preset_choice]["weights"]
        advice_text = PRESET_PERSONAS[preset_choice]["description"]
        engine_source = "Static Persona Weight Dictionary"

    if weights_to_use:
        col1, col2 = st.columns([1.3, 1])
        with col1:
            st.markdown(f"#### Detected Profile: {persona_title}")
            st.info(f"**Strategy:** {advice_text}\n\n*Engine: {engine_source}*")
        with col2:
            st.markdown("#### Feature Priority Weights")
            weight_labels = {
                "Exam Frequency": weights_to_use.get("exam_frequency_norm", 0),
                "Short Duration": weights_to_use.get("time_inv_norm", 0),
                "Beginner Friendly": weights_to_use.get("difficulty_inv_norm", 0),
                "Advanced Depth": weights_to_use.get("difficulty_norm", 0),
                "High Rating": weights_to_use.get("rating_norm", 0),
            }
            weight_df = pd.DataFrame(
                list(weight_labels.items()),
                columns=["Feature", "Weight"],
            ).set_index("Feature")
            st.bar_chart(weight_df, height=200)

        wsm_subject = _wsm_subject_value(df, selected_subject)
        recommendations = recommend_resources(
            df,
            weights=weights_to_use,
            subject=wsm_subject,
            max_time=max_time,
            top_k=top_k,
        )
        st.markdown(f"#### 🏆 Top-{top_k} Ranked Study Resources")
        if recommendations.empty:
            st.warning(
                f"No legacy CSV resources are available for {selected_subject} under the current "
                "subject/time filters. The PDF-based study tools use the selected subject independently."
            )
        else:
            display_df = recommendations[
                [
                    "resource_id",
                    "title",
                    "subject",
                    "type",
                    "exam_frequency",
                    "est_time_clean",
                    "difficulty",
                    "user_rating",
                    "match_score",
                ]
            ].copy()
            display_df.insert(0, "Rank", range(1, len(display_df) + 1))
            display_df.columns = [
                "Rank",
                "ID",
                "Resource Title",
                "Subject",
                "Format",
                "Exam Freq (1-10)",
                "Time (Mins)",
                "Difficulty (1-5)",
                "Rating",
                "Match Score (/100)",
            ]
            st.dataframe(display_df, width="stretch", hide_index=True)
