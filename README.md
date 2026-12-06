# 🎓 IntelliPrep: Persona-Driven Adaptive Exam & Study Resource Recommender

**IntelliPrep** is an AI-powered academic decision-support application built as a Capstone Project for the **Samsung Innovation Campus (SIC) Artificial Intelligence Course**. It tackles exam-preparation information overload by pairing **Generative AI (Google Gemini API)** with a deterministic **Weighted Sum Model (WSM)** to recommend personalized, high-yield study materials and past-exam questions.

---

## 🎯 Problem Statement
Students preparing for university semester exams and competitive tests face severe information overload when navigating unstructured question banks, video lectures, and revision notes. Existing study platforms rely on static, one-size-fits-all keyword filtering that ignores individual time constraints, syllabus mastery, and learning goals. **IntelliPrep** bridges qualitative student intent with quantitative ranking to surface the most impactful study resources for each learner's exact situation.

---

## ✨ Key Features
* **Natural-Language Persona Inference (GenAI):** Describe your exam timeline and goals in plain English (e.g., *"My Operating Systems exam is tomorrow morning, I have 2 hours left, and I just want to pass"*), and **Gemini 2.5 Flash** infers a structured learner profile and normalized feature weights summing to `1.0`.
* **Deterministic Weighted Sum Model (WSM):** Eliminates LLM hallucination in ranking by applying mathematical weights across normalized features (`exam_frequency_norm`, `time_inv_norm`, `difficulty_inv_norm`, `difficulty_norm`, `rating_norm`) to compute a transparent `0–100` match score.
* **4 Built-In Student Archetypes:** Instant presets for *Last-Minute Crammer*, *Top-Rank Aspirant*, *Concept Builder (Beginner)*, and *Quick Revision*.
* **End-to-End Data Hygiene & EDA Pipeline:** Includes regex-based data cleaning, median imputation, Min-Max feature normalization (including inverted scales for duration and difficulty), and publication-ready `seaborn` visualizations.
* **Graceful Offline Fallback:** Automatically switches to a rule-based persona engine if the Gemini API key is omitted or offline.

---

## ⚙️ System Architecture & Workflow
```text
[Student Prompt / Preset] 
        │
        ▼
[Gemini 2.5 Flash (Structured JSON Output)] ──► Generates Normalized Persona Weights (Sum = 1.0)
        │
        ▼
[Weighted Sum Model (WSM) Scoring Engine]   ──► Scores Filtered & Min-Max Scaled Dataset (0–100)
        │
        ▼
[Interactive Streamlit Web Dashboard]       ──► Displays Strategy, Weight Chart & Top-K Resources
