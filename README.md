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
```

IntelliPrep/
├── data/
│   ├── study_resources.csv              # Raw academic & past-paper dataset (200 resources)
│   └── study_resources_norm.csv         # Cleaned & Min-Max normalized dataset
├── notebooks/
│   ├── eda_distributions.png            # Feature distribution histograms with KDE curves
│   └── eda_correlation_heatmap.png      # Feature correlation matrix heatmap
├── src/
│   ├── prepare_data.py                  # Data cleaning, EDA plots & Min-Max feature scaling
│   ├── wsm_engine.py                    # Preset personas & Weighted Sum Model scoring logic
│   └── llm_persona.py                   # Gemini API structured weight extractor + offline fallback
├── app.py                               # Interactive Streamlit web application
├── generate_dataset.py                  # Reproducible dataset generator script
├── requirements.txt                     # Python package dependencies
└── README.md                            # Project documentation

**🚀 Quick Start (Run Locally)

1. Clone the Repository
Bash
git clone [https://github.com/](https://github.com/)<your-username>/IntelliPrep.git
cd IntelliPrep

2. Create & Activate Virtual Environment
Windows (PowerShell):

PowerShell
python -m venv venv
.\venv\Scripts\Activate.ps1
macOS / Linux:

Bash
python3 -m venv venv
source venv/bin/activate

3. Install Dependencies
Bash
pip install -r requirements.txt
4. Configure Your Gemini API Key (Optional)
Obtain a free API key from Google AI Studio and set it as an environment variable (or enter it directly in the app's sidebar):

PowerShell
# Windows PowerShell
$env:GEMINI_API_KEY="your_api_key_here"
(If left unset, IntelliPrep automatically uses its built-in offline rule-based persona engine.)

5. Launch the Web Application
Bash
streamlit run app.py
Open http://localhost:8501 in your browser to explore personalized study recommendations.



👥 Team Members

        1. Johnly Abraham – System Architecture, WSM Scoring Engine & Streamlit UI

        2. Aryan Aggarwal – Data Cleaning & Exploratory Data Analysis (EDA)

        3. Dharaya Bansal – Gemini API Persona Integration & Prompt Engineering

        4. Dishant Bajaj – Dataset Curation & Feature Normalization

        5. Jiya Kamdar – Prompt Engineering & Model Validation

📄 License & Acknowledgments
Developed as part of the Samsung Innovation Campus (SIC) Artificial Intelligence Program.

### How to Add This to Your Repo Right Now
Run this single block in your VS Code PowerShell terminal inside `C:\Users\Janki\Desktop\IntelliPrep` (remember to replace `<your-username>` and your 4 teammates' names inside `README.md` before or after pushing):

# Paste the Markdown above into README.md, then commit and push:
git add README.md
git commit -m "Add comprehensive project README"
git push origin main**
