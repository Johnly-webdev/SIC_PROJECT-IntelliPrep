import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# 1. Load Raw Dataset
df = pd.read_csv("data/study_resources.csv")
print("Raw Dataset Shape:", df.shape)
print("Missing values before cleaning:\n", df.isnull().sum(), "\n")

# 2. Data Cleaning Helpers (Regex + Median Imputation)
def parse_minutes(val):
    if pd.isna(val):
        return np.nan
    match = re.search(r"(\d+\.?\d*)", str(val))
    return float(match.group(1)) if match else np.nan

df_clean = df.copy()
df_clean["est_time_clean"] = df_clean["est_time_mins"].apply(parse_minutes)
df_clean["exam_frequency"] = pd.to_numeric(df_clean["exam_frequency"], errors="coerce")
df_clean["user_rating"] = pd.to_numeric(df_clean["user_rating"], errors="coerce")

# Fill missing numeric values with column medians
for col in ["est_time_clean", "exam_frequency", "user_rating"]:
    df_clean[col] = df_clean[col].fillna(df_clean[col].median())

print("Missing values after cleaning:\n", df_clean[["exam_frequency", "est_time_clean", "difficulty", "user_rating"]].isnull().sum(), "\n")

# 3. Exploratory Data Analysis (EDA) & Presentation Charts
sns.set_theme(style="whitegrid")
fig, axes = plt.subplots(2, 2, figsize=(12, 8))
fig.suptitle("IntelliPrep Dataset - Feature Distributions (EDA)", fontsize=14, fontweight="bold")

cols_to_plot = [
    ("exam_frequency", "Exam Appearance Frequency (1-10)", "steelblue"),
    ("est_time_clean", "Estimated Study Time (Minutes)", "darkorange"),
    ("difficulty", "Topic Difficulty Level (1-5)", "crimson"),
    ("user_rating", "Student Resource Rating (1-5)", "seagreen")
]

for ax, (col, title, color) in zip(axes.flat, cols_to_plot):
    sns.histplot(df_clean[col], kde=True, bins=15, color=color, ax=ax)
    ax.set_title(title)
    ax.set_xlabel(col)
    ax.set_ylabel("Count")

plt.tight_layout()
plt.savefig("notebooks/eda_distributions.png", dpi=300)
plt.close()

# Correlation Heatmap
plt.figure(figsize=(7, 5))
numeric_cols = ["exam_frequency", "est_time_clean", "difficulty", "user_rating"]
corr_matrix = df_clean[numeric_cols].corr()
sns.heatmap(corr_matrix, annot=True, cmap="coolwarm", fmt=".2f", vmin=-1, vmax=1)
plt.title("Feature Correlation Matrix", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig("notebooks/eda_correlation_heatmap.png", dpi=300)
plt.close()
print("✅ Saved EDA plots to notebooks/eda_distributions.png and notebooks/eda_correlation_heatmap.png")

# 4. Feature Engineering: Min-Max Scaling [0, 1]
def min_max_scale(series):
    return (series - series.min()) / (series.max() - series.min())

df_clean["exam_frequency_norm"] = min_max_scale(df_clean["exam_frequency"]).round(4)
df_clean["rating_norm"] = min_max_scale(df_clean["user_rating"]).round(4)

# Inverted normalization: lower time & lower difficulty get higher scores (closer to 1.0)
df_clean["time_inv_norm"] = (1.0 - min_max_scale(df_clean["est_time_clean"])).round(4)
df_clean["difficulty_inv_norm"] = (1.0 - min_max_scale(df_clean["difficulty"])).round(4)
df_clean["difficulty_norm"] = min_max_scale(df_clean["difficulty"]).round(4)

# 5. Export Final Normalized Dataset
final_cols = [
    "resource_id", "title", "subject", "type",
    "exam_frequency", "est_time_clean", "difficulty", "user_rating",
    "exam_frequency_norm", "time_inv_norm", "difficulty_inv_norm", "difficulty_norm", "rating_norm"
]
df_norm = df_clean[final_cols]
df_norm.to_csv("data/study_resources_norm.csv", index=False)
print("✅ Success! Exported cleaned & normalized dataset to data/study_resources_norm.csv with shape:", df_norm.shape)
