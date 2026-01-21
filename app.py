import streamlit as st
import pandas as pd
import numpy as np
import pickle
import os

# ===============================================
# Column normalization
# ===============================================
def normalize_columns(df):
    df.columns = (
        df.columns
        .astype(str)
        .str.strip()
        .str.replace(r"\s+", " ", regex=True)
        .str.replace(".", "", regex=False)
    )
    return df

# ===============================================
# Paths
# ===============================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model", "basic_science_ese_model.pkl")
DATA_PATH = os.path.join(BASE_DIR, "data", "class_data.csv")

# ===============================================
# Load model
# ===============================================
with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

# ===============================================
# 🔥 LOAD CSV THE RIGHT WAY (KEY FIX)
# ===============================================
raw_df = pd.read_csv(
    DATA_PATH,
    #encoding="latin1",
    header=None
)

# 🔥 YOUR REAL HEADER IS ROW 3
raw_df.columns = raw_df.iloc[3]
df = raw_df.iloc[4:].reset_index(drop=True)

# Normalize column names
df = normalize_columns(df)

# ===============================================
# Expected columns AFTER normalization
# ===============================================
REQUIRED_COLS = {
    "Roll No": "roll",
    "Name of Student": "name",
    "Enrollment No": "enroll",
    "Last Year Result in %": "last_year",
    "Avg": "avg",
    "UT I Marks": "ut1",
    "UT II Marks": "ut2",
    "Average performance of all test in %": "test_avg",
    "FA-PR Marks out of 25": "fa",
    "SA-PR Marks out of 25": "sa",
    "SLA Marks 25": "sla",
    "Performance Index": "pi"
}

missing = [c for c in REQUIRED_COLS if c not in df.columns]
if missing:
    st.error(f"Missing columns in CSV after header fix: {missing}")
    st.stop()

# Rename to clean ML names
df = df.rename(columns=REQUIRED_COLS)

# ===============================================
# Numeric conversion
# ===============================================
NUMERIC_COLS = ["last_year", "avg", "ut1", "ut2", "test_avg", "fa", "sa", "sla", "pi"]

for col in NUMERIC_COLS:
    df[col] = pd.to_numeric(df[col], errors="coerce")

df = df.dropna(subset=NUMERIC_COLS)

# ===============================================
# UI
# ===============================================
st.set_page_config(page_title="Basic Science ESE Predictor")
st.title("📘 Basic Science – ESE Marks Predictor")
st.write("Predict End-Sem Exam marks (out of 70)")

roll_no = st.text_input("Enter Roll Number")

if roll_no:
    student = df[df["roll"].astype(str).str.strip() == roll_no.strip()]

    if student.empty:
        st.error("❌ Roll Number not found")
    else:
        s = student.iloc[0]

        X = np.array([[
            s["last_year"],
            s["avg"],
            s["ut1"],
            s["ut2"],
            s["test_avg"],
            s["fa"],
            s["sa"],
            s["sla"],
            s["pi"]
        ]])

        ese = model.predict(X)[0]
        ese = max(0, min(70, ese))

        st.subheader("👤 Student Details")
        st.write(f"**Name:** {s['name']}")
        st.write(f"**Enrollment No:** {s['enroll']}")

        st.subheader("📊 Predicted ESE Marks (Basic Science)")
        st.success(f"**{ese:.2f} / 70**")
